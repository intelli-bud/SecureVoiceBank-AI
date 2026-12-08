import asyncio
from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from audio.vad import detect_speech
from models.detector import SAMPLE_RATE, WINDOW_SAMPLES
from models.shared import detector
from utils.audio_utils import decode_and_prepare_audio


router = APIRouter()

MAX_LIVE_CHUNK_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks
MAX_LIVE_SESSIONS = 200
SILENT_CHUNKS_BEFORE_RESET = 3
DEFAULT_LIVE_WINDOW_MODE = "accumulate"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEBUG_DUMP_DIR = PROJECT_ROOT / "demo_output" / "debug_windows"


def _env_str(name: str, default: str) -> str:
    val = os.getenv(name)
    return val.strip().lower() if val and val.strip() else default


def _env_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, min(max_val, float(raw.strip())))
    except ValueError:
        return default


def _env_int(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, min(max_val, int(raw.strip())))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_live_window_mode() -> str:
    mode = _env_str("SVB_LIVE_WINDOW_MODE", DEFAULT_LIVE_WINDOW_MODE)
    return mode if mode in ("accumulate", "legacy") else DEFAULT_LIVE_WINDOW_MODE


def get_verdict_config() -> dict:
    uncertain_low = _env_float("SVB_UNCERTAIN_LOW", 35.0, 0.0, 45.0)
    uncertain_high = _env_float("SVB_UNCERTAIN_HIGH", 55.0, 45.0, 100.0)
    level_norm = _env_str("SVB_LIVE_LEVEL_NORM", "off")
    if level_norm not in ("off", "rms", "peak"):
        level_norm = "off"
    return {
        "mode": get_live_window_mode(),
        "buffer_seconds": _env_float("SVB_LIVE_BUFFER_SECONDS", 16.0, 8.0, 30.0),
        "smoothing_n": _env_int("SVB_VERDICT_SMOOTHING_N", 3, 1, 15),
        "uncertain_low": uncertain_low,
        "uncertain_high": uncertain_high,
        "min_speech_fraction": _env_float("SVB_MIN_SPEECH_FRACTION", 0.25, 0.0, 1.0),
        "vad_threshold": _env_float("SVB_LIVE_VAD_THRESHOLD", 0.5, 0.1, 0.95),
        "snr_gate_db": _env_float("SVB_LIVE_SNR_GATE_DB", 0.0, 0.0, 30.0),
        "level_norm": level_norm,
        "target_dbfs": _env_float("SVB_LIVE_TARGET_DBFS", -16.0, -35.0, -3.0),
        "session_ttl_seconds": _env_float("SVB_LIVE_SESSION_TTL_SECONDS", 120.0, 15.0, 900.0),
        "debug_dump_windows": _env_bool("SVB_DEBUG_DUMP_WINDOWS", False),
    }


def _estimate_noise_floor_rms(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Estimate background noise floor RMS from 15th-percentile 50 ms frame RMS."""
    frame_n = max(1, int(sample_rate * 0.05))
    n_frames = len(audio) // frame_n
    if n_frames < 8:
        return 0.0
    frames = audio[: n_frames * frame_n].reshape(n_frames, frame_n)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    return float(np.percentile(frame_rms, 15))


def _filter_segments_by_snr(
    audio: np.ndarray,
    speech_segments: list[dict],
    snr_gate_db: float,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[list[dict], int]:
    """Optional SNR gate rejecting low-energy background babble segments admitted by VAD."""
    if snr_gate_db <= 0.0 or not speech_segments or len(audio) < sample_rate * 4:
        return speech_segments, 0
    noise_floor = _estimate_noise_floor_rms(audio, sample_rate)
    if noise_floor < 1e-4:
        # Clean silence floor: do not gate real speech
        return speech_segments, 0
    min_seg_rms = noise_floor * (10.0 ** (snr_gate_db / 20.0))
    kept = []
    rejected = 0
    for seg in speech_segments:
        s = int(seg["start"])
        e = int(seg["end"])
        if e <= s:
            continue
        seg_rms = float(np.sqrt(np.mean(audio[s:e] ** 2)))
        if seg_rms >= min_seg_rms:
            kept.append(seg)
        else:
            rejected += 1
    return kept, rejected


def _normalize_live_window(audio: np.ndarray, mode: str, target_dbfs: float) -> np.ndarray:
    """Optional live-only level normalization (off by default). Upload path is unaffected."""
    if mode == "off" or len(audio) == 0:
        return audio
    max_gain = 10.0 ** (24.0 / 20.0)  # cap boost at +24 dB
    if mode == "rms":
        cur_rms = float(np.sqrt(np.mean(audio * audio)))
        if cur_rms < 1e-5:
            return audio
        target_rms = 10.0 ** (target_dbfs / 20.0)
        gain = min(max_gain, target_rms / cur_rms)
        scaled = audio * gain
        peak = float(np.max(np.abs(scaled)))
        if peak > 0.99:
            scaled = scaled * (0.99 / peak)
        return scaled.astype(np.float32, copy=False)
    if mode == "peak":
        cur_peak = float(np.max(np.abs(audio)))
        if cur_peak < 1e-5:
            return audio
        target_peak = min(0.99, 10.0 ** (target_dbfs / 20.0))
        gain = min(max_gain, target_peak / cur_peak)
        return np.clip(audio * gain, -0.99, 0.99).astype(np.float32, copy=False)
    return audio


def _classify_live_score(ai_pct: float, uncertain_low: float, uncertain_high: float) -> str:
    if uncertain_low <= ai_pct <= uncertain_high:
        return "UNCERTAIN"
    return "AI" if ai_pct > uncertain_high else "GENUINE"


@dataclass
class LiveSessionState:
    session_id: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    raw_ring: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    raw_start_index: int = 0
    consumed_raw_index: int = 0
    speech_queue: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    scored_ai_history: deque = field(default_factory=lambda: deque(maxlen=32))
    silent_chunks_since_speech: int = 0
    windows_dumped: int = 0
    last_seen: float = field(default_factory=time.monotonic)


_sessions_lock = threading.Lock()
_sessions: dict[str, LiveSessionState] = {}


def _evict_stale_sessions(ttl_seconds: float):
    now = time.monotonic()
    stale = [sid for sid, st in _sessions.items() if (now - st.last_seen) > ttl_seconds]
    for sid in stale:
        _sessions.pop(sid, None)


def _get_or_create_session(session_id: str, ttl_seconds: float) -> LiveSessionState:
    with _sessions_lock:
        _evict_stale_sessions(ttl_seconds)
        state = _sessions.get(session_id)
        if state is None:
            if len(_sessions) >= MAX_LIVE_SESSIONS:
                oldest_sid = min(_sessions.items(), key=lambda kv: kv[1].last_seen)[0]
                _sessions.pop(oldest_sid, None)
            state = LiveSessionState(session_id=session_id)
            _sessions[session_id] = state
        state.last_seen = time.monotonic()
        return state


def cleanup_live_session(session_id: str) -> bool:
    if not session_id:
        return False
    with _sessions_lock:
        existed = _sessions.pop(session_id, None) is not None
    return existed


def get_active_live_session_count() -> int:
    cfg = get_verdict_config()
    with _sessions_lock:
        _evict_stale_sessions(cfg["session_ttl_seconds"])
        return len(_sessions)


def _maybe_dump_windows(
    audio_passed: np.ndarray,
    mode: str,
    session_id: Optional[str],
    window_speech_fraction: float,
    chunk_speech_fraction: float,
    detection: dict,
    counter: int,
):
    if not _env_bool("SVB_DEBUG_DUMP_WINDOWS", False):
        return
    try:
        DEBUG_DUMP_DIR.mkdir(parents=True, exist_ok=True)
        safe_sid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (session_id or "stateless"))[:48]
        ts = int(time.time() * 1000)
        # Replicate detector._create_windows slice boundaries so dumped WAV matches exact model input
        if len(audio_passed) <= WINDOW_SAMPLES:
            win = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
            win[: len(audio_passed)] = audio_passed
            padded = WINDOW_SAMPLES - len(audio_passed)
            windows_to_dump = [(win, padded)]
        else:
            windows_to_dump = []
            start = 0
            while start < len(audio_passed):
                chunk = audio_passed[start : start + WINDOW_SAMPLES]
                if len(chunk) < WINDOW_SAMPLES:
                    win = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
                    win[: len(chunk)] = chunk
                    padded = WINDOW_SAMPLES - len(chunk)
                else:
                    win = chunk.astype(np.float32, copy=False)
                    padded = 0
                windows_to_dump.append((win, padded))
                start += WINDOW_SAMPLES

        for idx, (win, padded) in enumerate(windows_to_dump):
            stem = f"{safe_sid}_{mode}_c{counter}_w{idx}_{ts}"
            wav_file = DEBUG_DUMP_DIR / f"{stem}.wav"
            meta_file = DEBUG_DUMP_DIR / f"{stem}.json"
            sf.write(str(wav_file), win, SAMPLE_RATE, subtype="FLOAT")
            zero_fraction = float(np.mean(win == 0.0)) if len(win) else 1.0
            meta = {
                "mode": mode,
                "session_id": session_id,
                "samples": len(win),
                "padded_samples": int(padded),
                "zero_sample_fraction": round(zero_fraction, 6),
                "window_speech_fraction": round(window_speech_fraction, 4),
                "chunk_speech_fraction": round(chunk_speech_fraction, 4),
                "ai_probability": detection.get("ai_probability"),
                "verdict": detection.get("verdict"),
            }
            meta_file.write_text(json.dumps(meta, indent=2))
    except Exception as dump_err:
        print("SVB_DEBUG_DUMP_WINDOWS error:", dump_err)


def _build_live_verdict(
    session: Optional[LiveSessionState],
    detection: dict,
    window_speech_fraction: float,
    cfg: dict,
) -> dict:
    low_confidence = window_speech_fraction < cfg["min_speech_fraction"]
    n = cfg["smoothing_n"]
    uncertain_low = cfg["uncertain_low"]
    uncertain_high = cfg["uncertain_high"]

    window_scores = [
        float(w.get("ai_probability", detection.get("ai_probability", 0.0)))
        for w in (detection.get("window_results") or [])
    ]
    if not window_scores:
        window_scores = [float(detection.get("ai_probability", 0.0))]

    if session is not None:
        if not low_confidence:
            for sc in window_scores:
                session.scored_ai_history.append(sc)
        recent = list(session.scored_ai_history)[-n:]
    else:
        recent = [] if low_confidence else window_scores[-n:]

    if low_confidence and not recent:
        smoothed_ai = float(detection.get("ai_probability", 0.0))
        displayed_verdict = "UNCERTAIN"
    else:
        smoothed_ai = float(np.median(recent)) if recent else float(detection.get("ai_probability", 0.0))
        displayed_verdict = _classify_live_score(smoothed_ai, uncertain_low, uncertain_high)

    # Also classify the individual window itself for honest session summary counts
    raw_ai = float(detection.get("ai_probability", 0.0))
    window_band_verdict = (
        "LOW_CONFIDENCE"
        if low_confidence
        else _classify_live_score(raw_ai, uncertain_low, uncertain_high)
    )

    return {
        "verdict": displayed_verdict,
        "window_verdict": window_band_verdict,
        "smoothed_ai_probability": round(smoothed_ai, 2),
        "smoothing_window_n": n,
        "windows_in_median": len(recent),
        "uncertain_low": uncertain_low,
        "uncertain_high": uncertain_high,
        "window_speech_fraction": round(window_speech_fraction, 4),
        "min_speech_fraction": cfg["min_speech_fraction"],
        "low_confidence": low_confidence,
    }


def _process_legacy_live(
    audio: np.ndarray,
    sample_rate: int,
    session: Optional[LiveSessionState],
    cfg: dict,
):
    speech_segments = detect_speech(
        torch.from_numpy(audio),
        threshold=cfg["vad_threshold"],
    )
    speech_segments, _ = _filter_segments_by_snr(
        audio, speech_segments, cfg["snr_gate_db"], sample_rate
    )
    if not speech_segments:
        return {
            "success": True,
            "state": "no_speech",
            "mode": "legacy",
            "speech_detected": False,
            "chunk_speech_fraction": 0.0,
            "message": "No speech detected.",
        }

    speech_parts = []
    for segment in speech_segments:
        start = int(segment["start"])
        end = int(segment["end"])
        if end > start:
            speech_parts.append(audio[start:end])

    if not speech_parts:
        return {
            "success": True,
            "state": "no_speech",
            "mode": "legacy",
            "speech_detected": False,
            "chunk_speech_fraction": 0.0,
            "message": "No usable speech detected.",
        }

    speech_audio = np.concatenate(speech_parts)
    chunk_speech_fraction = min(1.0, len(speech_audio) / float(max(1, len(audio))))

    if len(speech_audio) < sample_rate:
        return {
            "success": True,
            "state": "no_speech",
            "mode": "legacy",
            "speech_detected": False,
            "chunk_speech_fraction": round(chunk_speech_fraction, 4),
            "message": "Speech segment too short for reliable analysis.",
        }

    speech_audio = _normalize_live_window(speech_audio, cfg["level_norm"], cfg["target_dbfs"])
    detection = detector.detect(speech_audio)
    window_speech_fraction = min(1.0, len(speech_audio) / float(WINDOW_SAMPLES))

    counter = 0
    if session is not None:
        session.windows_dumped += 1
        counter = session.windows_dumped

    _maybe_dump_windows(
        speech_audio,
        "legacy",
        session.session_id if session else None,
        window_speech_fraction,
        chunk_speech_fraction,
        detection,
        counter,
    )

    live_verdict = _build_live_verdict(session, detection, window_speech_fraction, cfg)
    speech_duration = len(speech_audio) / sample_rate

    return {
        "success": True,
        "state": "scored",
        "mode": "legacy",
        "speech_detected": True,
        "duration": round(speech_duration, 2),
        "sample_rate": sample_rate,
        "chunk_speech_fraction": round(chunk_speech_fraction, 4),
        "window_speech_fraction": round(window_speech_fraction, 4),
        "low_confidence": live_verdict["low_confidence"],
        "detection": detection,
        "live_verdict": live_verdict,
    }


def _process_accumulate_live(
    audio: np.ndarray,
    sample_rate: int,
    session: LiveSessionState,
    cfg: dict,
):
    max_raw_samples = int(round(cfg["buffer_seconds"] * sample_rate))
    required_seconds = round(WINDOW_SAMPLES / float(sample_rate), 2)

    with session.lock:
        session.last_seen = time.monotonic()

        chunk_len = len(audio)
        chunk_g_start = session.raw_start_index + len(session.raw_ring)
        chunk_g_end = chunk_g_start + chunk_len

        if len(session.raw_ring) == 0:
            session.raw_ring = audio.astype(np.float32, copy=True)
        else:
            session.raw_ring = np.concatenate([session.raw_ring, audio.astype(np.float32, copy=False)])

        if len(session.raw_ring) > max_raw_samples:
            drop = len(session.raw_ring) - max_raw_samples
            session.raw_ring = session.raw_ring[drop:]
            session.raw_start_index += drop
            if session.consumed_raw_index < session.raw_start_index:
                session.consumed_raw_index = session.raw_start_index

        # Run Silero VAD over the rolling buffer (no chunk-edge VAD resets or splice cuts)
        speech_segments = detect_speech(
            torch.from_numpy(session.raw_ring),
            threshold=cfg["vad_threshold"],
        )
        speech_segments, snr_rejected_segments = _filter_segments_by_snr(
            session.raw_ring, speech_segments, cfg["snr_gate_db"], sample_rate
        )

        chunk_speech_samples = 0
        new_speech_parts = []
        new_consumed = session.consumed_raw_index

        for segment in speech_segments:
            seg_start = int(segment["start"])
            seg_end = int(segment["end"])
            if seg_end <= seg_start:
                continue

            g_start = session.raw_start_index + seg_start
            g_end = session.raw_start_index + seg_end

            # Overlap with the newly arrived chunk
            ov_start = max(g_start, chunk_g_start)
            ov_end = min(g_end, chunk_g_end)
            if ov_end > ov_start:
                chunk_speech_samples += ov_end - ov_start

            # Contiguous unconsumed speech slice
            if g_end > session.consumed_raw_index:
                take_g_start = max(g_start, session.consumed_raw_index)
                if g_end > take_g_start:
                    rel_start = take_g_start - session.raw_start_index
                    rel_end = g_end - session.raw_start_index
                    new_speech_parts.append(session.raw_ring[rel_start:rel_end])
                    if g_end > new_consumed:
                        new_consumed = g_end

        if new_speech_parts:
            session.consumed_raw_index = new_consumed
            appended = np.concatenate(new_speech_parts)
            if len(session.speech_queue) == 0:
                session.speech_queue = appended.astype(np.float32, copy=True)
            else:
                session.speech_queue = np.concatenate([session.speech_queue, appended])
            # Cap speech queue to 3 full windows to guarantee bounded memory
            max_queue = WINDOW_SAMPLES * 3
            if len(session.speech_queue) > max_queue:
                session.speech_queue = session.speech_queue[-max_queue:]

        chunk_speech_fraction = min(1.0, chunk_speech_samples / float(max(1, chunk_len)))

        # Case 1: Pure silence in this chunk and not enough buffered speech for a full window
        if chunk_speech_samples == 0 and len(session.speech_queue) < WINDOW_SAMPLES:
            session.silent_chunks_since_speech += 1
            if session.silent_chunks_since_speech >= SILENT_CHUNKS_BEFORE_RESET:
                session.speech_queue = np.empty(0, dtype=np.float32)
            collected_s = round(len(session.speech_queue) / float(sample_rate), 2)
            return {
                "success": True,
                "state": "no_speech",
                "mode": "accumulate",
                "speech_detected": False,
                "collecting": False,
                "speech_seconds_collected": collected_s,
                "speech_seconds_required": required_seconds,
                "chunk_speech_fraction": 0.0,
                "message": "No speech detected.",
            }

        session.silent_chunks_since_speech = 0

        # Case 2: Speech is being accumulated, not yet 64,600 real-speech samples
        if len(session.speech_queue) < WINDOW_SAMPLES:
            collected_s = round(len(session.speech_queue) / float(sample_rate), 2)
            provisional = (
                detector.detect_provisional_repeat(session.speech_queue)
                if len(session.speech_queue) >= sample_rate
                else None
            )
            return {
                "success": True,
                "state": "collecting",
                "mode": "accumulate",
                "speech_detected": False,
                "collecting": True,
                "speech_seconds_collected": collected_s,
                "speech_seconds_required": required_seconds,
                "chunk_speech_fraction": round(chunk_speech_fraction, 4),
                "provisional": provisional,
                "message": f"Collecting speech... {collected_s:.1f} / 4.0 s",
            }

        # Case 3: At least one full, contiguous, unpadded 64,600-sample speech window ready
        n_full_windows = min(2, len(session.speech_queue) // WINDOW_SAMPLES)
        score_samples = n_full_windows * WINDOW_SAMPLES
        to_score = session.speech_queue[:score_samples].copy()
        session.speech_queue = session.speech_queue[score_samples:]

        to_score = _normalize_live_window(to_score, cfg["level_norm"], cfg["target_dbfs"])
        detection = detector.detect(to_score)
        session.windows_dumped += 1
        _maybe_dump_windows(
            to_score,
            "accumulate",
            session.session_id,
            1.0,
            chunk_speech_fraction,
            detection,
            session.windows_dumped,
        )

        live_verdict = _build_live_verdict(session, detection, 1.0, cfg)
        collected_remaining_s = round(len(session.speech_queue) / float(sample_rate), 2)

        return {
            "success": True,
            "state": "scored",
            "mode": "accumulate",
            "speech_detected": True,
            "collecting": False,
            "duration": round(len(to_score) / float(sample_rate), 2),
            "sample_rate": sample_rate,
            "speech_seconds_collected": collected_remaining_s,
            "speech_seconds_required": required_seconds,
            "chunk_speech_fraction": round(chunk_speech_fraction, 4),
            "window_speech_fraction": 1.0,
            "snr_rejected_segments": snr_rejected_segments,
            "level_norm": cfg["level_norm"],
            "low_confidence": live_verdict["low_confidence"],
            "detection": detection,
            "live_verdict": live_verdict,
        }


def _process_live_detection(input_path: str, input_suffix: str, session_id: Optional[str]):
    try:
        audio, sample_rate = decode_and_prepare_audio(input_path, input_suffix)
    except Exception as decode_error:
        print("LIVE AUDIO DECODE ERROR:", decode_error)
        raise HTTPException(
            status_code=400,
            detail="Could not decode live audio chunk.",
        ) from decode_error

    if len(audio) == 0:
        raise HTTPException(
            status_code=400,
            detail="Audio chunk is empty.",
        )

    cfg = get_verdict_config()
    clean_sid = (session_id or "").strip()[:128] or None
    session = _get_or_create_session(clean_sid, cfg["session_ttl_seconds"]) if clean_sid else None

    if cfg["mode"] == "accumulate" and session is not None:
        return _process_accumulate_live(audio, sample_rate, session, cfg)

    return _process_legacy_live(audio, sample_rate, session, cfg)


@router.post("/live-detect")
async def live_detect(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No audio chunk provided.",
        )

    input_suffix = Path(file.filename).suffix or ".webm"

    temp_input = tempfile.NamedTemporaryFile(
        suffix=input_suffix,
        delete=False,
    )

    input_path = temp_input.name

    try:
        total_bytes = 0
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_LIVE_CHUNK_BYTES:
                temp_input.close()
                raise HTTPException(
                    status_code=413,
                    detail="Audio chunk exceeds maximum supported size (20 MB).",
                )
            temp_input.write(chunk)

        temp_input.close()
        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio chunk is empty.",
            )

        return await asyncio.to_thread(
            _process_live_detection,
            input_path,
            input_suffix,
            session_id,
        )

    except HTTPException:
        raise

    except Exception as error:
        print("LIVE DETECTION ERROR:", error)

        raise HTTPException(
            status_code=500,
            detail="Live voice analysis failed due to an internal processing error.",
        )

    finally:
        if not temp_input.closed:
            temp_input.close()
        Path(input_path).unlink(missing_ok=True)


@router.post("/live-detect/end")
async def end_live_session(
    request: Request,
    session_id: Optional[str] = Query(default=None),
):
    sid = (session_id or "").strip()
    if not sid:
        content_type = (request.headers.get("content-type") or "").lower()
        try:
            if "application/json" in content_type:
                body = await request.json()
                sid = str((body or {}).get("session_id") or "").strip()
            elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
                form = await request.form()
                sid = str(form.get("session_id") or "").strip()
            else:
                raw = (await request.body()).decode("utf-8", errors="ignore").strip()
                if raw.startswith("{"):
                    sid = str(json.loads(raw).get("session_id") or "").strip()
        except Exception:
            sid = ""

    cleaned = cleanup_live_session(sid)
    return {
        "success": True,
        "cleaned": cleaned,
        "active_sessions": get_active_live_session_count(),
    }
