import asyncio
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from audio.vad import detect_speech
from config import get_rate_limit_config, get_upload_limits
from models.detector import GPUMemoryError, HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES
from models.shared import detector
from models.temporal import (
    CLASSIFICATION_LABELS,
    DetectionModeConfig,
    TemporalVoiceAggregator,
    check_window_eligibility,
    get_mode_config,
)
from utils.audio_utils import (
    analyze_audio_quality,
    condition_waveform,
    decode_and_prepare_audio_with_metadata,
    estimate_noise_floor_rms,
    extract_natural_speech,
)
from utils.logging_utils import log_diagnostic
from utils.security import (
    get_client_ip,
    rate_limiter,
    validate_audio_upload_filename,
    validate_session_id,
)


router = APIRouter()

MAX_LIVE_CHUNK_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks
MAX_LIVE_SESSIONS = 200
SILENT_CHUNKS_BEFORE_RESET = 6  # ~12 s of continuous silence before clearing partial speech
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


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_live_window_mode() -> str:
    mode = _env_str("SVB_LIVE_WINDOW_MODE", DEFAULT_LIVE_WINDOW_MODE)
    return mode if mode in ("accumulate", "legacy") else DEFAULT_LIVE_WINDOW_MODE


def _resolve_source_mode(source: Optional[str], session_id: Optional[str]) -> str:
    raw = (source or "").strip().lower()
    if raw in ("voip", "live", "upload"):
        return raw
    if session_id and session_id.strip().lower().startswith("voip-"):
        return "voip"
    return "live"


def get_verdict_config(source_mode: str = "voip") -> dict[str, Any]:
    mode_cfg = get_mode_config(source_mode)
    level_norm = _env_str("SVB_LIVE_LEVEL_NORM", "deadband")
    if level_norm not in ("off", "deadband", "rms", "peak"):
        level_norm = "deadband"
    return {
        "mode": get_live_window_mode(),
        "source_mode": mode_cfg.mode,
        "mode_cfg": mode_cfg,
        "buffer_seconds": _env_float("SVB_LIVE_BUFFER_SECONDS", 20.0, 8.0, 30.0),
        "smoothing_n": mode_cfg.smoothing_n,
        "uncertain_low": mode_cfg.genuine_max_threshold,
        "uncertain_high": mode_cfg.ai_threshold,
        "min_speech_fraction": mode_cfg.min_speech_ratio,
        "vad_threshold": _env_float("SVB_LIVE_VAD_THRESHOLD", 0.5, 0.1, 0.95),
        "vad_min_silence_ms": int(_env_float("SVB_VAD_MIN_SILENCE_MS", 350.0, 100.0, 1000.0)),
        "vad_speech_pad_ms": int(_env_float("SVB_VAD_SPEECH_PAD_MS", 120.0, 30.0, 300.0)),
        "max_preserved_pause_ms": _env_float("SVB_MAX_PRESERVED_PAUSE_MS", 450.0, 100.0, 1000.0),
        "snr_gate_db": _env_float("SVB_LIVE_SNR_GATE_DB", 0.0, 0.0, 30.0),
        "level_norm": level_norm,
        "target_dbfs": _env_float("SVB_LIVE_TARGET_DBFS", -20.0, -35.0, -6.0),
        "session_ttl_seconds": _env_float("SVB_LIVE_SESSION_TTL_SECONDS", 180.0, 15.0, 900.0),
        "debug_dump_windows": _env_bool("SVB_DEBUG_DUMP_WINDOWS", False),
    }


def _filter_segments_by_snr(
    audio: np.ndarray,
    speech_segments: list[dict],
    snr_gate_db: float,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[list[dict], int]:
    """Optional SNR gate rejecting low-energy background babble segments admitted by VAD."""
    if snr_gate_db <= 0.0 or not speech_segments or len(audio) < sample_rate * 2:
        return speech_segments, 0
    noise_floor = estimate_noise_floor_rms(audio, sample_rate)
    if noise_floor < 1e-4:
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


def _apply_window_conditioning(audio: np.ndarray, mode: str, target_dbfs: float) -> np.ndarray:
    """
    Condition a full speech window without double-normalizing normal-level speech.
    Default 'deadband' mode removes DC offset, prevents clipping, leaves normal
    speech (-30..-8 dBFS) untouched, and gently lifts whisper-quiet (< -30 dBFS) speech.
    """
    if len(audio) == 0:
        return audio
    if mode == "off":
        return condition_waveform(audio, remove_dc=True, normalize_level=False)
    if mode == "deadband":
        return condition_waveform(
            audio,
            remove_dc=True,
            normalize_level=True,
            normalize_mode="deadband",
            target_dbfs=target_dbfs,
        )
    if mode == "rms":
        return condition_waveform(
            audio,
            remove_dc=True,
            normalize_level=True,
            normalize_mode="rms",
            target_dbfs=target_dbfs,
        )
    if mode == "peak":
        x = condition_waveform(audio, remove_dc=True, normalize_level=False)
        cur_peak = float(np.max(np.abs(x)))
        if cur_peak < 1e-5:
            return x
        target_peak = min(0.98, 10.0 ** (target_dbfs / 20.0))
        gain = min(10.0 ** (18.0 / 20.0), target_peak / cur_peak)
        return np.clip(x * gain, -0.98, 0.98).astype(np.float32, copy=False)
    return audio


def _append_with_crossfade(
    existing: np.ndarray,
    existing_mask: np.ndarray,
    addition: np.ndarray,
    addition_mask: np.ndarray,
    contiguous: bool,
    crossfade_samples: int = 320,  # 20 ms at 16 kHz
) -> tuple[np.ndarray, np.ndarray]:
    """
    Append speech to the rolling speech queue. If contiguous in time with the
    previous speech slice, concatenate directly with zero splice distortion; if
    a long dead-air gap was trimmed, apply a smooth 20 ms raised-cosine crossfade.
    """
    if len(existing) == 0:
        return addition.astype(np.float32, copy=True), addition_mask.astype(np.bool_, copy=True)

    if contiguous or crossfade_samples <= 1 or len(existing) <= crossfade_samples or len(addition) <= crossfade_samples:
        return (
            np.concatenate([existing, addition]).astype(np.float32, copy=False),
            np.concatenate([existing_mask, addition_mask]).astype(np.bool_, copy=False),
        )

    cf = crossfade_samples
    t = np.linspace(0.0, math.pi, cf, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in
    blended = existing[-cf:] * fade_out + addition[:cf] * fade_in
    blended_mask = np.logical_or(existing_mask[-cf:], addition_mask[:cf])
    out_audio = np.concatenate([existing[:-cf], blended, addition[cf:]]).astype(np.float32, copy=False)
    out_mask = np.concatenate([existing_mask[:-cf], blended_mask, addition_mask[cf:]]).astype(np.bool_, copy=False)
    return out_audio, out_mask


@dataclass
class LiveSessionState:
    session_id: str
    source_mode: str
    aggregator: TemporalVoiceAggregator
    lock: threading.Lock = field(default_factory=threading.Lock)
    raw_ring: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    raw_start_index: int = 0
    consumed_raw_index: int = 0
    last_appended_g_end: int = -1
    speech_queue: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    speech_mask_queue: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.bool_))
    total_speech_samples_emitted: int = 0
    silent_chunks_since_speech: int = 0
    windows_dumped: int = 0
    last_seen: float = field(default_factory=time.monotonic)


_sessions_lock = threading.Lock()
_sessions: dict[str, LiveSessionState] = {}


def _evict_stale_sessions(ttl_seconds: float) -> None:
    now = time.monotonic()
    stale = [sid for sid, st in _sessions.items() if (now - st.last_seen) > ttl_seconds]
    for sid in stale:
        _sessions.pop(sid, None)


def _get_or_create_session(
    session_id: str,
    source_mode: str,
    mode_cfg: DetectionModeConfig,
    ttl_seconds: float,
) -> LiveSessionState:
    with _sessions_lock:
        _evict_stale_sessions(ttl_seconds)
        state = _sessions.get(session_id)
        if state is None:
            if len(_sessions) >= MAX_LIVE_SESSIONS:
                oldest_sid = min(_sessions.items(), key=lambda kv: kv[1].last_seen)[0]
                _sessions.pop(oldest_sid, None)
            state = LiveSessionState(
                session_id=session_id,
                source_mode=source_mode,
                aggregator=TemporalVoiceAggregator(mode_cfg),
            )
            _sessions[session_id] = state
        state.last_seen = time.monotonic()
        return state


def finalize_and_cleanup_live_session(session_id: str) -> tuple[bool, Optional[dict[str, Any]]]:
    """Pop session cleanly and return its authoritative final Call Security Summary."""
    if not session_id:
        return False, None
    with _sessions_lock:
        state = _sessions.pop(session_id, None)
    if state is None:
        return False, None
    with state.lock:
        summary = state.aggregator.evaluate(for_final_report=True)
    log_diagnostic(
        "session_finalized",
        session_id=session_id,
        source_mode=state.source_mode,
        verdict=summary["verdict"],
        classification=summary["classification"],
        confidence=summary["confidence"],
        smoothed_ai_pct=summary["smoothed_ai_probability"],
        average_ai_pct=summary["average_ai_probability"],
        average_genuine_pct=summary["average_genuine_probability"],
        peak_ai_pct=summary["peak_ai_probability"],
        valid_speech_windows=summary["valid_speech_windows"],
        ai_windows=summary["ai_windows"],
        genuine_windows=summary["genuine_windows"],
        uncertain_windows=summary["uncertain_windows"],
        rejected_windows=summary["rejected_windows"],
        reason=summary["reason"],
    )
    return True, summary


def cleanup_live_session(session_id: str) -> bool:
    cleaned, _ = finalize_and_cleanup_live_session(session_id)
    return cleaned


def get_active_live_session_count() -> int:
    cfg = get_verdict_config("voip")
    with _sessions_lock:
        _evict_stale_sessions(cfg["session_ttl_seconds"])
        return len(_sessions)


def _maybe_dump_window(
    win_audio: np.ndarray,
    mode: str,
    session_id: Optional[str],
    quality: dict[str, Any],
    rec_meta: dict[str, Any],
    counter: int,
) -> None:
    if not _env_bool("SVB_DEBUG_DUMP_WINDOWS", False):
        return
    try:
        DEBUG_DUMP_DIR.mkdir(parents=True, exist_ok=True)
        safe_sid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (session_id or "stateless"))[:48]
        ts = int(time.time() * 1000)
        stem = f"{safe_sid}_{mode}_w{counter}_{ts}"
        wav_file = DEBUG_DUMP_DIR / f"{stem}.wav"
        meta_file = DEBUG_DUMP_DIR / f"{stem}.json"
        sf.write(str(wav_file), win_audio, SAMPLE_RATE, subtype="FLOAT")
        meta = {
            "mode": mode,
            "session_id": session_id,
            "samples": len(win_audio),
            "quality": quality,
            "result": rec_meta,
        }
        meta_file.write_text(json.dumps(meta, indent=2))
    except Exception as dump_err:
        log_diagnostic("debug_dump_error", level=logging.WARNING, error=str(dump_err))


def _build_unified_response_payload(
    session: LiveSessionState,
    scored_windows: list[dict[str, Any]],
    chunk_speech_fraction: float,
    snr_rejected_segments: int,
    cfg: dict[str, Any],
    sample_rate: int,
    window_mode_label: str,
) -> dict[str, Any]:
    """
    Build the live response where `detection`, `live_verdict`, and `session_summary`
    all reflect the exact same temporally smoothed & calibrated state.
    """
    live_summary = session.aggregator.evaluate(for_final_report=False)
    final_summary = session.aggregator.evaluate(for_final_report=True)
    latest_win = scored_windows[-1]
    mode_cfg: DetectionModeConfig = cfg["mode_cfg"]

    detection_payload = {
        "verdict": live_summary["verdict"],
        "classification": live_summary["classification"],
        "reason": live_summary["reason"],
        "confidence": live_summary["confidence"],
        "ai_probability": live_summary["smoothed_ai_probability"],
        "genuine_probability": live_summary["smoothed_genuine_probability"],
        "average_ai_probability": live_summary["average_ai_probability"],
        "average_genuine_probability": live_summary["average_genuine_probability"],
        "maximum_ai_probability": live_summary["peak_ai_probability"],
        "window_ai_probability": latest_win["ai_probability"],
        "window_genuine_probability": latest_win["genuine_probability"],
        "threshold": round(mode_cfg.ai_threshold, 2),
        "windows_analyzed": len(scored_windows),
        "total_valid_windows": live_summary["valid_speech_windows"],
        "window_results": scored_windows,
        "model": "DF-Arena 1B",
    }

    live_verdict_payload = {
        "verdict": live_summary["verdict"],
        "classification": live_summary["classification"],
        "reason": live_summary["reason"],
        "confidence": live_summary["confidence"],
        "window_verdict": latest_win["verdict"],
        "window_classification": latest_win["classification"],
        "window_ai_probability": latest_win["ai_probability"],
        "smoothed_ai_probability": live_summary["smoothed_ai_probability"],
        "smoothed_genuine_probability": live_summary["smoothed_genuine_probability"],
        "ema_ai_probability": live_summary["ema_ai_probability"],
        "smoothing_window_n": live_summary["smoothing_window_n"],
        "windows_in_median": live_summary["windows_in_median"],
        "recent_ai_ratio": live_summary["recent_ai_ratio"],
        "trailing_consecutive_ai": live_summary["trailing_consecutive_ai"],
        "max_consecutive_ai": live_summary["max_consecutive_ai"],
        "uncertain_low": live_summary["uncertain_low"],
        "uncertain_high": live_summary["uncertain_high"],
        "ai_threshold": live_summary["ai_threshold"],
        "window_speech_fraction": latest_win["speech_ratio"],
        "min_speech_fraction": mode_cfg.min_speech_ratio,
        "low_confidence": False,
    }

    collected_remaining_s = round(len(session.speech_queue) / float(sample_rate), 2)
    required_seconds = round(WINDOW_SAMPLES / float(sample_rate), 2)

    return {
        "success": True,
        "state": "scored",
        "mode": window_mode_label,
        "source_mode": session.source_mode,
        "speech_detected": True,
        "collecting": False,
        "duration": round(len(scored_windows) * (WINDOW_SAMPLES / float(sample_rate)), 2),
        "sample_rate": sample_rate,
        "speech_seconds_collected": collected_remaining_s,
        "speech_seconds_required": required_seconds,
        "chunk_speech_fraction": round(chunk_speech_fraction, 4),
        "window_speech_fraction": latest_win["speech_ratio"],
        "snr_rejected_segments": snr_rejected_segments,
        "rejected_windows": live_summary["rejected_windows"],
        "level_norm": cfg["level_norm"],
        "low_confidence": False,
        "detection": detection_payload,
        "live_verdict": live_verdict_payload,
        "session_summary": final_summary,
    }


def _process_legacy_live(
    audio: np.ndarray,
    sample_rate: int,
    session: Optional[LiveSessionState],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    mode_cfg: DetectionModeConfig = cfg["mode_cfg"]
    speech_segments = detect_speech(
        torch.from_numpy(audio),
        threshold=cfg["vad_threshold"],
        min_silence_duration_ms=cfg["vad_min_silence_ms"],
        speech_pad_ms=cfg["vad_speech_pad_ms"],
    )
    speech_segments, snr_rejected = _filter_segments_by_snr(
        audio, speech_segments, cfg["snr_gate_db"], sample_rate
    )
    if not speech_segments:
        if session:
            session.aggregator.record_silence()
        return {
            "success": True,
            "state": "no_speech",
            "mode": "legacy",
            "source_mode": mode_cfg.mode,
            "speech_detected": False,
            "chunk_speech_fraction": 0.0,
            "message": "No speech detected.",
            "session_summary": session.aggregator.evaluate(for_final_report=True) if session else None,
        }

    speech_audio, vad_meta = extract_natural_speech(
        audio,
        speech_segments,
        sample_rate=sample_rate,
        pad_ms=cfg["vad_speech_pad_ms"],
        max_preserved_pause_ms=cfg["max_preserved_pause_ms"],
    )
    chunk_speech_fraction = min(1.0, vad_meta["raw_speech_samples"] / float(max(1, len(audio))))

    if len(speech_audio) < WINDOW_SAMPLES:
        if session:
            session.aggregator.record_rejected("legacy_chunk_shorter_than_4s")
        return {
            "success": True,
            "state": "no_speech",
            "mode": "legacy",
            "source_mode": mode_cfg.mode,
            "speech_detected": False,
            "chunk_speech_fraction": round(chunk_speech_fraction, 4),
            "message": "Speech segment shorter than 4.0s minimum window.",
            "session_summary": session.aggregator.evaluate(for_final_report=True) if session else None,
        }

    win_audio = _apply_window_conditioning(speech_audio[:WINDOW_SAMPLES], cfg["level_norm"], cfg["target_dbfs"])
    quality = analyze_audio_quality(win_audio, sample_rate)
    quality["speech_ratio"] = round(min(1.0, vad_meta["speech_ratio"]), 4)
    eligible, reject_reason = check_window_eligibility(quality, mode_cfg)
    if not eligible:
        if session:
            session.aggregator.record_rejected(reject_reason or "ineligible")
        return {
            "success": True,
            "state": "no_speech",
            "mode": "legacy",
            "source_mode": mode_cfg.mode,
            "speech_detected": False,
            "chunk_speech_fraction": round(chunk_speech_fraction, 4),
            "rejected_reason": reject_reason,
            "message": f"Window skipped ({reject_reason}).",
            "session_summary": session.aggregator.evaluate(for_final_report=True) if session else None,
        }

    infer = detector.analyze_single_window(win_audio, temperature=mode_cfg.temperature)
    if session is None:
        session = LiveSessionState(
            session_id="stateless",
            source_mode=mode_cfg.mode,
            aggregator=TemporalVoiceAggregator(mode_cfg),
        )

    rec = session.aggregator.add_window(
        raw_logits=infer["raw_logits"],
        logit_diff=infer["logit_diff"],
        raw_ai_prob=infer["raw_ai_probability"],
        calibrated_ai_prob=infer["ai_probability"],
        quality=quality,
        start_s=0.0,
        end_s=WINDOW_SAMPLES / float(sample_rate),
    )

    scored = [
        {
            "window": rec.window_index,
            "start": rec.start_s,
            "end": rec.end_s,
            "ai_probability": rec.calibrated_ai_pct,
            "genuine_probability": round(100.0 - rec.calibrated_ai_pct, 2),
            "raw_ai_probability": rec.raw_ai_pct,
            "smoothed_ai_probability": rec.smoothed_ai_pct,
            "raw_logits": rec.raw_logits,
            "verdict": rec.window_verdict,
            "classification": CLASSIFICATION_LABELS[rec.window_verdict],
            "speech_ratio": rec.speech_ratio,
            "rms_dbfs": rec.rms_dbfs,
            "estimated_snr_db": rec.estimated_snr_db,
        }
    ]
    return _build_unified_response_payload(
        session=session,
        scored_windows=scored,
        chunk_speech_fraction=chunk_speech_fraction,
        snr_rejected_segments=snr_rejected,
        cfg=cfg,
        sample_rate=sample_rate,
        window_mode_label="legacy",
    )


def _process_accumulate_live(
    audio: np.ndarray,
    sample_rate: int,
    session: LiveSessionState,
    cfg: dict[str, Any],
    audio_meta: dict[str, Any],
) -> dict[str, Any]:
    mode_cfg: DetectionModeConfig = cfg["mode_cfg"]
    max_raw_samples = int(round(cfg["buffer_seconds"] * sample_rate))
    required_seconds = round(WINDOW_SAMPLES / float(sample_rate), 2)
    max_pause_samples = int(round(cfg["max_preserved_pause_ms"] * sample_rate / 1000.0))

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

        # 1. Run Silero VAD over the rolling buffer with natural pause & breath padding
        speech_segments = detect_speech(
            torch.from_numpy(session.raw_ring),
            threshold=cfg["vad_threshold"],
            sampling_rate=sample_rate,
            min_speech_duration_ms=250,
            min_silence_duration_ms=cfg["vad_min_silence_ms"],
            speech_pad_ms=cfg["vad_speech_pad_ms"],
        )
        speech_segments, snr_rejected_segments = _filter_segments_by_snr(
            session.raw_ring, speech_segments, cfg["snr_gate_db"], sample_rate
        )

        # Build exact per-sample VAD mask on raw_ring and merge segments separated
        # by natural short pauses (<= max_preserved_pause_ms) so conversational
        # speech stays intact without hard splicing.
        ring_len = len(session.raw_ring)
        vad_mask = np.zeros(ring_len, dtype=np.bool_)
        merged_regions: list[list[int]] = []
        chunk_speech_samples = 0

        for segment in speech_segments:
            seg_start = max(0, min(ring_len, int(segment["start"])))
            seg_end = max(seg_start, min(ring_len, int(segment["end"])))
            if seg_end <= seg_start:
                continue

            vad_mask[seg_start:seg_end] = True

            g_start = session.raw_start_index + seg_start
            g_end = session.raw_start_index + seg_end
            ov_start = max(g_start, chunk_g_start)
            ov_end = min(g_end, chunk_g_end)
            if ov_end > ov_start:
                chunk_speech_samples += ov_end - ov_start

            if merged_regions and (seg_start - merged_regions[-1][1]) <= max_pause_samples:
                merged_regions[-1][1] = max(merged_regions[-1][1], seg_end)
            else:
                merged_regions.append([seg_start, seg_end])

        # Append contiguous unconsumed natural-speech regions into speech_queue
        new_consumed = session.consumed_raw_index
        for reg_start, reg_end in merged_regions:
            g_start = session.raw_start_index + reg_start
            g_end = session.raw_start_index + reg_end
            if g_end <= session.consumed_raw_index:
                continue

            take_g_start = max(g_start, session.consumed_raw_index)
            if g_end <= take_g_start:
                continue

            rel_start = take_g_start - session.raw_start_index
            rel_end = g_end - session.raw_start_index
            seg_audio = session.raw_ring[rel_start:rel_end]
            seg_mask = vad_mask[rel_start:rel_end]

            # Bit-exact continuation if immediately adjacent in time (or within natural pause);
            # smooth 20 ms raised-cosine crossfade ONLY when long dead air was trimmed.
            is_contiguous = (
                session.last_appended_g_end >= 0
                and (take_g_start - session.last_appended_g_end) <= 64
            )
            session.speech_queue, session.speech_mask_queue = _append_with_crossfade(
                session.speech_queue,
                session.speech_mask_queue,
                seg_audio,
                seg_mask,
                contiguous=is_contiguous,
            )
            session.last_appended_g_end = g_end
            if g_end > new_consumed:
                new_consumed = g_end

        if new_consumed > session.consumed_raw_index:
            session.consumed_raw_index = new_consumed

        # Cap speech queue to 3 full windows to guarantee bounded memory
        max_queue = WINDOW_SAMPLES * 3
        if len(session.speech_queue) > max_queue:
            trim = len(session.speech_queue) - max_queue
            session.speech_queue = session.speech_queue[trim:]
            session.speech_mask_queue = session.speech_mask_queue[trim:]

        chunk_speech_fraction = min(1.0, chunk_speech_samples / float(max(1, chunk_len)))

        # Case 1: Pure silence in this chunk and not enough buffered speech for a full 4.04s window
        if chunk_speech_samples == 0 and len(session.speech_queue) < WINDOW_SAMPLES:
            session.silent_chunks_since_speech += 1
            session.aggregator.record_silence()
            if session.silent_chunks_since_speech >= SILENT_CHUNKS_BEFORE_RESET:
                session.speech_queue = np.empty(0, dtype=np.float32)
                session.speech_mask_queue = np.empty(0, dtype=np.bool_)
                session.last_appended_g_end = -1
            collected_s = round(len(session.speech_queue) / float(sample_rate), 2)
            log_diagnostic(
                "chunk_no_speech",
                session_id=session.session_id,
                source_mode=session.source_mode,
                duration_s=audio_meta.get("prepared_duration_s"),
                orig_sample_rate=audio_meta.get("orig_sample_rate"),
                sample_rate=sample_rate,
                orig_channels=audio_meta.get("orig_channels"),
                collected_s=collected_s,
            )
            return {
                "success": True,
                "state": "no_speech",
                "mode": "accumulate",
                "source_mode": session.source_mode,
                "speech_detected": False,
                "collecting": False,
                "provisional": None,
                "speech_seconds_collected": collected_s,
                "speech_seconds_required": required_seconds,
                "chunk_speech_fraction": 0.0,
                "message": "No speech detected.",
                "session_summary": session.aggregator.evaluate(for_final_report=True)
                if session.aggregator.windows
                else None,
            }

        session.silent_chunks_since_speech = 0

        # Case 2: Speech is accumulating, not yet 64,600 samples (~4.04 s).
        # NEVER score partial or collecting buffers!
        if len(session.speech_queue) < WINDOW_SAMPLES:
            session.aggregator.record_collecting()
            collected_s = round(len(session.speech_queue) / float(sample_rate), 2)
            log_diagnostic(
                "chunk_collecting",
                session_id=session.session_id,
                source_mode=session.source_mode,
                duration_s=audio_meta.get("prepared_duration_s"),
                sample_rate=sample_rate,
                chunk_speech_fraction=round(chunk_speech_fraction, 4),
                collected_s=collected_s,
                required_s=required_seconds,
            )
            return {
                "success": True,
                "state": "collecting",
                "mode": "accumulate",
                "source_mode": session.source_mode,
                "speech_detected": False,
                "collecting": True,
                "provisional": None,
                "speech_seconds_collected": collected_s,
                "speech_seconds_required": required_seconds,
                "chunk_speech_fraction": round(chunk_speech_fraction, 4),
                "message": f"Collecting speech... {collected_s:.1f} / 4.0 s",
                "session_summary": session.aggregator.evaluate(for_final_report=True)
                if session.aggregator.windows
                else None,
            }

        # Case 3: Emit 50%-overlapping full 64,600-sample windows (hop = 32,300 samples = 2.02 s)
        hop = max(1, int(mode_cfg.hop_samples))
        scored_windows: list[dict[str, Any]] = []
        last_reject_reason: Optional[str] = None
        windows_processed_this_call = 0

        while len(session.speech_queue) >= WINDOW_SAMPLES and windows_processed_this_call < 2:
            win_raw = session.speech_queue[:WINDOW_SAMPLES].copy()
            win_mask = session.speech_mask_queue[:WINDOW_SAMPLES].copy()

            # Advance queue by 50% overlap hop (keeps second half for next overlapping window!)
            session.speech_queue = session.speech_queue[hop:]
            session.speech_mask_queue = session.speech_mask_queue[hop:]
            windows_processed_this_call += 1

            win_start_s = session.total_speech_samples_emitted / float(sample_rate)
            win_end_s = (session.total_speech_samples_emitted + WINDOW_SAMPLES) / float(sample_rate)
            session.total_speech_samples_emitted += hop

            vad_speech_ratio = float(np.mean(win_mask)) if len(win_mask) > 0 else 0.0

            win_audio = _apply_window_conditioning(win_raw, cfg["level_norm"], cfg["target_dbfs"])
            win_quality = analyze_audio_quality(win_audio, sample_rate, speech_mask=win_mask)

            eligible, reject_reason = check_window_eligibility(win_quality, mode_cfg)
            if not eligible:
                last_reject_reason = reject_reason
                session.aggregator.record_rejected(reject_reason or "ineligible_window")
                log_diagnostic(
                    "window_rejected",
                    session_id=session.session_id,
                    source_mode=session.source_mode,
                    sample_rate=sample_rate,
                    channels=1,
                    dtype=str(win_audio.dtype),
                    duration_s=win_quality["duration_s"],
                    amp_min=round(float(np.min(win_audio)), 5),
                    amp_max=round(float(np.max(win_audio)), 5),
                    rms=win_quality["rms"],
                    rms_dbfs=win_quality["rms_dbfs"],
                    vad_speech_ratio=win_quality["speech_ratio"],
                    estimated_snr_db=win_quality["estimated_snr_db"],
                    rejected_reason=reject_reason,
                )
                continue

            infer = detector.analyze_single_window(win_audio, temperature=mode_cfg.temperature)
            rec = session.aggregator.add_window(
                raw_logits=infer["raw_logits"],
                logit_diff=infer["logit_diff"],
                raw_ai_prob=infer["raw_ai_probability"],
                calibrated_ai_prob=infer["ai_probability"],
                quality=win_quality,
                start_s=win_start_s,
                end_s=win_end_s,
            )
            live_eval = session.aggregator.evaluate(for_final_report=False)

            session.windows_dumped += 1
            win_entry = {
                "window": rec.window_index,
                "start": rec.start_s,
                "end": rec.end_s,
                "ai_probability": rec.calibrated_ai_pct,
                "genuine_probability": round(100.0 - rec.calibrated_ai_pct, 2),
                "raw_ai_probability": rec.raw_ai_pct,
                "smoothed_ai_probability": rec.smoothed_ai_pct,
                "ema_ai_probability": rec.ema_ai_pct,
                "raw_logits": rec.raw_logits,
                "verdict": rec.window_verdict,
                "classification": CLASSIFICATION_LABELS[rec.window_verdict],
                "speech_ratio": rec.speech_ratio,
                "rms_dbfs": rec.rms_dbfs,
                "estimated_snr_db": rec.estimated_snr_db,
                "degraded_quality": rec.degraded_quality,
            }
            scored_windows.append(win_entry)

            _maybe_dump_window(
                win_audio,
                session.source_mode,
                session.session_id,
                win_quality,
                win_entry,
                session.windows_dumped,
            )

            log_diagnostic(
                "window_scored",
                session_id=session.session_id,
                source_mode=session.source_mode,
                window_index=rec.window_index,
                sample_rate=sample_rate,
                channels=1,
                orig_sample_rate=audio_meta.get("orig_sample_rate"),
                orig_channels=audio_meta.get("orig_channels"),
                dtype=infer["dtype"],
                duration_s=infer["duration_s"],
                amp_min=infer["amp_min"],
                amp_max=infer["amp_max"],
                rms=infer["rms"],
                rms_dbfs=rec.rms_dbfs,
                vad_speech_ratio=rec.speech_ratio,
                estimated_snr_db=rec.estimated_snr_db,
                quality_flags=win_quality.get("quality_flags", []),
                raw_logits=rec.raw_logits,
                raw_ai_pct=rec.raw_ai_pct,
                calibrated_ai_pct=rec.calibrated_ai_pct,
                smoothed_ai_pct=live_eval["smoothed_ai_probability"],
                ema_ai_pct=live_eval["ema_ai_probability"],
                window_verdict=rec.window_verdict,
                session_verdict=live_eval["verdict"],
                session_classification=live_eval["classification"],
                confidence=live_eval["confidence"],
                recent_ai_ratio=live_eval["recent_ai_ratio"],
                trailing_consecutive_ai=live_eval["trailing_consecutive_ai"],
                inference_ms=infer["inference_ms"],
            )

        if not scored_windows:
            collected_s = round(len(session.speech_queue) / float(sample_rate), 2)
            return {
                "success": True,
                "state": "collecting" if len(session.speech_queue) > 0 else "no_speech",
                "mode": "accumulate",
                "source_mode": session.source_mode,
                "speech_detected": False,
                "collecting": len(session.speech_queue) > 0,
                "provisional": None,
                "rejected_reason": last_reject_reason,
                "rejected_windows": session.aggregator.rejected_windows,
                "speech_seconds_collected": collected_s,
                "speech_seconds_required": required_seconds,
                "chunk_speech_fraction": round(chunk_speech_fraction, 4),
                "message": f"Window skipped ({last_reject_reason or 'insufficient speech'}). Gathering speech...",
                "session_summary": session.aggregator.evaluate(for_final_report=True)
                if session.aggregator.windows
                else None,
            }

        return _build_unified_response_payload(
            session=session,
            scored_windows=scored_windows,
            chunk_speech_fraction=chunk_speech_fraction,
            snr_rejected_segments=snr_rejected_segments,
            cfg=cfg,
            sample_rate=sample_rate,
            window_mode_label="accumulate",
        )


def _process_live_detection(
    input_path: str,
    input_suffix: str,
    session_id: Optional[str],
    source: Optional[str] = None,
) -> dict[str, Any]:
    try:
        # Remove DC offset + guard clipping at decode time; keep raw level uniform
        # across the rolling buffer (deadband level conditioning runs per full window).
        audio, sample_rate, audio_meta = decode_and_prepare_audio_with_metadata(
            input_path,
            input_suffix,
            remove_dc=True,
            normalize_level=False,
        )
    except Exception as decode_error:
        log_diagnostic(
            "live_decode_error",
            level=logging.WARNING,
            session_id=session_id,
            suffix=input_suffix,
            error=str(decode_error),
        )
        raise HTTPException(
            status_code=400,
            detail="Could not decode live audio chunk.",
        ) from decode_error

    if len(audio) == 0:
        raise HTTPException(
            status_code=400,
            detail="Audio chunk is empty.",
        )

    chunk_duration_s = len(audio) / float(sample_rate)
    max_chunk_s = get_upload_limits()["max_live_chunk_duration_seconds"]
    if chunk_duration_s > max_chunk_s:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Live audio chunk duration ({chunk_duration_s:.1f}s) exceeds "
                f"maximum allowed limit of {int(max_chunk_s)} seconds."
            ),
        )

    clean_sid = (session_id or "").strip()[:128] or None
    source_mode = _resolve_source_mode(source, clean_sid)
    cfg = get_verdict_config(source_mode)
    mode_cfg: DetectionModeConfig = cfg["mode_cfg"]

    session = (
        _get_or_create_session(clean_sid, source_mode, mode_cfg, cfg["session_ttl_seconds"])
        if clean_sid
        else None
    )

    if cfg["mode"] == "accumulate" and session is not None:
        return _process_accumulate_live(audio, sample_rate, session, cfg, audio_meta)

    return _process_legacy_live(audio, sample_rate, session, cfg)


@router.post("/live-detect")
async def live_detect(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    source: Optional[str] = Form(default=None),
):
    rl_cfg = get_rate_limit_config()
    if rl_cfg["enabled"]:
        client_key = f"live:{get_client_ip(request)}"
        allowed, retry_after = rate_limiter.check(
            client_key,
            limit=rl_cfg["live_per_minute"],
            window_seconds=rl_cfg["window_seconds"],
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded for live audio analysis. Please slow down requests.",
                headers={"Retry-After": str(retry_after)},
            )

    _, input_suffix = validate_audio_upload_filename(
        file.filename,
        allow_live_containers=True,
    )
    safe_session_id = validate_session_id(session_id)
    limits = get_upload_limits()
    max_bytes = limits["max_upload_bytes"]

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
            if total_bytes > max_bytes:
                temp_input.close()
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Audio chunk exceeds maximum supported size "
                        f"({limits['max_upload_mb']:.0f} MB)."
                    ),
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
            safe_session_id,
            source,
        )

    except HTTPException:
        raise

    except GPUMemoryError as oom_error:
        raise HTTPException(
            status_code=503,
            detail=str(oom_error),
        ) from oom_error

    except Exception as error:
        log_diagnostic(
            "live_detection_internal_error",
            level=logging.ERROR,
            session_id=safe_session_id,
            error=str(error),
        )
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

    cleaned, session_summary = finalize_and_cleanup_live_session(sid)
    return {
        "success": True,
        "cleaned": cleaned,
        "active_sessions": get_active_live_session_count(),
        "session_summary": session_summary,
    }
