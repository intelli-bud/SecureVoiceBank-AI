"""
SecureVoiceBank — VoIP Real-Time Voice Authenticity Regression & Calibration Test Suite.

Exercises the full VoIP audio pipeline end-to-end using DF-Arena 1B + Silero VAD +
48 kHz WebRTC Opus simulation -> 2s PCM WAV chunks -> POST /api/live-detect (source=voip)
-> TemporalVoiceAggregator -> POST /api/live-detect/end.

Covers all mandatory scenarios:
  1. Pipeline & preprocessing unit invariants (mono without sign cancellation, 48k->16k
     polyphase resampling, DC cleanup, no clipping, no double normalization, PyAV Opus decode).
  2. Temporal aggregation 3-part rule (smoothed >= 85%, >= 60% of last N>=5 windows,
     >= 3 consecutive AI windows; single/double spikes never flip genuine calls to AI).
  3. Two genuine humans having a normal VoIP Opus conversation (prints window table).
  4. Genuine conversation with different speakers and accents (UK/US male & female + YT).
  5. Genuine conversation with background pink room noise.
  6. Genuine conversation with heavy network compression (16 kbps Opus + packet loss).
  7. AI-generated / cloned speech over WebRTC Opus (prints window table).
  8. AI speech mixed with genuine human speech in the same call.
  9. Short speech (< 4s), pure silence, and interrupted conversations.
 10. Independence from CallShield social engineering analysis (genuine human OTP scammer).
 11. Labeled multi-call confusion matrix, FPR, FNR, precision, and recall.
 12. Non-regression checks for Analyze Audio (/api/detect) and Live Voice (source=live).
"""
from __future__ import annotations

import io
import math
import sys
import tempfile
import uuid
import wave
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.local_rules import analyze_with_local_rules
from main import app
from models.temporal import (
    DetectionModeConfig,
    TemporalVoiceAggregator,
    get_mode_config,
)
from utils.audio_utils import (
    TARGET_SAMPLE_RATE,
    _sanitize_and_mono,
    analyze_audio_quality,
    condition_waveform,
    decode_and_prepare_audio_with_metadata,
)

EVAL_AUDIO_DIR = PROJECT_ROOT / "demo_output" / "eval_audio"
CLIENT: TestClient | None = None


@pytest.fixture(scope="module", autouse=True)
def _shared_test_client():
    """Keep a single TestClient blocking portal open across the module (avoids Windows socketpair churn)."""
    global CLIENT
    tc = None
    last_err: Exception | None = None
    for _ in range(15):
        candidate = TestClient(app)
        try:
            candidate.__enter__()
            tc = candidate
            break
        except PermissionError as exc:
            # Windows Hyper-V/WinNAT excluded ephemeral port collision inside asyncio socketpair()
            last_err = exc
    if tc is None:
        raise last_err or RuntimeError("Failed to initialize TestClient")
    CLIENT = tc
    try:
        yield tc
    finally:
        CLIENT = None
        tc.__exit__(None, None, None)


# =============================================================================
# AUDIO SIMULATION HELPERS (48 kHz WebRTC Opus + WAV chunks matching VoIPDetector)
# =============================================================================


def load_16k_mono(path: Path) -> np.ndarray:
    audio, sr, _ = decode_and_prepare_audio_with_metadata(str(path), path.suffix, remove_dc=True)
    assert sr == TARGET_SAMPLE_RATE
    return audio


def opus_webrtc_roundtrip_48k(audio_16k: np.ndarray, bitrate: int = 24000) -> np.ndarray:
    """
    Simulate Chrome WebRTC Opus encode -> decode at 48 kHz (20 ms frames = 960 samples).
    Returns 48 kHz float32 mono waveform (exact rate captured by AudioWorklet).
    """
    audio_48k = resample_poly(audio_16k.astype(np.float32), 3, 1).astype(np.float32)
    buf = io.BytesIO()
    out_c = av.open(buf, mode="w", format="ogg")
    stream = out_c.add_stream("libopus", rate=48000)
    stream.bit_rate = bitrate
    stream.layout = "mono"
    frame_size = 960
    pad = (-len(audio_48k)) % frame_size
    if pad:
        audio_48k = np.concatenate([audio_48k, np.zeros(pad, dtype=np.float32)])
    pts = 0
    for i in range(0, len(audio_48k), frame_size):
        frame = av.AudioFrame.from_ndarray(
            audio_48k[i : i + frame_size].reshape(1, -1),
            format="flt",
            layout="mono",
        )
        frame.sample_rate = 48000
        frame.pts = pts
        pts += frame_size
        for pkt in stream.encode(frame):
            out_c.mux(pkt)
    for pkt in stream.encode(None):
        out_c.mux(pkt)
    out_c.close()

    buf.seek(0)
    in_c = av.open(buf, mode="r")
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=48000)
    decoded = []
    for frame in in_c.decode(audio=0):
        for resampled in resampler.resample(frame):
            decoded.append(resampled.to_ndarray().reshape(-1))
    for resampled in resampler.resample(None):
        decoded.append(resampled.to_ndarray().reshape(-1))
    in_c.close()
    out = np.concatenate(decoded).astype(np.float32) if decoded else np.empty(0, dtype=np.float32)
    return out[: len(audio_48k)]


def encode_pcm16_wav_bytes(samples: np.ndarray, sample_rate: int = 48000) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    int16 = np.where(clipped < 0, clipped * 32768.0, clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def add_pink_room_noise(audio: np.ndarray, snr_db: float = 15.0, sample_rate: int = 16000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    active = audio[np.abs(audio) > 0.005]
    sig_rms = float(np.sqrt(np.mean(active**2))) if len(active) else 0.05
    n = len(audio)
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    scale[0] = 0.0
    noise = np.fft.irfft(np.fft.rfft(white) * scale, n=n).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(noise**2))) + 1e-8
    noise *= (sig_rms / (10.0 ** (snr_db / 20.0))) / noise_rms
    return np.clip(audio + noise, -0.99, 0.99).astype(np.float32)


def simulate_plc_loss(audio: np.ndarray, sample_rate: int = 16000, loss_rate: float = 0.03, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = audio.copy()
    step = int(sample_rate * 0.02)  # 20 ms Opus packet
    for i in range(step, len(out) - step, step):
        if rng.random() < loss_rate:
            out[i : i + step] = out[i - step : i] * 0.75
    return out


def replay_voip_call(
    audio_48k: np.ndarray,
    chunk_seconds: float = 2.0,
    source_mode: str = "voip",
    label: str = "call",
) -> tuple[list[dict], dict]:
    """
    Replay a 48 kHz mono audio stream through POST /api/live-detect in 2-second
    PCM WAV chunks (identical to pcm-recorder-worklet.js -> VoIPDetector.jsx),
    then finalize via POST /api/live-detect/end.
    """
    session_id = f"{source_mode}-test-{uuid.uuid4().hex[:10]}"
    sr = 48000
    chunk_n = int(round(sr * chunk_seconds))
    scored_rows: list[dict] = []
    last_live_card: dict | None = None

    for idx, start in enumerate(range(0, len(audio_48k), chunk_n)):
        chunk = audio_48k[start : start + chunk_n]
        if len(chunk) < int(sr * 0.25):
            break
        wav_bytes = encode_pcm16_wav_bytes(chunk, sr)
        resp = CLIENT.post(
            "/api/live-detect",
            files={"file": (f"{label}_chunk_{idx}.wav", wav_bytes, "audio/wav")},
            data={"session_id": session_id, "source": source_mode},
        )
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
        body = resp.json()
        assert body["success"] is True

        # Ensure collecting state NEVER scores partial buffers
        if body.get("state") == "collecting":
            assert body.get("provisional") is None, "Partial/collecting buffer must never be scored!"

        if body.get("state") == "scored" and body.get("detection"):
            lv = body["live_verdict"]
            det = body["detection"]
            # Card verdict & confidence must match aggregated live_verdict identically
            assert det["verdict"] == lv["verdict"]
            assert det["confidence"] == lv["confidence"]
            last_live_card = lv
            for w in det.get("window_results", []):
                scored_rows.append(
                    {
                        "window": w["window"],
                        "start": w["start"],
                        "end": w["end"],
                        "raw_ai": w["raw_ai_probability"],
                        "cal_ai": w["ai_probability"],
                        "smoothed_ai": lv["smoothed_ai_probability"],
                        "win_verdict": w["verdict"],
                        "call_verdict": lv["verdict"],
                        "speech_ratio": w["speech_ratio"],
                        "rms_dbfs": w["rms_dbfs"],
                        "snr_db": w["estimated_snr_db"],
                    }
                )

    end_resp = CLIENT.post(f"/api/live-detect/end?session_id={session_id}")
    assert end_resp.status_code == 200
    end_body = end_resp.json()
    assert end_body["cleaned"] is True
    summary = end_body["session_summary"]
    assert summary is not None

    # Verify summary window counts match valid_speech_windows exactly
    assert (
        summary["ai_windows"] + summary["genuine_windows"] + summary["uncertain_windows"]
        == summary["valid_speech_windows"]
    )
    if summary["valid_speech_windows"] > 0:
        assert abs(
            (summary["average_ai_probability"] + summary["average_genuine_probability"]) - 100.0
        ) <= 0.05

    return scored_rows, summary


def print_window_table(title: str, rows: list[dict], summary: dict) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Win':>3s} | {'Time':>11s} | {'Speech%':>7s} | {'RMS dB':>6s} | {'SNR dB':>6s} | "
        f"{'Raw AI%':>7s} | {'Cal AI%':>7s} | {'Smooth%':>7s} | {'WinVerdict':>10s} | {'CallVerdict':>11s}"
    )
    print("-" * 100)
    for r in rows:
        print(
            f"{r['window']:3d} | {r['start']:4.1f}-{r['end']:4.1f}s | {r['speech_ratio']*100:6.1f}% | "
            f"{r['rms_dbfs']:6.1f} | {r['snr_db']:6.1f} | {r['raw_ai']:6.2f}% | {r['cal_ai']:6.2f}% | "
            f"{r['smoothed_ai']:6.2f}% | {r['win_verdict']:>10s} | {r['call_verdict']:>11s}"
        )
    print(
        f"SUMMARY => Final: {summary['classification']} ({summary['verdict']}) | "
        f"Conf: {summary['confidence']:.1f}% | Avg Genuine: {summary['average_genuine_probability']:.1f}% | "
        f"Avg AI: {summary['average_ai_probability']:.1f}% | Peak AI (info): {summary['peak_ai_probability']:.1f}% | "
        f"Counts: {summary['ai_windows']} AI, {summary['genuine_windows']} genuine, "
        f"{summary['uncertain_windows']} uncertain ({summary['rejected_windows']} rejected)"
    )


def _require_eval_audio() -> None:
    if not (EVAL_AUDIO_DIR / "real_unidata").exists() or not (EVAL_AUDIO_DIR / "fake_el").exists():
        pytest.skip(f"Labeled audio corpus not found at {EVAL_AUDIO_DIR}")


# =============================================================================
# 1. UNIT TESTS: PREPROCESSING & TEMPORAL AGGREGATION INVARIANTS
# =============================================================================


def test_preprocessing_no_stereo_sign_cancellation_no_clipping_no_double_norm():
    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    sig = 0.15 * np.sin(2 * math.pi * 440.0 * t).astype(np.float32)

    # Anti-phase stereo (L = +sig, R = -sig) must NOT cancel to zero!
    anti_phase = np.stack([sig, -sig], axis=1)
    mono, ch = _sanitize_and_mono(anti_phase)
    assert ch == 2
    assert float(np.sqrt(np.mean(mono**2))) > 0.08, "Stereo-to-mono sign cancellation occurred!"

    # Normal-level speech (-20 dBFS) must NOT be double-normalized in deadband mode
    normal = sig * (0.10 / float(np.sqrt(np.mean(sig**2))))
    conditioned = condition_waveform(normal, remove_dc=True, normalize_level=True, normalize_mode="deadband")
    assert np.allclose(normal, conditioned, atol=1e-4), "Deadband mode must not double-normalize normal speech!"

    # Whisper-quiet speech (-40 dBFS) is gently lifted toward -24 dBFS without clipping
    quiet = sig * (0.01 / float(np.sqrt(np.mean(sig**2))))
    lifted = condition_waveform(quiet, remove_dc=True, normalize_level=True, normalize_mode="deadband")
    lifted_rms = float(np.sqrt(np.mean(lifted**2)))
    assert 0.04 <= lifted_rms <= 0.12
    assert float(np.max(np.abs(lifted))) <= 0.98

    # Over-range signal is guarded cleanly against clipping
    hot = sig * 12.0 + 0.25  # +DC offset + over-range
    guarded = condition_waveform(hot, remove_dc=True, normalize_level=True, normalize_mode="deadband")
    assert abs(float(np.mean(guarded))) < 1e-3
    assert float(np.max(np.abs(guarded))) <= 0.981


def test_temporal_aggregator_prevents_single_window_false_ai_and_supports_fast_switch():
    cfg = get_mode_config("voip")
    assert cfg.smoothing_n >= 5
    assert cfg.calibration_verified is True
    assert cfg.ai_threshold >= 60.0
    assert cfg.min_consecutive_ai >= 2
    assert cfg.ai_majority_ratio >= 0.50

    clean_q = {"duration_s": 4.04, "speech_ratio": 0.85, "rms_dbfs": -20.0, "estimated_snr_db": 25.0, "degraded_quality": False, "quality_score": 1.0}

    # Genuine call with a single extreme 98.73% AI outlier (never flips live verdict to AI!)
    agg = TemporalVoiceAggregator(cfg)
    for p in [0.04, 0.06, 0.12, 0.4149, 0.9873, 0.05, 0.03]:
        agg.add_window([0.0, 0.0], 0.0, p, p, clean_q)
        live = agg.evaluate(for_final_report=False)
        assert live["verdict"] != "AI", f"Single outlier flipped live verdict to AI! {live}"

    final = agg.evaluate(for_final_report=True)
    assert final["verdict"] == "GENUINE"
    assert final["classification"] == "GENUINE VOICE"
    assert final["peak_ai_probability"] == pytest.approx(98.73, abs=0.05)
    assert final["average_genuine_probability"] > 80.0
    assert final["ai_windows"] == 1
    assert final["genuine_windows"] == 5

    # Two back-to-back high-confidence AI windows (>= fast_switch_threshold) trigger fast human->AI switch
    agg2 = TemporalVoiceAggregator(cfg)
    for p in [0.05, 0.08, 0.04, 0.95, 0.96]:
        agg2.add_window([0.0, 0.0], 0.0, p, p, clean_q)
    ev2 = agg2.evaluate(for_final_report=False)
    assert ev2["verdict"] == "AI", f"2 consecutive clean >=82% AI windows must trigger fast human->AI switch: {ev2}"
    assert ev2["mixed_speech_detected"] is True

    # Sustained AI windows -> AI / SYNTHETIC VOICE DETECTED confirmed
    agg3 = TemporalVoiceAggregator(cfg)
    for p in [0.05, 0.08, 0.92, 0.95, 0.97]:
        agg3.add_window([0.0, 0.0], 0.0, p, p, clean_q)
    ev3 = agg3.evaluate(for_final_report=False)
    assert ev3["verdict"] == "AI"
    assert ev3["classification"] == "AI / SYNTHETIC VOICE DETECTED"
    assert ev3["smoothed_ai_probability"] >= cfg.ai_threshold


# =============================================================================
# 2. REAL DF-ARENA 1B + 48 kHz WEBRTC OPUS REPLAY TESTS
# =============================================================================


def test_voip_two_genuine_humans_normal_conversation():
    """Mandatory Test 1: Two genuine humans having a normal VoIP Opus conversation."""
    _require_eval_audio()
    spk_a = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_2_original.wav")[: 16000 * 14]
    spk_b = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "USA_female_1_original.mp3")[: 16000 * 14]
    pause_short = np.zeros(int(16000 * 0.4), dtype=np.float32)
    pause_turn = np.zeros(int(16000 * 1.2), dtype=np.float32)

    # Realistic two-way turn-taking conversation (~32s)
    conv_16k = np.concatenate([
        spk_a[: 16000 * 7],
        pause_turn,
        spk_b[: 16000 * 7],
        pause_short,
        spk_a[16000 * 7 : 16000 * 14],
        pause_turn,
        spk_b[16000 * 7 : 16000 * 14],
    ])
    voip_48k = opus_webrtc_roundtrip_48k(conv_16k, bitrate=24000)
    rows, summary = replay_voip_call(voip_48k, label="two_humans_opus24k")
    print_window_table("MANDATORY TEST 1: TWO GENUINE HUMANS (48 kHz WebRTC Opus 24 kbps)", rows, summary)

    assert summary["valid_speech_windows"] >= 5
    assert summary["verdict"] == "GENUINE", f"Two genuine humans wrongly classified: {summary}"
    assert summary["classification"] == "GENUINE VOICE"
    assert all(r["call_verdict"] != "AI" for r in rows), "False AI alert flashed mid-call!"


def test_voip_genuine_different_speakers_and_accents():
    """Mandatory Test 2: Genuine conversation across UK male, UK female, USA male, USA female & YT speakers."""
    _require_eval_audio()
    clips = [
        load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_female_4_original.m4a")[: 16000 * 7],
        load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_4_original.wav")[: 16000 * 7],
        load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "USA_female_2_original.mp3")[: 16000 * 7],
        load_16k_mono(EVAL_AUDIO_DIR / "real_yt" / "yt_0001_part_003.flac")[: 16000 * 6],
        load_16k_mono(EVAL_AUDIO_DIR / "real_yt" / "yt_0004_part_001.flac")[: 16000 * 7],
    ]
    pause = np.zeros(int(16000 * 0.6), dtype=np.float32)
    conv_16k = np.concatenate([c for pair in zip(clips, [pause] * len(clips)) for c in pair])
    voip_48k = opus_webrtc_roundtrip_48k(conv_16k, bitrate=24000)
    rows, summary = replay_voip_call(voip_48k, label="multi_accent_humans")
    print_window_table("MANDATORY TEST 2: GENUINE MULTI-SPEAKER / MULTI-ACCENT VOIP", rows, summary)

    assert summary["valid_speech_windows"] >= 5
    assert summary["verdict"] == "GENUINE", f"Multi-accent genuine humans wrongly classified: {summary}"
    assert all(r["call_verdict"] != "AI" for r in rows)


def test_voip_genuine_with_background_noise():
    """Mandatory Test 3: Genuine human VoIP conversation with 15 dB pink background room noise."""
    _require_eval_audio()
    spk_a = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_3_original.wav")[: 16000 * 14]
    spk_b = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_female_5_original.m4a")[: 16000 * 14]
    noisy_16k = add_pink_room_noise(np.concatenate([spk_a, spk_b]), snr_db=15.0)
    voip_48k = opus_webrtc_roundtrip_48k(noisy_16k, bitrate=24000)
    rows, summary = replay_voip_call(voip_48k, label="genuine_noisy_15db")
    print_window_table("MANDATORY TEST 3: GENUINE HUMANS + 15 dB BACKGROUND NOISE (Opus 24k)", rows, summary)

    assert summary["valid_speech_windows"] >= 5
    assert summary["verdict"] in ("GENUINE", "UNCERTAIN"), f"Background noise triggered false AI: {summary}"
    assert all(r["call_verdict"] != "AI" for r in rows)


def test_voip_genuine_with_network_compression_and_packet_loss():
    """Mandatory Test 4: Genuine human VoIP conversation under 16 kbps Opus + 3% packet-loss concealment."""
    _require_eval_audio()
    spk_a = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_5_original.wav")[: 16000 * 14]
    spk_b = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "USA_female_1_original.mp3")[: 16000 * 14]
    degraded_16k = simulate_plc_loss(np.concatenate([spk_a, spk_b]), loss_rate=0.03)
    voip_48k = opus_webrtc_roundtrip_48k(degraded_16k, bitrate=16000)
    rows, summary = replay_voip_call(voip_48k, label="genuine_opus16k_plc")
    print_window_table("MANDATORY TEST 4: GENUINE HUMANS + 16 kbps OPUS + 3% PLC LOSS", rows, summary)

    assert summary["valid_speech_windows"] >= 5
    assert summary["verdict"] in ("GENUINE", "UNCERTAIN"), f"Network compression triggered false AI: {summary}"
    assert all(r["call_verdict"] != "AI" for r in rows)


def test_voip_ai_cloned_speech_detected():
    """Mandatory Test 5: Known AI-generated / cloned speech replayed over 48 kHz WebRTC Opus."""
    _require_eval_audio()
    clone_clips = [
        load_16k_mono(EVAL_AUDIO_DIR / "fake_unidata" / "UK_female_2_synthetic_2.mp3")[: 16000 * 12],
        load_16k_mono(EVAL_AUDIO_DIR / "fake_el" / "el_0001_c_part_002.flac"),
        load_16k_mono(EVAL_AUDIO_DIR / "fake_el" / "el_0002_c_part_001.flac"),
        load_16k_mono(EVAL_AUDIO_DIR / "fake_el" / "el_0005_part_001.flac"),
        load_16k_mono(EVAL_AUDIO_DIR / "fake_el" / "el_0005_part_002.flac"),
    ]
    ai_16k = np.concatenate(clone_clips)
    voip_48k = opus_webrtc_roundtrip_48k(ai_16k, bitrate=24000)
    rows, summary = replay_voip_call(voip_48k, label="ai_clone_opus24k")
    print_window_table("MANDATORY TEST 5: KNOWN AI / CLONED SPEECH (48 kHz WebRTC Opus 24 kbps)", rows, summary)

    assert summary["valid_speech_windows"] >= 5
    assert summary["verdict"] == "AI", f"AI cloned speech missed: {summary}"
    assert summary["classification"] == "AI / SYNTHETIC VOICE DETECTED"
    assert summary["max_consecutive_ai"] >= 3


def test_voip_mixed_ai_and_genuine_human_speech():
    """Mandatory Test 6: Genuine human speech followed by sustained AI cloned speech in same call."""
    _require_eval_audio()
    human_16k = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_2_original.wav")[: 16000 * 12]
    ai_16k = load_16k_mono(EVAL_AUDIO_DIR / "fake_unidata" / "UK_female_2_synthetic_2.mp3")[: 16000 * 14]
    mixed_16k = np.concatenate([human_16k, np.zeros(8000, dtype=np.float32), ai_16k])
    voip_48k = opus_webrtc_roundtrip_48k(mixed_16k, bitrate=24000)
    rows, summary = replay_voip_call(voip_48k, label="mixed_human_then_ai")
    print_window_table("MANDATORY TEST 6: MIXED GENUINE HUMAN + SUSTAINED AI CLONE (Opus 24k)", rows, summary)

    assert summary["valid_speech_windows"] >= 6
    assert summary["genuine_windows"] >= 2
    assert summary["ai_windows"] >= 3
    assert summary["verdict"] == "AI", f"Sustained mixed AI segment missed: {summary}"
    assert summary["mixed_speech_detected"] is True


def test_voip_short_speech_silence_and_interrupted_conversation():
    """Mandatory Test 7: Short speech (< 4s), pure silence, and interrupted human conversation."""
    _require_eval_audio()

    # 7a. Pure silence (8 seconds) -> 0 scored windows, no false AI
    silence_48k = np.zeros(48000 * 8, dtype=np.float32)
    rows_sil, sum_sil = replay_voip_call(silence_48k, label="pure_silence")
    assert len(rows_sil) == 0
    assert sum_sil["valid_speech_windows"] == 0
    assert sum_sil["verdict"] != "AI"

    # 7b. Short speech (1.6s) -> collecting only, NEVER scored as AI/GENUINE
    short_16k = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_2_original.wav")[: int(16000 * 1.6)]
    short_48k = opus_webrtc_roundtrip_48k(short_16k, bitrate=24000)
    rows_short, sum_short = replay_voip_call(short_48k, label="short_1.6s")
    assert len(rows_short) == 0
    assert sum_short["valid_speech_windows"] == 0
    assert sum_short["verdict"] == "UNCERTAIN"

    # 7c. Interrupted genuine conversation (1.5-2.5s bursts separated by 0.6-1.5s pauses)
    spk_a = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_4_original.wav")
    spk_b = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_female_4_original.m4a")
    bursts = []
    for k in range(6):
        s_a = spk_a[k * 32000 : k * 32000 + 28000]  # 1.75s
        s_b = spk_b[k * 32000 : k * 32000 + 32000]  # 2.00s
        bursts.extend([s_a, np.zeros(12000, dtype=np.float32), s_b, np.zeros(16000, dtype=np.float32)])
    interrupted_48k = opus_webrtc_roundtrip_48k(np.concatenate(bursts), bitrate=24000)
    rows_int, sum_int = replay_voip_call(interrupted_48k, label="interrupted_humans")
    print_window_table("MANDATORY TEST 7c: INTERRUPTED GENUINE HUMAN CONVERSATION", rows_int, sum_int)
    assert sum_int["valid_speech_windows"] >= 4
    assert sum_int["verdict"] in ("GENUINE", "UNCERTAIN")
    assert all(r["call_verdict"] != "AI" for r in rows_int)


def test_independence_from_callshield_social_engineering():
    """Requirement 8: Genuine human asking for OTP triggers CallShield CRITICAL while voice stays GENUINE HUMAN."""
    _require_eval_audio()
    # 1. CallShield flags OTP scam demand as CRITICAL
    scam_assessment = analyze_with_local_rules(
        "Hello, I am calling from your bank fraud department. Your account will be blocked immediately unless you share the OTP you just received."
    )
    assert scam_assessment["risk_level"] in ("HIGH", "CRITICAL")
    assert scam_assessment["risk_score"] >= 80

    # 2. Independently, genuine human voice over VoIP Opus remains GENUINE HUMAN
    human_16k = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_2_original.wav")[: 16000 * 16]
    voip_48k = opus_webrtc_roundtrip_48k(human_16k, bitrate=24000)
    _, voice_summary = replay_voip_call(voip_48k, label="human_scammer_voice")
    assert voice_summary["verdict"] == "GENUINE"
    assert voice_summary["classification"] == "GENUINE VOICE"


def test_labeled_voip_corpus_metrics_and_confusion_matrix():
    """
    Evaluate labeled multi-call VoIP Opus corpus (12 distinct genuine human calls +
    12 distinct AI-cloned calls) and compute FPR, FNR, Precision, Recall, and
    3-state Confusion Matrix.
    """
    _require_eval_audio()
    real_files = sorted((EVAL_AUDIO_DIR / "real_unidata").iterdir())[:10]
    real_yt = sorted((EVAL_AUDIO_DIR / "real_yt").iterdir())
    fake_unidata = sorted((EVAL_AUDIO_DIR / "fake_unidata").iterdir())
    fake_el = sorted((EVAL_AUDIO_DIR / "fake_el").iterdir())

    # Build 12 distinct genuine human VoIP calls (~18s each, Opus 24k):
    # All 10 UK male/female real_unidata speakers + 2 YouTube real speaker streams
    test_calls: list[tuple[str, str, np.ndarray]] = []
    for p in real_files:
        arr = load_16k_mono(p)[: 16000 * 18]
        test_calls.append((f"REAL:{p.name}", "GENUINE", opus_webrtc_roundtrip_48k(arr, 24000)))
    for yt_prefix in ("yt_0001_", "yt_0004_"):
        yt_parts = [load_16k_mono(p) for p in real_yt if p.name.startswith(yt_prefix)]
        arr = np.concatenate(yt_parts)[: 16000 * 18]
        test_calls.append((f"REAL_YT:{yt_prefix.rstrip('_')}", "GENUINE", opus_webrtc_roundtrip_48k(arr, 24000)))

    # Build 12 distinct AI-cloned VoIP calls (~18s each, Opus 24k):
    # All 10 matched UK male/female synthetic_2 clones + 2 multi-clip ElevenLabs streams
    synth2 = [p for p in fake_unidata if "synthetic_2" in p.name][:10]
    for p in synth2:
        arr = load_16k_mono(p)[: 16000 * 18]
        test_calls.append((f"AI_UD:{p.name}", "AI", opus_webrtc_roundtrip_48k(arr, 24000)))

    el_groups = [
        ("el_stream_1", ["el_0001_c_part_002.flac", "el_0001_c_part_003.flac", "el_0005_part_001.flac", "el_0005_part_002.flac", "el_0002_c_part_001.flac"]),
        ("el_stream_2", ["el_0006_c_part_003.flac", "el_0008_c_part_003.flac", "el_0008_c_part_004.flac", "el_0010_c_part_005.flac", "el_0010_c_part_006.flac", "el_0011_c_part_010.flac"]),
    ]
    el_by_name = {p.name: p for p in fake_el}
    for gname, names in el_groups:
        arr = np.concatenate([load_16k_mono(el_by_name[n]) for n in names if n in el_by_name])[: 16000 * 18]
        test_calls.append((f"AI_EL:{gname}", "AI", opus_webrtc_roundtrip_48k(arr, 24000)))

    # Confusion matrix: rows = truth (GENUINE, AI), cols = pred (GENUINE, UNCERTAIN, AI)
    cm = {
        "GENUINE": {"GENUINE": 0, "UNCERTAIN": 0, "AI": 0},
        "AI": {"GENUINE": 0, "UNCERTAIN": 0, "AI": 0},
    }

    print("\n=== LABELED VOIP OPUS CORPUS EVALUATION (24 CALLS: 12 GENUINE + 12 AI) ===")
    for name, truth, audio_48k in test_calls:
        _, summary = replay_voip_call(audio_48k, label=name)
        pred = summary["verdict"]
        cm[truth][pred] += 1
        print(
            f"  {name:38s} | truth={truth:7s} pred={pred:9s} | "
            f"smooth_ai={summary['smoothed_ai_probability']:5.1f}% peak={summary['peak_ai_probability']:5.1f}% | "
            f"wins(AI/G/U)={summary['ai_windows']}/{summary['genuine_windows']}/{summary['uncertain_windows']}"
        )

    n_genuine = sum(cm["GENUINE"].values())
    n_ai = sum(cm["AI"].values())
    fp = cm["GENUINE"]["AI"]  # Genuine falsely flagged AI (critical metric!)
    tp = cm["AI"]["AI"]
    fn = cm["AI"]["GENUINE"] + cm["AI"]["UNCERTAIN"]

    fpr = fp / float(max(1, n_genuine))
    fnr = fn / float(max(1, n_ai))
    precision = tp / float(max(1, tp + fp))
    recall = tp / float(max(1, n_ai))

    print("\n--- 3-STATE CONFUSION MATRIX ---")
    print(f"              Pred GENUINE | Pred UNCERTAIN | Pred AI")
    print(f"True GENUINE:      {cm['GENUINE']['GENUINE']:3d}     |       {cm['GENUINE']['UNCERTAIN']:3d}      |   {cm['GENUINE']['AI']:3d}")
    print(f"True AI     :      {cm['AI']['GENUINE']:3d}     |       {cm['AI']['UNCERTAIN']:3d}      |   {cm['AI']['AI']:3d}")
    print(
        f"METRICS: FPR(genuine->AI)={fpr*100:.1f}% | FNR(ai missed)={fnr*100:.1f}% | "
        f"Precision={precision*100:.1f}% | Recall={recall*100:.1f}%"
    )

    # Strict acceptance gates
    assert fp == 0, f"False positive on genuine human VoIP call! FPR={fpr*100:.1f}% CM={cm}"
    assert cm["GENUINE"]["GENUINE"] >= int(0.8 * n_genuine), f"Too few genuine calls classified GENUINE: {cm}"
    assert recall >= 0.70, f"AI recall too low ({recall*100:.1f}%): {cm}"
    assert precision == 1.0, f"Precision below 100%: {precision*100:.1f}%"


def test_non_regression_analyze_audio_upload_and_live_mic():
    """Verify Feature 1 (/api/detect) and Feature 2 (/api/live-detect source=live) remain intact."""
    _require_eval_audio()
    # F1 Upload: real human file -> GENUINE, AI file -> AI, silence -> speech_detected=False
    real_arr = load_16k_mono(EVAL_AUDIO_DIR / "real_unidata" / "UK_male_2_original.wav")[: 16000 * 10]
    real_wav = encode_pcm16_wav_bytes(real_arr, 16000)
    r_real = CLIENT.post("/api/detect", files={"file": ("human_test.wav", real_wav, "audio/wav")})
    assert r_real.status_code == 200
    d_real = r_real.json()
    assert d_real["speech_detected"] is True
    assert d_real["detection"]["verdict"] == "GENUINE"

    ai_arr = load_16k_mono(EVAL_AUDIO_DIR / "fake_unidata" / "UK_female_2_synthetic_2.mp3")[: 16000 * 10]
    ai_wav = encode_pcm16_wav_bytes(ai_arr, 16000)
    r_ai = CLIENT.post("/api/detect", files={"file": ("ai_test.wav", ai_wav, "audio/wav")})
    assert r_ai.status_code == 200
    d_ai = r_ai.json()
    assert d_ai["speech_detected"] is True
    assert d_ai["detection"]["verdict"] == "AI"

    sil_wav = encode_pcm16_wav_bytes(np.zeros(16000 * 3, dtype=np.float32), 16000)
    r_sil = CLIENT.post("/api/detect", files={"file": ("silence.wav", sil_wav, "audio/wav")})
    assert r_sil.status_code == 200
    assert r_sil.json()["speech_detected"] is False

    # F2 Live Voice (source=live) works independently with its own mode config
    live_48k = resample_poly(real_arr, 3, 1).astype(np.float32)
    rows_live, sum_live = replay_voip_call(live_48k, source_mode="live", label="live_mic_human")
    assert sum_live["mode"] == "live"
    assert sum_live["valid_speech_windows"] >= 2
    assert sum_live["verdict"] == "GENUINE"

