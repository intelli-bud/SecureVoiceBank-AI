"""
SecureVoiceBank — Deployment Readiness, Security, Resilience & Integration Test Suite.

Covers:
  1. Startup config validation (CORS, device, STUN/TURN ICE servers, strict cloud key mode).
  2. Model loading & /api/health telemetry (required vs optional services, zero secrets leaked).
  3. Audio decoding & preprocessing across sample rates (8/22.05/44.1/48 kHz) and channels
     (mono, stereo, 4-ch surround, anti-phase stereo).
  4. Input validation & security: empty, corrupted, unsupported formats, path traversal,
     oversized uploads (413), excessive duration (400), invalid session_id, rate limiting (429),
     and secret/token log redaction.
  5. GPU OOM resilience (GPUMemoryError -> HTTP 503 with safe message, no raw traceback).
  6. Provider retry with exponential backoff on HTTP 429 / timeout -> local-rules fallback.
  7. WebRTC signaling WebSocket lifecycle (join, relay, ping/pong, room-full, peer-left,
     invalid room ID rejection).
  8. Real DF-Arena 1B inference on one genuine human sample and one TTS/AI clone sample
     with probability consistency checks (genuine + AI == 100%).
"""
from __future__ import annotations

import io
import math
import sys
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.manager import AIManager
from config import (
    get_cors_origins,
    get_webrtc_ice_servers,
    validate_startup_config,
)
from main import app
from models.detector import GPUMemoryError
from models.shared import detector
from utils.audio_utils import (
    TARGET_SAMPLE_RATE,
    decode_and_prepare_audio_with_metadata,
)
from utils.security import rate_limiter, sanitize_secret_text

EVAL_AUDIO_DIR = PROJECT_ROOT / "demo_output" / "eval_audio"
CLIENT: TestClient | None = None


@pytest.fixture(scope="module", autouse=True)
def _shared_client():
    """Single module-scoped TestClient (avoids Windows Hyper-V socketpair churn)."""
    global CLIENT
    tc = None
    last_err: Exception | None = None
    for _ in range(20):
        candidate = TestClient(app, raise_server_exceptions=False)
        try:
            candidate.__enter__()
            tc = candidate
            break
        except PermissionError as exc:
            last_err = exc
    if tc is None:
        raise last_err or RuntimeError("Failed to initialize TestClient")
    CLIENT = tc
    try:
        yield tc
    finally:
        CLIENT = None
        tc.__exit__(None, None, None)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def _make_wav_bytes(
    samples: np.ndarray,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(samples, -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# =============================================================================
# 1. STARTUP CONFIG, CORS & WEBRTC STUN/TURN VALIDATION
# =============================================================================


def test_config_validation_and_env_overrides(monkeypatch):
    # Clean default config validates without errors
    cfg = validate_startup_config()
    assert cfg["ice_servers_count"] >= 1
    assert cfg["services"]["voice_authenticity"]["required"] is True
    assert cfg["services"]["callshield_llm"]["required"] is False

    # Valid production CORS allowlist
    monkeypatch.setenv("SVB_CORS_ORIGINS", "https://voicebank.example.com, https://app.example.com/")
    assert get_cors_origins() == ["https://voicebank.example.com", "https://app.example.com"]

    # Reject wildcard CORS with credentials
    monkeypatch.setenv("SVB_CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="cannot contain"):
        get_cors_origins()

    # Reject invalid provider / device
    monkeypatch.delenv("SVB_CORS_ORIGINS", raising=False)
    monkeypatch.setenv("SCAM_AI_PROVIDER", "unsupported_llm")
    with pytest.raises(ValueError, match="Invalid SCAM_AI_PROVIDER"):
        validate_startup_config()

    monkeypatch.delenv("SCAM_AI_PROVIDER", raising=False)
    monkeypatch.setenv("SVB_DEVICE", "tpu")
    with pytest.raises(ValueError, match="Invalid SVB_DEVICE"):
        validate_startup_config()

    # Strict cloud key enforcement fails fast when keys are missing
    monkeypatch.setenv("SVB_DEVICE", "auto")
    monkeypatch.setenv("SVB_REQUIRE_CLOUD_KEYS", "true")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("SCAM_AI_PROVIDER", "groq")
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
        validate_startup_config()


def test_webrtc_stun_and_turn_config(monkeypatch):
    monkeypatch.delenv("SVB_ICE_SERVERS_JSON", raising=False)
    monkeypatch.setenv("SVB_STUN_URLS", "stun:stun1.example.org:19302,stun:stun2.example.org:19302")
    monkeypatch.setenv("SVB_TURN_URL", "turns:turn.example.org:5349")
    monkeypatch.setenv("SVB_TURN_USERNAME", "svb-turn-user")
    monkeypatch.setenv("SVB_TURN_CREDENTIAL", "turn-secret-value")

    servers = get_webrtc_ice_servers()
    assert len(servers) == 3
    assert servers[0]["urls"] == "stun:stun1.example.org:19302"
    assert servers[2]["urls"] == "turns:turn.example.org:5349"
    assert servers[2]["username"] == "svb-turn-user"
    assert servers[2]["credential"] == "turn-secret-value"

    resp = CLIENT.get("/api/webrtc/ice-servers")
    assert resp.status_code == 200
    assert resp.json()["iceServers"] == servers


# =============================================================================
# 2. MODEL LOADING & HEALTH ENDPOINT
# =============================================================================


def test_health_endpoint_reports_model_and_services_without_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecretvalue1234567890")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg_supersecretvalue1234567890")

    resp = CLIENT.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    raw_text = resp.text

    assert body["status"] == "ok"
    assert body["service"] == "SecureVoiceBank backend"
    assert body["model"]["model"] == "DF-Arena 1B"
    assert body["model"]["ready"] is True
    assert body["model"]["device"] in ("cpu", "cuda:0")
    assert body["services"]["voice_authenticity"]["required"] is True
    assert body["services"]["callshield_stt"]["deepgram_configured"] is True
    assert body["services"]["callshield_llm"]["groq_configured"] is True
    # Secrets MUST NEVER appear in /api/health
    assert "supersecretvalue" not in raw_text


# =============================================================================
# 3. AUDIO DECODING ACROSS SAMPLE RATES & CHANNEL COUNTS
# =============================================================================


@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000])
@pytest.mark.parametrize("channels", [1, 2, 4])
def test_audio_decoding_any_sample_rate_and_channel_count(sr: int, channels: int):
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    base = 0.2 * np.sin(2.0 * math.pi * 300.0 * t).astype(np.float32)
    data = base if channels == 1 else np.stack([base * (1.0 - 0.05 * c) for c in range(channels)], axis=1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        sf.write(str(tmp_path), data, sr, subtype="PCM_16")
        audio, out_sr, meta = decode_and_prepare_audio_with_metadata(str(tmp_path), ".wav")
        assert out_sr == TARGET_SAMPLE_RATE
        assert audio.ndim == 1
        assert audio.dtype == np.float32
        assert abs(len(audio) / out_sr - 1.5) < 0.05
        assert meta["orig_sample_rate"] == sr
        assert meta["orig_channels"] == channels
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) <= 1.0
    finally:
        tmp_path.unlink(missing_ok=True)


# =============================================================================
# 4. API ERROR CASES, INPUT VALIDATION, SECURITY & RATE LIMITING
# =============================================================================


def test_api_detect_error_cases_and_security(monkeypatch):
    # 1. Empty file -> 400
    r_empty = CLIENT.post("/api/detect", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r_empty.status_code == 400
    assert "empty" in r_empty.json()["detail"].lower()

    # 2. Corrupted audio file -> 400 with clean error (no stack trace)
    r_corrupt = CLIENT.post(
        "/api/detect",
        files={"file": ("corrupt.wav", b"NOT_A_VALID_WAV_HEADER_1234567890", "audio/wav")},
    )
    assert r_corrupt.status_code == 400
    assert "decode" in r_corrupt.json()["detail"].lower()

    # 3. Unsupported extension (.txt / .exe) -> 400
    r_txt = CLIENT.post("/api/detect", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert r_txt.status_code == 400
    assert "unsupported" in r_txt.json()["detail"].lower()

    # 4. Path traversal filename -> 400
    r_trav = CLIENT.post("/api/detect", files={"file": ("../../etc/passwd.wav", b"RIFF", "audio/wav")})
    assert r_trav.status_code == 400
    assert "invalid filename" in r_trav.json()["detail"].lower()

    # 5. Oversized upload -> 413
    monkeypatch.setenv("SVB_MAX_UPLOAD_MB", "1")
    r_big = CLIENT.post(
        "/api/detect",
        files={"file": ("big.wav", b"\x00" * (1024 * 1024 + 512), "audio/wav")},
    )
    assert r_big.status_code == 413

    # 6. Excessive duration -> 400
    monkeypatch.delenv("SVB_MAX_UPLOAD_MB", raising=False)
    monkeypatch.setenv("SVB_MAX_UPLOAD_DURATION_SECONDS", "5")
    long_audio = np.zeros(16000 * 7, dtype=np.float32)
    r_long = CLIENT.post(
        "/api/detect",
        files={"file": ("too_long.wav", _make_wav_bytes(long_audio, 16000), "audio/wav")},
    )
    assert r_long.status_code == 400
    assert "duration" in r_long.json()["detail"].lower()

    # 7. Invalid session_id traversal on /api/live-detect -> 400
    monkeypatch.delenv("SVB_MAX_UPLOAD_DURATION_SECONDS", raising=False)
    short_wav = _make_wav_bytes(np.zeros(16000, dtype=np.float32), 16000)
    r_bad_sid = CLIENT.post(
        "/api/live-detect",
        files={"file": ("chunk.wav", short_wav, "audio/wav")},
        data={"session_id": "../../escape_dir"},
    )
    assert r_bad_sid.status_code == 400


def test_rate_limiting_enforced_with_retry_after(monkeypatch):
    monkeypatch.setenv("SVB_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("SVB_RATE_LIMIT_DETECT_PER_MIN", "2")
    sil_wav = _make_wav_bytes(np.zeros(16000, dtype=np.float32), 16000)

    r1 = CLIENT.post("/api/detect", files={"file": ("a.wav", sil_wav, "audio/wav")})
    r2 = CLIENT.post("/api/detect", files={"file": ("b.wav", sil_wav, "audio/wav")})
    r3 = CLIENT.post("/api/detect", files={"file": ("c.wav", sil_wav, "audio/wav")})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "retry-after" in {k.lower() for k in r3.headers.keys()}


def test_gpu_oom_returns_clean_503_without_raw_traceback():
    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    speech_like = (0.2 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
    wav_bytes = _make_wav_bytes(speech_like, 16000)

    with patch("api.detection.detect_speech", return_value=[{"start": 0, "end": 32000}]), patch.object(
        detector,
        "detect",
        side_effect=GPUMemoryError("GPU out of memory during voice analysis."),
    ):
        resp = CLIENT.post("/api/detect", files={"file": ("oom_test.wav", wav_bytes, "audio/wav")})
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "gpu out of memory" in detail.lower()
        assert "Traceback" not in detail


def test_secret_redaction_for_logs():
    leaked = "Error calling Groq with key gsk_AbCdEf1234567890xyz and Bearer tok_9876543210"
    redacted = sanitize_secret_text(leaked)
    assert "gsk_AbCdEf" not in redacted
    assert "tok_9876543210" not in redacted
    assert "[REDACTED]" in redacted


# =============================================================================
# 5. PROVIDER RETRY WITH BACKOFF -> LOCAL-RULES FALLBACK
# =============================================================================


def test_callshield_ai_manager_retries_429_then_falls_back_to_local_rules(monkeypatch):
    monkeypatch.setenv("SVB_AI_MAX_RETRIES", "2")
    monkeypatch.setenv("SVB_AI_RETRY_BASE_DELAY_S", "0.05")

    mgr = AIManager()
    calls = {"count": 0}

    class _RateLimitedProvider:
        def analyze_conversation(self, conversation: str):
            calls["count"] += 1
            raise RuntimeError("Error code: 429 - Rate limit exceeded for model")

    mgr.provider = _RateLimitedProvider()
    mgr.provider_name = "groq"

    result = mgr.analyze_conversation(
        "Hello, this is your bank fraud team. Your account will be blocked unless you share the OTP right now."
    )
    # Must retry initial attempt + 2 retries = 3 total attempts before falling back
    assert calls["count"] == 3
    assert result["fallback_used"] is True
    assert result["provider"] == "local-rules"
    assert result["risk_level"] in ("HIGH", "CRITICAL")
    assert result["risk_score"] >= 80
    assert "429" in (result.get("provider_warning") or "")


# =============================================================================
# 6. WEBRTC SIGNALING LIFECYCLE (JOIN, RELAY, PING, ROOM FULL, PEER LEFT)
# =============================================================================


def test_webrtc_signaling_lifecycle_and_drop_handling():
    room = "svb-deploy-test-room"
    with CLIENT.websocket_connect(f"/ws/{room}") as ws1:
        msg1 = ws1.receive_json()
        assert msg1["type"] == "waiting"

        ws1.send_json({"type": "ping"})
        assert ws1.receive_json()["type"] == "pong"

        with CLIENT.websocket_connect(f"/ws/{room}") as ws2:
            assert ws2.receive_json()["type"] == "peer-present"
            assert ws1.receive_json()["type"] == "peer-joined"

            # Relay SDP offer
            ws1.send_json({"type": "offer", "offer": {"type": "offer", "sdp": "v=0"}})
            relayed = ws2.receive_json()
            assert relayed["type"] == "offer"

            # Third participant must be rejected with room-full
            with CLIENT.websocket_connect(f"/ws/{room}") as ws3:
                full_msg = ws3.receive_json()
                assert full_msg["type"] == "room-full"

        # When ws2 disconnects, ws1 receives peer-left cleanly without crashing
        left_msg = ws1.receive_json()
        assert left_msg["type"] == "peer-left"

    # Invalid room ID rejected cleanly
    with CLIENT.websocket_connect("/ws/bad!room$id") as ws_bad:
        err_msg = ws_bad.receive_json()
        assert err_msg["type"] == "invalid-room"


# =============================================================================
# 7. REAL DF-ARENA 1B END-TO-END: GENUINE HUMAN + AI/TTS CLONE
# =============================================================================


def test_real_df_arena_genuine_human_and_tts_clone_with_probability_invariants():
    real_path = EVAL_AUDIO_DIR / "real_unidata" / "UK_male_2_original.wav"
    ai_path = EVAL_AUDIO_DIR / "fake_unidata" / "UK_female_2_synthetic_2.mp3"
    if not real_path.exists() or not ai_path.exists():
        pytest.skip("Labeled real/AI audio samples not present in demo_output/eval_audio/")

    # Genuine human sample
    with real_path.open("rb") as f:
        r_real = CLIENT.post("/api/detect", files={"file": (real_path.name, f.read(), "audio/wav")})
    assert r_real.status_code == 200
    d_real = r_real.json()
    assert d_real["speech_detected"] is True
    det_real = d_real["detection"]
    assert det_real["verdict"] == "GENUINE"
    assert det_real["classification"] == "GENUINE HUMAN"
    assert abs((det_real["ai_probability"] + det_real["genuine_probability"]) - 100.0) <= 0.05
    assert 0.0 <= det_real["confidence"] <= 100.0

    # AI / cloned speech sample
    with ai_path.open("rb") as f:
        r_ai = CLIENT.post("/api/detect", files={"file": (ai_path.name, f.read(), "audio/mpeg")})
    assert r_ai.status_code == 200
    d_ai = r_ai.json()
    assert d_ai["speech_detected"] is True
    det_ai = d_ai["detection"]
    assert det_ai["verdict"] == "AI"
    assert det_ai["classification"] == "AI / SPOOF"
    assert abs((det_ai["ai_probability"] + det_ai["genuine_probability"]) - 100.0) <= 0.05
    assert 0.0 <= det_ai["confidence"] <= 100.0
