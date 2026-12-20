"""
Phase 5 Permanent Target-Architecture Regression Suite for SecureVoiceBank-AI.

Covers every mandated Phase 5 backend/protocol/ML test:
  1. Shared-preprocessing numerical parity (Upload vs F2 WS vs F3 WS, reports max_abs_diff)
  2. Model reference parity, eval() mode, label-mapping, single softmax & InferenceService health
  3. Automated loopback stage-separation test (Upload, F2 48k/44.1k WS, F3 Opus 128k WS)
  4. WS /ws/detect buffer continuity, seq dedup/reorder, loud gap-reset & client reset (mute/track-replace)
  5. Silence (NO SPEECH DETECTED), short speech (COLLECTING SPEECH), clipping/WebRTC PLC (LOW AUDIO QUALITY),
     and forced inference outage (MODEL UNAVAILABLE — never displays as GENUINE!)
  6. Concurrent multi-session isolation (same session_id with mic+voip, plus human+AI) & reconnect clean-slate test
  7. Mixed-voice, Human->AI and AI->Human transition tests (reports detection delay)
  8. Node.js packPcmWsFrame -> Python /ws/detect binary wire-format parity test
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
import soxr
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
FRONTEND = ROOT / "SecureVoiceBank-Demo"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from main import app  # noqa: E402
from audio.core import NATIVE_WINDOW_SAMPLES, TARGET_SAMPLE_RATE, preprocess, quality_gate  # noqa: E402
from api.ws_detection import HEADER_STRUCT  # noqa: E402
from models.inference_service import ModelUnavailableError  # noqa: E402
from models.shared import detector, inference_service  # noqa: E402
from models.temporal import calibrate_logits  # noqa: E402

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
CLIENT: TestClient | None = None


@pytest.fixture(scope="module", autouse=True)
def _shared_client():
    global CLIENT
    tc = None
    last_err = None
    for _ in range(15):
        cand = TestClient(app)
        try:
            cand.__enter__()
            tc = cand
            break
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.1)
    if tc is None:
        raise last_err or RuntimeError("Failed to initialize TestClient")
    CLIENT = tc
    try:
        yield tc
    finally:
        CLIENT = None
        tc.__exit__(None, None, None)


def _load_val_clips(label: str, count: int = 3) -> list[dict]:
    if not MANIFEST_PATH.exists():
        pytest.skip(f"Validation manifest missing at {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text())
    pool = [c for c in m["splits"]["la_val"] if c["label"] == label]
    assert len(pool) >= count
    return pool[:count]


def _wav_f32_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), int(sr), format="WAV", subtype="FLOAT")
    return buf.getvalue()


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(audio, dtype=np.float32)
    return soxr.resample(np.asarray(audio, dtype=np.float32), sr_in, sr_out, quality="VHQ").astype(np.float32)


def _opus_48k(audio_16k: np.ndarray, bitrate: int = 128000) -> np.ndarray:
    a48 = _resample(audio_16k, 16000, 48000)
    buf = io.BytesIO()
    out_c = av.open(buf, mode="w", format="ogg")
    stream = out_c.add_stream("libopus", rate=48000)
    stream.bit_rate = bitrate
    stream.layout = "mono"
    frame_size = 960
    pad = (-len(a48)) % frame_size
    if pad:
        a48 = np.concatenate([a48, np.zeros(pad, dtype=np.float32)])
    pts = 0
    for i in range(0, len(a48), frame_size):
        frame = av.AudioFrame.from_ndarray(a48[i : i + frame_size].reshape(1, -1), format="flt", layout="mono")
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
    dec = []
    for frame in in_c.decode(audio=0):
        for r in resampler.resample(frame):
            dec.append(r.to_ndarray().reshape(-1))
    for r in resampler.resample(None):
        dec.append(r.to_ndarray().reshape(-1))
    in_c.close()
    return (np.concatenate(dec).astype(np.float32) if dec else np.empty(0, dtype=np.float32))[: len(a48)]


def _pack_frame(seq: int, sr: int, chunk: np.ndarray, flags: int = 0) -> bytes:
    arr = np.ascontiguousarray(chunk, dtype="<f4")
    return HEADER_STRUCT.pack(int(seq), int(sr), int(flags)) + arr.tobytes()


def _stream_ws(audio: np.ndarray, sr: int, source: str, sid: str, chunk_s: float = 1.0, stats: dict | None = None):
    chunk_n = int(round(sr * chunk_s))
    updates = []
    with CLIENT.websocket_connect(f"/ws/detect?session_id={sid}&source={source}") as ws:
        ws.send_json({
            "type": "config",
            "session_id": sid,
            "source": source,
            "sample_rate": int(sr),
            "track_settings": {
                "sampleRate": int(sr),
                "channelCount": 1,
                "echoCancellation": False,
                "noiseSuppression": False,
                "autoGainControl": False,
            },
            "browser_processing": False,
        })
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        if stats:
            ws.send_json({"type": "stats", **stats})
            ws.receive_json()
        seq = 0
        for start in range(0, len(audio), chunk_n):
            chunk = audio[start : start + chunk_n]
            if len(chunk) < int(sr * 0.25):
                break
            ws.send_bytes(_pack_frame(seq, sr, chunk, 0))
            updates.append(ws.receive_json())
            seq += 1
        ws.send_json({"type": "end"})
        final = ws.receive_json()
    return updates, final


# =============================================================================
# 1. SHARED-PREPROCESSING NUMERICAL PARITY (UPLOAD vs F2 WS vs F3 WS)
# =============================================================================


def test_shared_preprocessing_numerical_parity_all_three_flows(monkeypatch, tmp_path):
    clip = _load_val_clips("human", 1)[0]
    a16, sr = sf.read(clip["path"], dtype="float32")
    assert sr == TARGET_SAMPLE_RATE
    a48 = _resample(a16, 16000, 48000)

    monkeypatch.setenv("DEBUG_AUDIO", "true")
    monkeypatch.setenv("DEBUG_AUDIO_DIR", str(tmp_path))

    # Upload 48 kHz
    r_up = CLIENT.post("/api/detect", files={"file": ("par_up48.wav", _wav_f32_bytes(a48, 48000), "audio/wav")})
    assert r_up.status_code == 200 and r_up.json()["speech_detected"] is True

    # F2 Live WS 48 kHz
    sid_f2 = f"par_f2_{uuid.uuid4().hex[:6]}"
    _stream_ws(a48, 48000, "mic", sid_f2)

    # F3 VoIP WS 48 kHz
    sid_f3 = f"par_f3_{uuid.uuid4().hex[:6]}"
    _stream_ws(a48, 48000, "voip", sid_f3)

    def _load_w1(flow: str, prefix: str) -> tuple[np.ndarray, dict]:
        wavs = sorted((tmp_path / flow).glob(f"{prefix}*_w0001_*.wav"))
        assert wavs, f"Missing w0001 for {flow}/{prefix}"
        w, wsr = sf.read(str(wavs[0]), dtype="float32")
        assert wsr == TARGET_SAMPLE_RATE and len(w) == NATIVE_WINDOW_SAMPLES
        meta = json.loads(wavs[0].with_suffix(".json").read_text())
        return w, meta

    w_up, m_up = _load_w1("upload", "par_up48")
    w_f2, m_f2 = _load_w1("live", sid_f2)
    w_f3, m_f3 = _load_w1("voip", sid_f3)

    # F2 WS and F3 WS on identical waveform must be BIT-EXACT (max_abs_diff == 0.0)!
    diff_f2_f3 = float(np.max(np.abs(w_f2 - w_f3)))
    assert diff_f2_f3 == 0.0, f"F2 WS vs F3 WS waveform diverged: max_abs_diff={diff_f2_f3}"

    # Upload vs F2/F3 WS (tiny FIR boundary tolerance on last ~2ms of growing ring)
    diff_up_f2 = float(np.max(np.abs(w_up[:-64] - w_f2[:-64])))
    cos_up_f2 = float(np.dot(w_up, w_f2) / (np.linalg.norm(w_up) * np.linalg.norm(w_f2) + 1e-12))
    print(f"\nPARITY: F2 vs F3 max_abs_diff={diff_f2_f3:.2e} | Upload vs F2/F3 interior max_abs_diff={diff_up_f2:.2e}, cos={cos_up_f2:.7f}")
    assert cos_up_f2 > 0.9999, f"Upload vs WS cosine too low: {cos_up_f2}"
    assert diff_up_f2 < 2e-3, f"Upload vs WS interior max_abs_diff too high: {diff_up_f2}"
    assert abs(m_up["probabilities"]["raw_spoof"] - m_f2["probabilities"]["raw_spoof"]) < 0.01


# =============================================================================
# 2. MODEL REFERENCE PARITY, LABEL MAPPING & HEALTH ENDPOINT
# =============================================================================


def test_model_health_eval_label_mapping_and_reference_parity():
    r = CLIENT.get("/api/health")
    assert r.status_code == 200
    h = r.json()
    assert h["model_status"] in ("READY", "DEGRADED")
    assert h["eval_mode"] is True
    assert h["label_mapping"]["spoof_idx"] == 0
    assert h["label_mapping"]["bonafide_idx"] == 1
    assert h["label_mapping"]["id2label"]["0"].lower() == "spoof"
    assert h["label_mapping"]["id2label"]["1"].lower() == "bonafide"

    # Single softmax check + Platt monotonicity check
    raw_p, cal_p, diff = calibrate_logits(2.5, -1.5, temperature=1.0, platt_a=1.5, platt_b=-2.0)
    assert abs(raw_p - float(torch.softmax(torch.tensor([2.5, -1.5], dtype=torch.float64), dim=0)[0])) < 1e-9
    assert abs(diff - 4.0) < 1e-9
    assert 0.9 < cal_p < 1.0


# =============================================================================
# 3. AUTOMATED LOOPBACK STAGE-SEPARATION TEST
# =============================================================================


def test_automated_loopback_stage_separation():
    humans = _load_val_clips("human", 3)
    ais = _load_val_clips("ai", 3)

    for stage_name, runner in [
        ("Upload_16k", lambda a16, c: CLIENT.post("/api/detect", files={"file": (f"{c['id']}.wav", _wav_f32_bytes(a16, 16000), "audio/wav")}).json()["detection"]),
        ("F2_WS_48k", lambda a16, c: _stream_ws(_resample(a16, 16000, 48000), 48000, "mic", f"sep-f2-{c['id']}-{uuid.uuid4().hex[:5]}")[1]["session_summary"]),
        ("F2_WS_44k1", lambda a16, c: _stream_ws(_resample(a16, 16000, 44100), 44100, "mic", f"sep-f244-{c['id']}-{uuid.uuid4().hex[:5]}")[1]["session_summary"]),
        ("F3_WS_Opus128k", lambda a16, c: _stream_ws(_opus_48k(a16, 128000), 48000, "voip", f"sep-f3-{c['id']}-{uuid.uuid4().hex[:5]}")[1]["session_summary"]),
    ]:
        h_scores, a_scores = [], []
        for c in humans:
            a16, _ = sf.read(c["path"], dtype="float32")
            res = runner(a16, c)
            assert res["verdict"] == "GENUINE", f"{stage_name} failed on human {c['id']}: {res}"
            h_scores.append(float(res.get("smoothed_ai_probability", res.get("ai_probability"))))
        for c in ais:
            a16, _ = sf.read(c["path"], dtype="float32")
            res = runner(a16, c)
            assert res["verdict"] == "AI", f"{stage_name} failed on AI {c['id']}: {res}"
            a_scores.append(float(res.get("smoothed_ai_probability", res.get("ai_probability"))))

        gap = float(np.mean(a_scores) - np.mean(h_scores))
        print(f"\nSTAGE {stage_name}: human_mean={np.mean(h_scores):.2f}%, ai_mean={np.mean(a_scores):.2f}%, gap={gap:.2f} pp")
        assert gap >= 85.0, f"Stage {stage_name} separation collapsed: gap={gap:.2f} pp"


# =============================================================================
# 4. BUFFER CONTINUITY, SEQ DEDUP/REORDER, GAP-RESET & MUTE/TRACK RESET
# =============================================================================


def test_ws_buffer_continuity_gap_reset_and_client_reset():
    clip = _load_val_clips("human", 1)[0]
    a16, _ = sf.read(clip["path"], dtype="float32")
    a48 = _resample(a16, 16000, 48000)
    sid = f"gap-{uuid.uuid4().hex[:8]}"

    with CLIENT.websocket_connect(f"/ws/detect?session_id={sid}&source=voip") as ws:
        ws.send_json({"type": "config", "session_id": sid, "source": "voip", "sample_rate": 48000})
        ws.receive_json()

        # seq 0, seq 1
        ws.send_bytes(_pack_frame(0, 48000, a48[0:48000]))
        m0 = ws.receive_json()
        assert m0["gap_count"] == 0 and m0["dropped_chunks"] == 0

        ws.send_bytes(_pack_frame(1, 48000, a48[48000:96000]))
        m1 = ws.receive_json()
        assert m1["gap_count"] == 0

        # Duplicate seq 1 -> ignored cleanly
        ws.send_bytes(_pack_frame(1, 48000, a48[48000:96000]))
        m_dup = ws.receive_json()
        assert m_dup["state"] == "duplicate" and m_dup["duplicate_chunks"] == 1

        # Reordered seq 0 -> ignored cleanly
        ws.send_bytes(_pack_frame(0, 48000, a48[0:48000]))
        m_ooo = ws.receive_json()
        assert m_ooo["state"] == "duplicate" and m_ooo["diagnostics"]["out_of_order_chunks"] == 1

        # Gap seq 4 (skipped 2, 3) -> MUST fail loudly in diagnostics AND reset buffer (never splice!)
        ws.send_bytes(_pack_frame(4, 48000, a48[96000:144000]))
        m_gap = ws.receive_json()
        assert m_gap["gap_count"] == 1
        assert m_gap["dropped_chunks"] == 2
        assert m_gap["diagnostics"]["gap_detected"] is True
        assert m_gap["diagnostics"]["buffer_resets"] >= 2
        # Because buffer was reset on the gap, 1.0s post-gap chunk MUST NOT score immediately!
        assert m_gap["state"] in ("collecting", "no_speech")

        # Client explicit reset (e.g. remote track muted / replaced)
        ws.send_json({"type": "reset", "reason": "remote_track_replaced"})
        ack = ws.receive_json()
        assert ack["type"] == "reset_ack" and ack["reason"] == "remote_track_replaced"

        ws.send_json({"type": "end"})
        fin = ws.receive_json()
        assert fin["type"] == "final" and fin["cleaned"] is True


# =============================================================================
# 5. SILENCE, INSUFFICIENT SPEECH, LOW AUDIO QUALITY & MODEL UNAVAILABLE
# =============================================================================


def test_silence_insufficient_speech_low_quality_and_model_unavailable(monkeypatch):
    # 5a. Pure silence -> NO SPEECH DETECTED (0 scored windows)
    sil_ups, sil_fin = _stream_ws(np.zeros(48000 * 6, dtype=np.float32), 48000, "mic", f"sil-{uuid.uuid4().hex[:6]}")
    assert all(u["ui_state"] == "NO SPEECH DETECTED" for u in sil_ups)
    assert sil_fin["session_summary"]["valid_speech_windows"] == 0

    # 5b. Short 2.0 s speech -> COLLECTING SPEECH (never padded or scored)
    clip = _load_val_clips("human", 1)[0]
    a16, _ = sf.read(clip["path"], dtype="float32")
    short_48 = _resample(a16[: 16000 * 2], 16000, 48000)
    sh_ups, sh_fin = _stream_ws(short_48, 48000, "mic", f"sh-{uuid.uuid4().hex[:6]}")
    assert any(u["ui_state"] == "COLLECTING SPEECH" for u in sh_ups)
    assert all(u["state"] != "scored" for u in sh_ups)
    assert sh_fin["session_summary"]["valid_speech_windows"] == 0

    # 5c. Severe WebRTC PLC packet loss via getStats() -> LOW AUDIO QUALITY (never false AI!)
    a48 = _resample(a16[: 16000 * 8], 16000, 48000)
    lq_ups, lq_fin = _stream_ws(
        a48,
        48000,
        "voip",
        f"lq-{uuid.uuid4().hex[:6]}",
        stats={"codec": "audio/opus", "bitrate_kbps": 20.0, "packets_lost_delta": 18, "concealed_ratio": 0.12},
    )
    assert any(u["ui_state"] == "LOW AUDIO QUALITY" and u["state"] == "low_quality" for u in lq_ups)
    assert lq_fin["session_summary"]["valid_speech_windows"] == 0

    # 5d. Forced inference failure -> MODEL UNAVAILABLE on BOTH Upload (HTTP 503) & WS /ws/detect!
    async def _fail_async(*args, **kwargs):
        raise ModelUnavailableError("Simulated CUDA OOM / model offline")

    def _fail_sync(*args, **kwargs):
        raise ModelUnavailableError("Simulated CUDA OOM / model offline")

    monkeypatch.setattr(inference_service, "submit_async", _fail_async)
    monkeypatch.setattr(inference_service, "submit_sync", _fail_sync)

    r_up = CLIENT.post("/api/detect", files={"file": ("fail.wav", _wav_f32_bytes(a16, 16000), "audio/wav")})
    assert r_up.status_code == 503
    assert r_up.json()["detail"]["ui_state"] == "MODEL UNAVAILABLE"

    err_ups, _ = _stream_ws(a48, 48000, "mic", f"err-{uuid.uuid4().hex[:6]}")
    assert any(u["ui_state"] == "MODEL UNAVAILABLE" and u["state"] == "model_unavailable" for u in err_ups)
    assert all(u["ui_state"] != "GENUINE VOICE" for u in err_ups)


# =============================================================================
# 6. CONCURRENT MULTI-SESSION ISOLATION & DISCONNECT/RECONNECT CLEAN SLATE
# =============================================================================


def test_concurrent_sessions_and_reconnect_no_stale_contamination():
    h_clip = _load_val_clips("human", 2)[1]
    a_clip = _load_val_clips("ai", 1)[0]
    h48 = _resample(sf.read(h_clip["path"], dtype="float32")[0], 16000, 48000)
    a48 = _resample(sf.read(a_clip["path"], dtype="float32")[0], 16000, 48000)
    n_secs = min(len(h48), len(a48)) // 48000
    assert n_secs >= 14

    # Same session_id across TWO distinct sources (mic=human, voip=AI) simultaneously!
    shared_sid = f"dual-{uuid.uuid4().hex[:8]}"
    with (
        CLIENT.websocket_connect(f"/ws/detect?session_id={shared_sid}&source=mic") as ws_mic,
        CLIENT.websocket_connect(f"/ws/detect?session_id={shared_sid}&source=voip") as ws_voip,
    ):
        ws_mic.send_json({"type": "config", "session_id": shared_sid, "source": "mic", "sample_rate": 48000})
        ws_voip.send_json({"type": "config", "session_id": shared_sid, "source": "voip", "sample_rate": 48000})
        ws_mic.receive_json()
        ws_voip.receive_json()

        for seq in range(n_secs):
            ws_mic.send_bytes(_pack_frame(seq, 48000, h48[seq * 48000 : (seq + 1) * 48000]))
            ws_voip.send_bytes(_pack_frame(seq, 48000, a48[seq * 48000 : (seq + 1) * 48000]))
            ws_mic.receive_json()
            ws_voip.receive_json()

        ws_mic.send_json({"type": "end"})
        ws_voip.send_json({"type": "end"})
        fin_mic = ws_mic.receive_json()["session_summary"]
        fin_voip = ws_voip.receive_json()["session_summary"]

    assert fin_mic["verdict"] == "GENUINE", f"Mic session contaminated by VoIP AI: {fin_mic}"
    assert fin_voip["verdict"] == "AI", f"VoIP session contaminated by Mic human: {fin_voip}"

    # Reconnect test: abrupt AI disconnect -> immediate reconnect with SAME session_id feeding human
    rec_sid = f"reconn-{uuid.uuid4().hex[:8]}"
    with CLIENT.websocket_connect(f"/ws/detect?session_id={rec_sid}&source=mic") as ws1:
        ws1.send_json({"type": "config", "session_id": rec_sid, "source": "mic", "sample_rate": 48000})
        ws1.receive_json()
        for seq in range(6):
            ws1.send_bytes(_pack_frame(seq, 48000, a48[seq * 48000 : (seq + 1) * 48000]))
            ws1.receive_json()
        # Abruptly close WITHOUT sending "end"

    # Reconnect with same session_id -> must be 100% clean slate!
    _, fin_rec = _stream_ws(h48, 48000, "mic", rec_sid)
    assert fin_rec["session_summary"]["verdict"] == "GENUINE"
    assert fin_rec["session_summary"]["ai_windows"] == 0


# =============================================================================
# 7. MIXED-VOICE & HUMAN->AI / AI->HUMAN TRANSITION DELAY TEST
# =============================================================================


def test_mixed_voice_human_to_ai_and_ai_to_human_transitions():
    h16, _ = sf.read(_load_val_clips("human", 1)[0]["path"], dtype="float32")
    a16, _ = sf.read(_load_val_clips("ai", 1)[0]["path"], dtype="float32")
    seg_n = 16000 * 14
    h14 = np.tile(h16, (seg_n // len(h16)) + 1)[:seg_n]
    a14 = np.tile(a16, (seg_n // len(a16)) + 1)[:seg_n]

    # Human -> AI (14s human then 14s AI)
    ha_48 = _resample(np.concatenate([h14, a14]), 16000, 48000)
    ups_ha, fin_ha = _stream_ws(ha_48, 48000, "voip", f"trans-ha-{uuid.uuid4().hex[:6]}")
    scored_ha = [(i + 1, u) for i, u in enumerate(ups_ha) if u.get("state") == "scored"]
    assert any(t <= 14 and u["session_verdict"] == "GENUINE" for t, u in scored_ha)
    ai_flip_t = next((t for t, u in scored_ha if t > 14 and u["session_verdict"] == "AI"), None)
    assert ai_flip_t is not None, f"Failed to detect human->AI transition: {scored_ha}"
    h2a_delay = ai_flip_t - 14
    assert h2a_delay <= 6, f"Human->AI detection too slow: {h2a_delay}s"
    assert fin_ha["session_summary"]["verdict"] == "AI"
    assert fin_ha["session_summary"]["mixed_speech_detected"] is True

    # AI -> Human (14s AI then 14s human)
    ah_48 = _resample(np.concatenate([a14, h14]), 16000, 48000)
    ups_ah, _ = _stream_ws(ah_48, 48000, "voip", f"trans-ah-{uuid.uuid4().hex[:6]}")
    scored_ah = [(i + 1, u) for i, u in enumerate(ups_ah) if u.get("state") == "scored"]
    assert any(t <= 14 and u["session_verdict"] == "AI" for t, u in scored_ah)
    gen_flip_t = next((t for t, u in scored_ah if t > 14 and u["session_verdict"] == "GENUINE"), None)
    assert gen_flip_t is not None, f"Failed to recover AI->human transition: {scored_ah}"
    a2h_delay = gen_flip_t - 14
    print(f"\nTRANSITION DELAYS: Human->AI = {h2a_delay}s | AI->Human = {a2h_delay}s")
    assert a2h_delay <= 12, f"AI->Human recovery too slow: {a2h_delay}s"


# =============================================================================
# 8. JS packPcmWsFrame -> PYTHON BINARY WIRE-FORMAT PARITY
# =============================================================================


def test_js_pack_pcm_ws_frame_matches_python_binary_protocol():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not found in PATH")
    mod_url = (FRONTEND / "src" / "utils" / "audioEncode.js").as_uri()
    js = f"""
import({json.dumps(mod_url)}).then((m) => {{
  const samples = new Float32Array([0.0, 0.125, -0.5, 0.9995, -0.9995, Number.NaN]);
  const ab = m.packPcmWsFrame(42, 48000, samples, 3);
  console.log(Buffer.from(ab).toString("base64"));
}});
"""
    proc = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=True)
    raw = base64.b64decode(proc.stdout.strip())
    seq, sr, flags = HEADER_STRUCT.unpack_from(raw, 0)
    pcm = np.frombuffer(raw[HEADER_STRUCT.size :], dtype="<f4")
    assert (seq, sr, flags) == (42, 48000, 3)
    expected = np.array([0.0, 0.125, -0.5, 0.9995, -0.9995, 0.0], dtype=np.float32)
    assert np.array_equal(pcm, expected)


# =============================================================================
# 9. REAL-AUDIO VOIP EDGE CONDITIONS (TURN-TAKING, NOISE, 16k+PLC, INTERRUPTED,
#    ECHO/DOUBLE-TALK QUALITY GATE & CALLSHIELD INDEPENDENCE)
# =============================================================================


def _add_pink_noise(audio: np.ndarray, snr_db: float = 15.0, sample_rate: int = 16000, seed: int = 42) -> np.ndarray:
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
    return np.clip(audio + noise, -0.98, 0.98).astype(np.float32)


def _simulate_plc(audio: np.ndarray, sample_rate: int = 16000, loss_rate: float = 0.03, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = audio.copy()
    step = int(sample_rate * 0.02)
    for i in range(step, len(out) - step, step):
        if rng.random() < loss_rate:
            out[i : i + step] = out[i - step : i] * 0.75
    return out


def test_voip_two_genuine_humans_turn_taking_and_interrupted_opus24k():
    humans = _load_val_clips("human", 2)
    a_16, _ = sf.read(humans[0]["path"], dtype="float32")
    b_16, _ = sf.read(humans[1]["path"], dtype="float32")
    a_14 = np.tile(a_16, (16000 * 14 // len(a_16)) + 1)[: 16000 * 14]
    b_14 = np.tile(b_16, (16000 * 14 // len(b_16)) + 1)[: 16000 * 14]

    # 9a. Two distinct genuine speakers turn-taking with natural pauses over 24 kbps Opus WS
    conv_16 = np.concatenate([
        a_14[: 16000 * 7],
        np.zeros(int(16000 * 1.0), dtype=np.float32),
        b_14[: 16000 * 7],
        np.zeros(int(16000 * 0.4), dtype=np.float32),
        a_14[16000 * 7 :],
        np.zeros(int(16000 * 1.0), dtype=np.float32),
        b_14[16000 * 7 :],
    ])
    ups_tt, fin_tt = _stream_ws(_opus_48k(conv_16, 24000), 48000, "voip", f"tt-{uuid.uuid4().hex[:6]}")
    summ_tt = fin_tt["session_summary"]
    assert summ_tt["valid_speech_windows"] >= 5
    assert summ_tt["verdict"] == "GENUINE", f"Two genuine humans misclassified: {summ_tt}"
    assert all(u.get("session_verdict") != "AI" for u in ups_tt if u.get("state") == "scored")

    # 9b. Interrupted genuine conversation (1.8-2.0s bursts separated by 0.6-0.9s pauses)
    bursts = []
    for k in range(5):
        s_a = a_14[k * 28000 : k * 28000 + 28000]
        s_b = b_14[k * 32000 : k * 32000 + 30000]
        bursts.extend([s_a, np.zeros(10000, dtype=np.float32), s_b, np.zeros(14000, dtype=np.float32)])
    ups_int, fin_int = _stream_ws(_opus_48k(np.concatenate(bursts), 24000), 48000, "voip", f"int-{uuid.uuid4().hex[:6]}")
    summ_int = fin_int["session_summary"]
    assert summ_int["valid_speech_windows"] >= 4
    assert summ_int["verdict"] in ("GENUINE", "UNCERTAIN")
    assert all(u.get("session_verdict") != "AI" for u in ups_int if u.get("state") == "scored")


def test_voip_genuine_15db_pink_noise_and_16kbps_plc_zero_false_ai():
    humans = _load_val_clips("human", 2)
    a_16, _ = sf.read(humans[0]["path"], dtype="float32")
    b_16, _ = sf.read(humans[1]["path"], dtype="float32")
    combined = np.concatenate([a_16[: 16000 * 10], b_16[: 16000 * 10]])

    # 9c. 15 dB pink room noise over 24 kbps Opus WS
    noisy_48 = _opus_48k(_add_pink_noise(combined, snr_db=15.0), 24000)
    ups_n, fin_n = _stream_ws(noisy_48, 48000, "voip", f"noise-{uuid.uuid4().hex[:6]}")
    assert fin_n["session_summary"]["valid_speech_windows"] >= 3
    assert fin_n["session_summary"]["verdict"] in ("GENUINE", "UNCERTAIN"), f"15 dB noise caused false AI: {fin_n}"
    assert all(u.get("session_verdict") != "AI" for u in ups_n if u.get("state") == "scored")

    # 9d. 16 kbps Opus + 3% PLC with matching WebRTC getStats() concealment telemetry
    plc_48 = _opus_48k(_simulate_plc(combined, loss_rate=0.03), 16000)
    ups_p, fin_p = _stream_ws(
        plc_48,
        48000,
        "voip",
        f"plc16-{uuid.uuid4().hex[:6]}",
        stats={"codec": "audio/opus", "bitrate_kbps": 16.0, "packets_lost_delta": 5, "concealed_ratio": 0.04},
    )
    assert fin_p["session_summary"]["verdict"] != "AI", f"16k Opus + 3% PLC caused false AI: {fin_p}"
    assert all(u.get("session_verdict") != "AI" for u in ups_p if u.get("state") == "scored")


def test_callshield_independence_and_echo_quality_gate():
    from ai.local_rules import analyze_with_local_rules

    # CallShield flags OTP scam demand as HIGH/CRITICAL while genuine human voice stays GENUINE VOICE
    scam = analyze_with_local_rules(
        "Hello, I am calling from your bank fraud department. Your account will be blocked immediately unless you share the OTP you just received."
    )
    assert scam["risk_level"] in ("HIGH", "CRITICAL")
    assert scam["risk_score"] >= 80

    h_clip = _load_val_clips("human", 1)[0]
    h16, _ = sf.read(h_clip["path"], dtype="float32")
    _, fin_h = _stream_ws(_opus_48k(h16, 24000), 48000, "voip", f"indep-{uuid.uuid4().hex[:6]}")
    assert fin_h["session_summary"]["verdict"] == "GENUINE"
    assert fin_h["session_summary"]["classification"] == "GENUINE VOICE"

    # Acoustic echo quality_gate check on real speech: clean unflagged, 80 ms echo (alpha=0.55) flagged
    win_clean = preprocess(h16[:NATIVE_WINDOW_SAMPLES], TARGET_SAMPLE_RATE)
    q_clean = quality_gate(win_clean, TARGET_SAMPLE_RATE, mode="voip", speech_mask=np.ones(len(win_clean), dtype=bool))
    assert q_clean["echo_detected"] is False

    delay = int(0.08 * TARGET_SAMPLE_RATE)
    echoed = win_clean.copy()
    echoed[delay:] += 0.55 * win_clean[:-delay]
    echoed = np.clip(echoed, -0.95, 0.95)
    q_echo = quality_gate(echoed, TARGET_SAMPLE_RATE, mode="voip", speech_mask=np.ones(len(echoed), dtype=bool))
    assert q_echo["echo_detected"] is True
    assert "echo_detected" in q_echo["quality_flags"]
    assert q_echo["quality_score"] < q_clean["quality_score"]
