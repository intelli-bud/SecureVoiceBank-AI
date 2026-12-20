"""
Permanent regression tests for SecureVoiceBank-AI Live Mic, VoIP, and Upload accuracy.

Covers:
  - STEP 0: DEBUG_AUDIO env flag (off by default, dumps exact float32 WAV + JSON across
            upload/live/voip) and Upload vs Live 16k/48k/44.1k zero-lag tensor parity.
  - STEP 1: DF-Arena 1B eval mode, id2label mapping (spoof vs bonafide), no double-sigmoid
            or label inversion, and parity with official HuggingFace antispoofing pipeline.
  - STEP 2: Kaiser-sinc full-passband resampling, sequence continuity (dedup + gap reset),
            silence/short-speech gating (no zero-padding), concurrent session isolation &
            cleanup, and AudioWorklet stereo downmix / sequence continuity.
  - STEP 3: Lossless Float32 WAV encoding, explicit little-endian PCM16 encoding, and
            128 kbps non-DTX fullband Opus WebRTC SDP munging.
"""
from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
import soxr
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
FRONTEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Demo"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app
from models.detector import SAMPLE_RATE, WINDOW_SAMPLES
from models.shared import detector
from models.temporal import calibrate_logits
from utils.audio_utils import resample_to_16k
from utils.debug_audio import is_debug_audio_enabled

LA_DEV_ROOT = Path(r"D:\SecureVoiceBank-AI\LA\LA")
CLIENT: TestClient | None = None


@pytest.fixture(scope="module", autouse=True)
def _shared_client():
    global CLIENT
    tc = None
    last_err: Exception | None = None
    for _ in range(15):
        cand = TestClient(app)
        try:
            cand.__enter__()
            tc = cand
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


def _float32_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), int(sr), format="WAV", subtype="FLOAT")
    return buf.getvalue()


def _upsample(audio_16k: np.ndarray, target_sr: int) -> np.ndarray:
    if target_sr == 16000:
        return audio_16k.astype(np.float32, copy=True)
    return soxr.resample(audio_16k.astype(np.float32), 16000, target_sr, quality="VHQ").astype(np.float32)


def _opus_roundtrip_48k(audio_16k: np.ndarray, bitrate: int = 128000) -> np.ndarray:
    audio_48k = _upsample(audio_16k, 48000)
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
            audio_48k[i : i + frame_size].reshape(1, -1), format="flt", layout="mono"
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
        for r in resampler.resample(frame):
            decoded.append(r.to_ndarray().reshape(-1))
    for r in resampler.resample(None):
        decoded.append(r.to_ndarray().reshape(-1))
    in_c.close()
    out = np.concatenate(decoded).astype(np.float32) if decoded else np.empty(0, dtype=np.float32)
    return out[: len(audio_48k)]


def _load_la_dev_sample(label: str, min_seconds: float = 10.0, spk_offset: int = 0) -> np.ndarray:
    proto = LA_DEV_ROOT / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"
    flac_dir = LA_DEV_ROOT / "ASVspoof2019_LA_dev" / "flac"
    if not proto.exists() or not flac_dir.exists():
        pytest.skip(f"LA dev dataset not present at {LA_DEV_ROOT}")
    by_spk: dict[str, list[Path]] = {}
    for line in proto.read_text().splitlines():
        spk, utt, _, _, lab = line.split()
        if lab != label:
            continue
        p = flac_dir / f"{utt}.flac"
        if p.exists():
            by_spk.setdefault(spk, []).append(p)
    spks = sorted(by_spk.keys())
    if len(spks) <= spk_offset:
        pytest.skip(f"Not enough {label} speakers in LA dev")
    spk = spks[spk_offset]
    pause = np.zeros(int(16000 * 0.35), dtype=np.float32)
    parts: list[np.ndarray] = []
    total = 0
    for p in by_spk[spk]:
        arr, sr = sf.read(str(p), dtype="float32")
        assert sr == 16000
        parts.extend([arr, pause])
        total += len(arr) + len(pause)
        if total >= int(16000 * min_seconds):
            break
    return np.concatenate(parts)[: int(16000 * (min_seconds + 2.0))]


def _replay_stream(
    audio: np.ndarray,
    sr: int,
    source: str,
    session_id: str,
    chunk_seconds: float = 2.0,
) -> tuple[list[dict], dict]:
    chunk_n = int(round(sr * chunk_seconds))
    responses = []
    seq = 0
    for start in range(0, len(audio), chunk_n):
        chunk = audio[start : start + chunk_n]
        if len(chunk) < int(sr * 0.25):
            break
        resp = CLIENT.post(
            "/api/live-detect",
            files={"file": (f"{source}_{seq}.wav", _float32_wav_bytes(chunk, sr), "audio/wav")},
            data={"session_id": session_id, "source": source, "seq": str(seq)},
        )
        assert resp.status_code == 200, resp.text
        responses.append(resp.json())
        seq += 1
    end_resp = CLIENT.post(f"/api/live-detect/end?session_id={session_id}")
    assert end_resp.status_code == 200, end_resp.text
    return responses, end_resp.json()["session_summary"]


# =============================================================================
# STEP 1: MODEL USAGE, LABEL MAPPING, SOFTMAX & OFFICIAL PIPELINE PARITY
# =============================================================================


def test_step1_model_eval_id2label_and_exact_softmax_no_double_sigmoid():
    assert detector.model.training is False, "DF-Arena 1B must be in eval() mode!"
    id2label = {int(k): str(v).lower() for k, v in detector.model.config.id2label.items()}
    assert id2label[detector.spoof_idx] == "spoof"
    assert id2label[detector.bonafide_idx] == "bonafide"
    assert detector.spoof_idx != detector.bonafide_idx

    # Verify calibrate_logits implements exact 2-class softmax (no double-sigmoid or inversion)
    for spoof_l, bona_l in [(3.5, -2.0), (-4.0, 2.5), (0.0, 0.0), (1.2, 1.8)]:
        raw_p, cal_p, diff = calibrate_logits(spoof_l, bona_l, temperature=1.0)
        expected = float(torch.softmax(torch.tensor([spoof_l, bona_l], dtype=torch.float64), dim=0)[0])
        assert abs(raw_p - expected) < 1e-9
        assert abs(cal_p - expected) < 1e-9
        assert abs(diff - (spoof_l - bona_l)) < 1e-9


def test_step1_official_pipeline_parity_and_label_direction():
    human = _load_la_dev_sample("bonafide", min_seconds=6.0, spk_offset=0)[:WINDOW_SAMPLES]
    ai = _load_la_dev_sample("spoof", min_seconds=6.0, spk_offset=0)[:WINDOW_SAMPLES]

    res_h = detector._analyze_window(human, temperature=1.0)
    res_a = detector._analyze_window(ai, temperature=1.0)

    # Human must have bonafide_logit > spoof_logit; AI must have spoof_logit > bonafide_logit
    assert res_h["raw_logits"][1] > res_h["raw_logits"][0], f"Inverted human logits: {res_h}"
    assert res_h["raw_ai_probability"] < 0.25, f"Human raw P(spoof) too high: {res_h}"
    assert res_a["raw_logits"][0] > res_a["raw_logits"][1], f"Inverted AI logits: {res_a}"
    assert res_a["raw_ai_probability"] > 0.75, f"AI raw P(spoof) too low: {res_a}"

    # Verify agreement with official transformers antispoofing pipeline output
    # Note: VoiceDetector may run in fp16 on <8.5 GB GPU; cast input accordingly for parity check.
    with detector._infer_lock, torch.inference_mode():
        fe_out = detector.feature_extractor(human)["input_values"]
        if not isinstance(fe_out, torch.Tensor):
            fe_out = torch.as_tensor(fe_out, dtype=torch.float32)
        dtype = torch.float16 if (detector.use_half and detector.device.startswith("cuda")) else torch.float32
        direct_logits = detector.model(input_values=fe_out.to(detector.device, dtype=dtype))["logits"].float()[0]
        direct_p_spoof = float(torch.softmax(direct_logits, dim=-1)[detector.spoof_idx].item())

    assert abs(res_h["raw_ai_probability"] - direct_p_spoof) < 1e-5


# =============================================================================
# STEP 0: DEBUG_AUDIO FLAG & UPLOAD vs LIVE TENSOR PARITY
# =============================================================================


def test_step0_debug_audio_off_by_default_and_dumps_all_three_flows(monkeypatch, tmp_path):
    monkeypatch.delenv("DEBUG_AUDIO", raising=False)
    assert is_debug_audio_enabled() is False

    monkeypatch.setenv("DEBUG_AUDIO", "false")
    assert is_debug_audio_enabled() is False

    speech = _load_la_dev_sample("bonafide", min_seconds=10.0, spk_offset=1)
    monkeypatch.setenv("DEBUG_AUDIO", "true")
    monkeypatch.setenv("DEBUG_AUDIO_DIR", str(tmp_path))
    assert is_debug_audio_enabled() is True

    # 1. Upload
    r_up = CLIENT.post(
        "/api/detect",
        files={"file": ("dbg_upload.wav", _float32_wav_bytes(speech, 16000), "audio/wav")},
    )
    assert r_up.status_code == 200 and r_up.json()["speech_detected"] is True

    # 2. Live Mic
    _replay_stream(speech, 16000, "live", f"dbg-live-{uuid.uuid4().hex[:8]}")

    # 3. VoIP
    _replay_stream(_upsample(speech, 48000), 48000, "voip", f"dbg-voip-{uuid.uuid4().hex[:8]}")

    required_keys = {
        "flow",
        "sample_rate",
        "length_samples",
        "rms",
        "peak",
        "clipping_pct",
        "nan_count",
        "vad_speech_pct",
        "model_raw_logits",
        "probabilities",
        "label_mapping",
        "latency_ms",
    }
    for flow in ("upload", "live", "voip"):
        flow_dir = tmp_path / flow
        wavs = sorted(flow_dir.glob("*.wav"))
        jsons = sorted(flow_dir.glob("*.json"))
        assert len(wavs) >= 1, f"No DEBUG_AUDIO WAV dumped for flow={flow}"
        assert len(jsons) == len(wavs)
        info = sf.info(str(wavs[0]))
        assert info.samplerate == SAMPLE_RATE
        assert info.subtype == "FLOAT"
        assert info.frames == WINDOW_SAMPLES
        meta = json.loads(jsons[0].read_text())
        assert required_keys.issubset(meta.keys()), f"Missing keys in {flow} meta: {required_keys - set(meta.keys())}"
        assert meta["sample_rate"] == SAMPLE_RATE
        assert meta["length_samples"] == WINDOW_SAMPLES
        assert meta["nan_count"] == 0


def test_step0_upload_vs_live_tensor_parity_zero_lag(monkeypatch, tmp_path):
    speech = _load_la_dev_sample("bonafide", min_seconds=10.0, spk_offset=2)
    monkeypatch.setenv("DEBUG_AUDIO", "true")
    monkeypatch.setenv("DEBUG_AUDIO_DIR", str(tmp_path))

    def _first_window(flow: str, prefix: str) -> tuple[np.ndarray, dict]:
        wavs = sorted((tmp_path / flow).glob(f"{prefix}*_w0001_*.wav"))
        assert wavs, f"Missing w0001 for {flow}/{prefix}"
        w, sr = sf.read(str(wavs[0]), dtype="float32")
        assert sr == SAMPLE_RATE and len(w) == WINDOW_SAMPLES
        meta = json.loads(wavs[0].with_suffix(".json").read_text())
        return w, meta

    # Upload 16 kHz
    r_up = CLIENT.post(
        "/api/detect",
        files={"file": ("parity_up.wav", _float32_wav_bytes(speech, 16000), "audio/wav")},
    )
    assert r_up.status_code == 200
    w_up, m_up = _first_window("upload", "parity_up")

    # Live 16 kHz (bit-exact parity expected)
    sid16 = f"parity16_{uuid.uuid4().hex[:6]}"
    _replay_stream(speech, 16000, "live", sid16)
    w_l16, m_l16 = _first_window("live", sid16)

    cos16 = float(np.dot(w_up, w_l16) / (np.linalg.norm(w_up) * np.linalg.norm(w_l16) + 1e-12))
    max_diff16 = float(np.max(np.abs(w_up - w_l16)))
    assert cos16 > 0.99999, f"Upload vs Live 16k cosine too low: {cos16}"
    assert max_diff16 < 1e-4, f"Upload vs Live 16k max_abs_diff too high: {max_diff16}"
    assert abs(m_up["probabilities"]["raw_spoof"] - m_l16["probabilities"]["raw_spoof"]) < 0.001

    # Live 48 kHz and 44.1 kHz vs Upload at the SAME native sample rate (zero-lag resampling parity)
    for sr in (48000, 44100):
        sig_sr = _upsample(speech, sr)
        r_up_sr = CLIENT.post(
            "/api/detect",
            files={"file": (f"parity_up{sr}.wav", _float32_wav_bytes(sig_sr, sr), "audio/wav")},
        )
        assert r_up_sr.status_code == 200
        w_up_sr, m_up_sr = _first_window("upload", f"parity_up{sr}")

        sid = f"parity{sr}_{uuid.uuid4().hex[:6]}"
        _replay_stream(sig_sr, sr, "live", sid)
        w_l, m_l = _first_window("live", sid)
        cos = float(np.dot(w_up_sr, w_l) / (np.linalg.norm(w_up_sr) * np.linalg.norm(w_l) + 1e-12))
        assert cos > 0.9999, f"Upload vs Live {sr} Hz cosine too low (possible lag/aliasing): {cos}"
        assert abs(m_up_sr["probabilities"]["raw_spoof"] - m_l["probabilities"]["raw_spoof"]) < 0.03


# =============================================================================
# STEP 2: RESAMPLER PASSBAND, SEQ CONTINUITY, SILENCE GATING, ISOLATION, WORKLET
# =============================================================================


def test_step2_resampler_preserves_full_passband_and_rejects_aliasing():
    sr_in = 48000
    n = sr_in * 2
    t = np.arange(n, dtype=np.float64) / sr_in
    # 1 kHz + 7.5 kHz (near 8 kHz Nyquist in-band) + 12 kHz (out-of-band; would alias to 4 kHz!)
    sig = (
        0.3 * np.sin(2 * math.pi * 1000.0 * t)
        + 0.3 * np.sin(2 * math.pi * 7500.0 * t)
        + 0.3 * np.sin(2 * math.pi * 12000.0 * t)
    ).astype(np.float32)

    out, out_sr = resample_to_16k(sig, sr_in)
    assert out_sr == 16000
    assert len(out) == 32000

    # Analyze interior (skip 0.1s edges)
    mid = out[1600:-1600]
    spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid))))
    freqs = np.fft.rfftfreq(len(mid), d=1.0 / 16000.0)

    def _band_peak_db(f_hz: float) -> float:
        mask = np.abs(freqs - f_hz) <= 50.0
        return float(20.0 * np.log10(max(float(np.max(spec[mask])), 1e-12)))

    p_1k = _band_peak_db(1000.0)
    p_7500 = _band_peak_db(7500.0)
    p_alias_4k = _band_peak_db(4000.0)

    assert p_1k - p_7500 < 1.0, f"Excessive passband droop at 7.5 kHz: {p_1k - p_7500:.2f} dB"
    assert p_1k - p_alias_4k > 60.0, f"Insufficient anti-aliasing at 12->4 kHz: {p_1k - p_alias_4k:.2f} dB"


def test_step2_sequence_continuity_dedup_and_gap_reset():
    speech = _load_la_dev_sample("bonafide", min_seconds=8.0, spk_offset=0)
    sr = 48000
    a48 = _upsample(speech, sr)
    chunk_n = sr * 2
    sid = f"seq-test-{uuid.uuid4().hex[:8]}"

    def _post(idx: int, seq: int):
        ch = a48[idx * chunk_n : (idx + 1) * chunk_n]
        r = CLIENT.post(
            "/api/live-detect",
            files={"file": (f"c{seq}.wav", _float32_wav_bytes(ch, sr), "audio/wav")},
            data={"session_id": sid, "source": "live", "seq": str(seq)},
        )
        assert r.status_code == 200, r.text
        return r.json()

    r0 = _post(0, 0)
    assert r0["success"] is True and r0["dropped_chunks"] == 0 and r0["duplicate_chunks"] == 0

    r1 = _post(1, 1)
    assert r1["dropped_chunks"] == 0
    assert r1["duplicate_chunks"] == 0

    # Duplicate seq=1 must be ignored cleanly
    r_dup = _post(1, 1)
    assert r_dup["state"] == "duplicate"
    assert r_dup["duplicate_chunks"] == 1

    # Gap seq=4 (missing seq 2 and 3) must report 2 dropped chunks and reset cleanly
    r_gap = _post(2, 4)
    assert r_gap["dropped_chunks"] == 2
    assert r_gap["duplicate_chunks"] == 1

    end = CLIENT.post(f"/api/live-detect/end?session_id={sid}")
    assert end.status_code == 200 and end.json()["cleaned"] is True


def test_step2_silence_and_short_speech_never_padded_or_misclassified():
    # Pure silence
    sil_sid = f"sil-{uuid.uuid4().hex[:8]}"
    resps_sil, sum_sil = _replay_stream(np.zeros(48000 * 6, dtype=np.float32), 48000, "live", sil_sid)
    assert sum_sil["valid_speech_windows"] == 0
    assert sum_sil["verdict"] != "AI"
    assert all(r.get("state") in ("no_speech", "silence", "collecting") and r.get("speech_detected") is False for r in resps_sil)

    # Short 1.6s human speech -> must NEVER zero-pad or score
    human = _load_la_dev_sample("bonafide", min_seconds=4.0, spk_offset=0)[: int(16000 * 1.6)]
    short_sid = f"short-{uuid.uuid4().hex[:8]}"
    resps_short, sum_short = _replay_stream(_upsample(human, 48000), 48000, "live", short_sid)
    assert sum_short["valid_speech_windows"] == 0
    assert sum_short["verdict"] == "UNCERTAIN"
    assert all(r.get("state") != "scored" for r in resps_short)


def test_step2_concurrent_session_isolation_and_end_cleanup():
    human = _upsample(_load_la_dev_sample("bonafide", min_seconds=12.0, spk_offset=3), 48000)
    ai = _upsample(_load_la_dev_sample("spoof", min_seconds=12.0, spk_offset=1), 48000)
    sid_h = f"iso-h-{uuid.uuid4().hex[:8]}"
    sid_a = f"iso-a-{uuid.uuid4().hex[:8]}"
    chunk_n = 48000 * 2
    n_chunks = min(len(human), len(ai)) // chunk_n

    # Interleave human and AI chunks across two concurrent sessions
    for seq in range(n_chunks):
        rh = CLIENT.post(
            "/api/live-detect",
            files={"file": (f"h{seq}.wav", _float32_wav_bytes(human[seq * chunk_n : (seq + 1) * chunk_n], 48000), "audio/wav")},
            data={"session_id": sid_h, "source": "live", "seq": str(seq)},
        )
        ra = CLIENT.post(
            "/api/live-detect",
            files={"file": (f"a{seq}.wav", _float32_wav_bytes(ai[seq * chunk_n : (seq + 1) * chunk_n], 48000), "audio/wav")},
            data={"session_id": sid_a, "source": "live", "seq": str(seq)},
        )
        assert rh.status_code == 200 and ra.status_code == 200

    end_h = CLIENT.post(f"/api/live-detect/end?session_id={sid_h}").json()
    end_a = CLIENT.post(f"/api/live-detect/end?session_id={sid_a}").json()
    assert end_h["cleaned"] is True and end_a["cleaned"] is True
    assert end_h["session_summary"]["verdict"] == "GENUINE"
    assert end_a["session_summary"]["verdict"] == "AI"

    # Calling /end a second time must report cleaned=False (no stale session remaining)
    end_h2 = CLIENT.post(f"/api/live-detect/end?session_id={sid_h}").json()
    assert end_h2["cleaned"] is False


def test_step2_worklet_stereo_delay_continuity_and_seq_numbers():
    worklet_path = FRONTEND_DIR / "src" / "pcm-recorder-worklet.js"
    src = worklet_path.read_text(encoding="utf-8")
    assert "dot < 0" not in src, "Regression: per-block polarity sign-flip reintroduced in AudioWorklet!"
    assert "this.chunkSeq" in src and "startSample" in src

    node = shutil.which("node")
    if not node:
        pytest.skip("node not found in PATH")

    js_harness = f"""
const fs = require("fs");
global.sampleRate = 48000;
let ProcessorClass = null;
global.AudioWorkletProcessor = class {{
  constructor() {{
    this.posted = [];
    this.port = {{
      onmessage: null,
      postMessage: (msg) => this.posted.push(msg),
    }};
  }}
}};
global.registerProcessor = (name, cls) => {{ ProcessorClass = cls; }};
eval(fs.readFileSync({json.dumps(str(worklet_path))}, "utf8"));

const proc = new ProcessorClass();
const total = 48000 * 4 + 256;
const left = new Float32Array(total);
const right = new Float32Array(total);
const delay = 48; // 1 ms inter-channel mic delay
for (let i = 0; i < total; i++) {{
  left[i] = 0.25 * Math.sin(2 * Math.PI * 500 * i / 48000);
  right[i] = i >= delay ? 0.25 * Math.sin(2 * Math.PI * 500 * (i - delay) / 48000) : 0;
}}
for (let i = 0; i + 128 <= total; i += 128) {{
  proc.process([[left.subarray(i, i + 128), right.subarray(i, i + 128)]]);
}}
const audioMsgs = proc.posted.filter((m) => m.type === "audio");
// Check max sample-to-sample diff across 128-sample boundaries (pure 500Hz sine step <= 0.017)
let maxStep = 0;
for (const m of audioMsgs) {{
  const s = m.samples;
  for (let i = 1; i < s.length; i++) {{
    const d = Math.abs(s[i] - s[i - 1]);
    if (d > maxStep) maxStep = d;
  }}
}}
proc.port.onmessage({{ data: "reset" }});
const out = {{
  count: audioMsgs.length,
  seqs: audioMsgs.map((m) => m.seq),
  starts: audioMsgs.map((m) => m.startSample),
  lengths: audioMsgs.map((m) => m.samples.length),
  maxStep,
  afterResetSeq: proc.chunkSeq,
  afterResetTotal: proc.totalSamplesEmitted,
}};
console.log(JSON.stringify(out));
"""
    proc = subprocess.run([node, "-e", js_harness], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.strip())
    assert data["count"] == 4
    assert data["seqs"] == [0, 1, 2, 3]
    assert data["starts"] == [0, 48000, 96000, 144000]
    assert data["lengths"] == [48000, 48000, 48000, 48000]
    assert data["maxStep"] < 0.03, f"Step discontinuity detected at 128-sample boundary: {data['maxStep']}"
    assert data["afterResetSeq"] == 0 and data["afterResetTotal"] == 0


# =============================================================================
# STEP 3: FRONTEND AUDIO ENCODE & OPUS SDP MUNGING + END-TO-END VOIP
# =============================================================================


def test_step3_audio_encode_float32_wav_int16_le_and_opus_sdp():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not found in PATH")
    mod_url = (FRONTEND_DIR / "src" / "utils" / "audioEncode.js").as_uri()
    js_harness = f"""
import({json.dumps(mod_url)}).then(async (m) => {{
  const samples = new Float32Array([0.0, 0.25, -0.5, 0.9999, -0.9999, 1e-5, -1e-5]);
  const blob = m.float32ToFloatWavBlob(samples, 48000);
  const wavBuf = Buffer.from(await blob.arrayBuffer());
  const i16Buf = Buffer.from(m.float32ToInt16Buffer(new Float32Array([-1.0, 0.0, 0.5, 1.0])));
  const sdpWithFmtp = [
    "v=0",
    "m=audio 9 UDP/TLS/RTP/SAVPF 111 0",
    "a=rtpmap:111 opus/48000/2",
    "a=fmtp:111 minptime=10;useinbandfec=1",
    "a=rtpmap:0 PCMU/8000",
    ""
  ].join("\\r\\n");
  const sdpNoFmtp = [
    "v=0",
    "m=audio 9 UDP/TLS/RTP/SAVPF 111 0",
    "a=rtpmap:111 opus/48000/2",
    ""
  ].join("\\r\\n");
  console.log(JSON.stringify({{
    wavBase64: wavBuf.toString("base64"),
    i16Base64: i16Buf.toString("base64"),
    munged1: m.mungeOpusSdp(sdpWithFmtp),
    munged2: m.mungeOpusSdp(sdpNoFmtp),
  }}));
}});
"""
    proc = subprocess.run([node, "--input-type=module", "-e", js_harness], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())

    import base64
    wav_bytes = base64.b64decode(res["wavBase64"])
    decoded, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert sr == 48000
    expected = np.array([0.0, 0.25, -0.5, 0.9999, -0.9999, 1e-5, -1e-5], dtype=np.float32)
    assert np.array_equal(decoded, expected), f"Float32 WAV was not bit-exact: {decoded} vs {expected}"

    i16_bytes = base64.b64decode(res["i16Base64"])
    i16_arr = np.frombuffer(i16_bytes, dtype="<i2")
    assert list(i16_arr) == [-32768, 0, 16384, 32767]

    for munged in (res["munged1"], res["munged2"]):
        assert "usedtx=0" in munged
        assert "maxaveragebitrate=128000" in munged
        assert "maxplaybackrate=48000" in munged
        assert "sprop-maxcapturerate=48000" in munged
        assert "useinbandfec=1" in munged


def test_step3_voip_128k_opus_and_live_48k_robustness_on_la_dev():
    human = _load_la_dev_sample("bonafide", min_seconds=12.0, spk_offset=4)
    ai = _load_la_dev_sample("spoof", min_seconds=12.0, spk_offset=2)

    # Quiet -44 dBFS human mic (previously misclassified due to deadband level boost)
    rms = float(np.sqrt(np.mean(human * human))) + 1e-8
    quiet_human = (human * (10.0 ** (-44.0 / 20.0) / rms)).astype(np.float32)

    _, sum_live_quiet = _replay_stream(_upsample(quiet_human, 48000), 48000, "live", f"quiet-{uuid.uuid4().hex[:6]}")
    assert sum_live_quiet["valid_speech_windows"] >= 2
    assert sum_live_quiet["verdict"] == "GENUINE", f"Quiet human mic misclassified: {sum_live_quiet}"

    # High-bitrate negotiated VoIP Opus 128 kbps on human and AI
    _, sum_voip_h = _replay_stream(_opus_roundtrip_48k(human, 128000), 48000, "voip", f"v128h-{uuid.uuid4().hex[:6]}")
    _, sum_voip_a = _replay_stream(_opus_roundtrip_48k(ai, 128000), 48000, "voip", f"v128a-{uuid.uuid4().hex[:6]}")
    assert sum_voip_h["verdict"] == "GENUINE", f"VoIP 128k human misclassified: {sum_voip_h}"
    assert sum_voip_a["verdict"] == "AI", f"VoIP 128k AI missed: {sum_voip_a}"
