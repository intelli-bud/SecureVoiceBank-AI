#!/usr/bin/env python3
"""
Phase 5 15-Minute (900-second) Continuous Real-Time Stability Soak Test.

Streams continuous 48 kHz Float32 PCM in 1.0 s chunks over real WS /ws/detect
for 900 seconds across concurrent Live Mic (human) + VoIP Opus 128k (AI) sessions,
rotating/reconnecting sessions every 180 s to test long-running memory, VRAM,
latency drift, queue depth, skipped/busy chunks, and verdict stability.

Writes minute-by-minute telemetry and pass/fail summary to:
  demo_output/eval/phase5_soak_15min.json
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import struct
import sys
import time
import uuid
from pathlib import Path

import av
import numpy as np
import psutil
import soundfile as sf
import soxr
import torch

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from api.live_detection import get_active_live_session_count  # noqa: E402
from models.shared import inference_service  # noqa: E402

logging.getLogger("securevoicebank.voice_detection").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase5_soak_15min.json"
HEADER_STRUCT = struct.Struct("<III")


def _pack(seq: int, sr: int, chunk: np.ndarray) -> bytes:
    return HEADER_STRUCT.pack(seq, sr, 0) + np.ascontiguousarray(chunk, dtype="<f4").tobytes()


def _opus_48k(a16: np.ndarray, br: int = 128000) -> np.ndarray:
    import io

    a48 = soxr.resample(a16, 16000, 48000, quality="VHQ").astype(np.float32)
    buf = io.BytesIO()
    oc = av.open(buf, mode="w", format="ogg")
    st = oc.add_stream("libopus", rate=48000)
    st.bit_rate = br
    st.layout = "mono"
    fs = 960
    pad = (-len(a48)) % fs
    if pad:
        a48 = np.concatenate([a48, np.zeros(pad, dtype=np.float32)])
    pts = 0
    for i in range(0, len(a48), fs):
        fr = av.AudioFrame.from_ndarray(a48[i : i + fs].reshape(1, -1), format="flt", layout="mono")
        fr.sample_rate = 48000
        fr.pts = pts
        pts += fs
        for pkt in st.encode(fr):
            oc.mux(pkt)
    for pkt in st.encode(None):
        oc.mux(pkt)
    oc.close()
    buf.seek(0)
    ic = av.open(buf, mode="r")
    rs = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=48000)
    dec = []
    for fr in ic.decode(audio=0):
        for r in rs.resample(fr):
            dec.append(r.to_ndarray().reshape(-1))
    for r in rs.resample(None):
        dec.append(r.to_ndarray().reshape(-1))
    ic.close()
    return (np.concatenate(dec).astype(np.float32) if dec else np.empty(0, dtype=np.float32))[: len(a48)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=int, default=900, help="Soak duration in seconds (default 900 = 15 min)")
    ap.add_argument("--rotate-s", type=int, default=180, help="Rotate/reconnect WS sessions every N seconds")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text())
    la_val = manifest["splits"]["la_val"]
    humans = [c for c in la_val if c["label"] == "human"][:4]
    ais = [c for c in la_val if c["label"] == "ai"][:4]

    h_loop = np.concatenate([soxr.resample(sf.read(c["path"], dtype="float32")[0], 16000, 48000, quality="VHQ") for c in humans]).astype(np.float32)
    a_loop = np.concatenate([_opus_48k(sf.read(c["path"], dtype="float32")[0], 128000) for c in ais]).astype(np.float32)

    proc = psutil.Process(os.getpid())
    client_cm = None
    client = None
    for attempt in range(10):
        try:
            client_cm = TestClient(app)
            client = client_cm.__enter__()
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.25)

    start_mono = time.monotonic()
    target_end = start_mono + args.duration_s
    minute_snapshots = []
    latencies_all = []
    h_verdicts, a_verdicts = [], []
    errors = []
    total_chunks = 0
    total_rotations = 0
    h_off = 0
    a_off = 0
    sr = 48000

    print(f"Starting {args.duration_s}s ({args.duration_s/60:.1f} min) stability soak test (2 concurrent WS streams @ 1.0 s cadence)...")

    try:
        while time.monotonic() < target_end:
            rot_start = time.monotonic()
            rot_end = min(target_end, rot_start + args.rotate_s)
            sid_h = f"soak-mic-{total_rotations}-{uuid.uuid4().hex[:6]}"
            sid_a = f"soak-voip-{total_rotations}-{uuid.uuid4().hex[:6]}"
            total_rotations += 1

            with (
                client.websocket_connect(f"/ws/detect?session_id={sid_h}&source=mic") as ws_h,
                client.websocket_connect(f"/ws/detect?session_id={sid_a}&source=voip") as ws_a,
            ):
                ws_h.send_json({"type": "config", "session_id": sid_h, "source": "mic", "sample_rate": sr, "browser_processing": False})
                ws_a.send_json({"type": "config", "session_id": sid_a, "source": "voip", "sample_rate": sr, "browser_processing": False})
                ws_h.receive_json()
                ws_a.receive_json()

                seq = 0
                while time.monotonic() < rot_end:
                    tick_t0 = time.monotonic()
                    if h_off + sr > len(h_loop):
                        h_off = 0
                    if a_off + sr > len(a_loop):
                        a_off = 0
                    hc = h_loop[h_off : h_off + sr]
                    ac = a_loop[a_off : a_off + sr]
                    h_off += sr
                    a_off += sr

                    ws_h.send_bytes(_pack(seq, sr, hc))
                    ws_a.send_bytes(_pack(seq, sr, ac))
                    mh = ws_h.receive_json()
                    ma = ws_a.receive_json()
                    seq += 1
                    total_chunks += 2

                    for tag, m, bucket in [("mic_human", mh, h_verdicts), ("voip_ai", ma, a_verdicts)]:
                        if m.get("state") == "model_unavailable" or not m.get("success", True):
                            errors.append({"t": round(time.monotonic() - start_mono, 1), "tag": tag, "msg": m.get("error") or m.get("message")})
                        if m.get("state") == "scored":
                            bucket.append(m.get("session_verdict"))
                            if m.get("latency_ms") is not None:
                                latencies_all.append(float(m["latency_ms"]))

                    elapsed = time.monotonic() - start_mono
                    if len(minute_snapshots) == 0 or (elapsed - minute_snapshots[-1]["elapsed_s"]) >= 60.0:
                        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
                        vram_alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
                        vram_res_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
                        recent_lat = latencies_all[-120:] if latencies_all else [0.0]
                        snap = {
                            "elapsed_s": round(elapsed, 1),
                            "total_chunks": total_chunks,
                            "total_windows_scored": len(latencies_all),
                            "active_sessions": get_active_live_session_count(),
                            "rss_mb": rss_mb,
                            "vram_alloc_mb": vram_alloc_mb,
                            "vram_reserved_mb": vram_res_mb,
                            "recent_mean_lat_ms": round(float(np.mean(recent_lat)), 2),
                            "recent_p95_lat_ms": round(float(np.percentile(recent_lat, 95)), 2),
                            "queue_depth": inference_service.get_health()["queue_depth"],
                            "errors_so_far": len(errors),
                        }
                        minute_snapshots.append(snap)
                        print(
                            f"  [t={snap['elapsed_s']:6.1f}s] wins={snap['total_windows_scored']:4d} "
                            f"rss={snap['rss_mb']:6.1f}MB vram={snap['vram_alloc_mb']:6.1f}MB "
                            f"lat_mean={snap['recent_mean_lat_ms']:5.1f}ms p95={snap['recent_p95_lat_ms']:5.1f}ms "
                            f"active_sess={snap['active_sessions']} err={snap['errors_so_far']}"
                        )

                    # Pace at real-time 1.0 s chunk interval
                    sleep_s = 1.0 - (time.monotonic() - tick_t0)
                    if sleep_s > 0.01:
                        time.sleep(sleep_s)

                ws_h.send_json({"type": "end"})
                ws_a.send_json({"type": "end"})
                ws_h.receive_json()
                ws_a.receive_json()
            gc.collect()

        total_elapsed = round(time.monotonic() - start_mono, 2)
        h_gen_rate = round(100.0 * sum(1 for v in h_verdicts if v == "GENUINE") / max(1, len(h_verdicts)), 2)
        h_fp_rate = round(100.0 * sum(1 for v in h_verdicts if v == "AI") / max(1, len(h_verdicts)), 2)
        a_ai_rate = round(100.0 * sum(1 for v in a_verdicts if v == "AI") / max(1, len(a_verdicts)), 2)
        a_fn_rate = round(100.0 * sum(1 for v in a_verdicts if v == "GENUINE") / max(1, len(a_verdicts)), 2)

        rss_start = minute_snapshots[0]["rss_mb"] if minute_snapshots else 0.0
        rss_end = minute_snapshots[-1]["rss_mb"] if minute_snapshots else 0.0
        vram_start = minute_snapshots[0]["vram_alloc_mb"] if minute_snapshots else 0.0
        vram_end = minute_snapshots[-1]["vram_alloc_mb"] if minute_snapshots else 0.0
        lat_arr = np.asarray(latencies_all, dtype=np.float64) if latencies_all else np.array([0.0])

        summary = {
            "duration_s": total_elapsed,
            "rotations": total_rotations,
            "total_chunks_sent": total_chunks,
            "total_windows_scored": len(latencies_all),
            "active_sessions_after_cleanup": get_active_live_session_count(),
            "errors_count": len(errors),
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
            "rss_drift_mb": round(rss_end - rss_start, 2),
            "vram_start_mb": vram_start,
            "vram_end_mb": vram_end,
            "vram_drift_mb": round(vram_end - vram_start, 2),
            "latency_mean_ms": round(float(np.mean(lat_arr)), 2),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "human_stream_scored": len(h_verdicts),
            "human_genuine_pct": h_gen_rate,
            "human_false_ai_pct": h_fp_rate,
            "ai_stream_scored": len(a_verdicts),
            "ai_detected_pct": a_ai_rate,
            "ai_false_genuine_pct": a_fn_rate,
            "snapshots": minute_snapshots,
            "errors": errors[:20],
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(summary, indent=2))
        print(f"\n15-MIN SOAK SUMMARY: {json.dumps({k: v for k, v in summary.items() if k not in ('snapshots', 'errors')}, indent=2)}")
        assert len(errors) == 0, f"Soak errors encountered: {errors[:5]}"
        assert get_active_live_session_count() == 0, "Leaked active sessions after cleanup!"
        assert h_fp_rate == 0.0, f"False AI during human soak: {h_fp_rate}%"
        assert a_fn_rate == 0.0, f"False GENUINE during AI soak: {a_fn_rate}%"
        print("15-MINUTE STABILITY SOAK TEST PASSED!")
    finally:
        if client_cm is not None:
            client_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
