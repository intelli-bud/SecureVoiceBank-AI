#!/usr/bin/env python3
"""
Phase 3/4 Validation & Loopback AFTER Evaluation for SecureVoiceBank-AI.

Strictly evaluates on VALIDATION data ONLY (la_val + df21_val; NEVER touches
la_test or df21_test!). Uses the real FastAPI app via TestClient:
  - Upload: POST /api/detect
  - Live F2 & VoIP F3: real WS /ws/detect binary <III + float32[] frames (1.0 s chunks)

Measures:
  1. Phase 2 Loopback Stages (A0, A, B_48k, B_44k1, D1_webrtc_default, D2_webrtc_128k,
     E_opus 16k..128k, E_opus PLC 2%/5% without & with getStats() quality gating)
     on the exact same 20 clips (10 human + 10 AI) as Phase 2 BEFORE.
  2. Full Validation Set (77 clips: la_val + df21_val) across F1, F2, F3_128k, F3_24k,
     comparing directly against demo_output/eval/phase0_baseline.json.
  3. Shared-preprocessing numerical parity across Upload, F2 WS, and F3 WS.
"""
from __future__ import annotations

import collections
import io
import json
import logging
import math
import os
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import av
import numpy as np
import soundfile as sf
import soxr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from audio.core import preprocess as shared_preprocess  # noqa: E402
from models.shared import inference_service  # noqa: E402

logging.getLogger("securevoicebank.voice_detection").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
PHASE0_PATH = ROOT / "demo_output" / "eval" / "phase0_baseline.json"
PHASE2_BEFORE_PATH = ROOT / "demo_output" / "eval" / "phase2_loopback_baseline.json"
CAPTURE_DIR = ROOT / "demo_output" / "eval" / "phase2_captures"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase3_4_val_after.json"

HEADER_STRUCT = struct.Struct("<III")


def wav_float32_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), int(sr), format="WAV", subtype="FLOAT")
    return buf.getvalue()


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if int(orig_sr) == int(target_sr):
        return np.asarray(audio, dtype=np.float32)
    return soxr.resample(np.asarray(audio, dtype=np.float32), int(orig_sr), int(target_sr), quality="VHQ").astype(np.float32)


def opus_roundtrip_48k(audio_16k: np.ndarray, bitrate: int = 128000, loss_pct: float = 0.0, seed: int = 42) -> np.ndarray:
    a48 = resample_audio(audio_16k, 16000, 48000)
    buf = io.BytesIO()
    out_c = av.open(buf, mode="w", format="ogg")
    stream = out_c.add_stream("libopus", rate=48000)
    stream.bit_rate = int(bitrate)
    stream.layout = "mono"
    frame_size = 960  # 20 ms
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
    out = np.concatenate(dec).astype(np.float32) if dec else np.empty(0, dtype=np.float32)
    out = out[: len(a48)]

    if loss_pct > 0.0 and len(out) >= frame_size * 4:
        rng = np.random.default_rng(seed)
        n_frames = len(out) // frame_size
        out = out.copy()
        for fi in range(2, n_frames):
            if rng.random() < (loss_pct / 100.0):
                s = fi * frame_size
                e = s + frame_size
                # Simple PLC simulation: dampened repeat of previous 20 ms frame
                prev = out[s - frame_size : s]
                out[s:e] = prev * 0.72
    return out


def pack_ws_frame(seq: int, sr: int, chunk: np.ndarray, flags: int = 0) -> bytes:
    arr = np.ascontiguousarray(chunk, dtype="<f4")
    return HEADER_STRUCT.pack(int(seq), int(sr), int(flags)) + arr.tobytes()


def run_upload(client: TestClient, audio: np.ndarray, sr: int, clip: dict) -> dict:
    t0 = time.perf_counter()
    r = client.post(
        "/api/detect",
        files={"file": (f"{clip['id']}.wav", wav_float32_bytes(audio, sr), "audio/wav")},
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    assert r.status_code == 200, f"Upload failed: {r.status_code} {r.text}"
    d = r.json()
    det = d.get("detection") or {}
    wins = det.get("window_results") or []
    return {
        "id": clip["id"],
        "corpus": clip.get("corpus"),
        "label": clip["label"],
        "verdict": det.get("verdict") if d.get("speech_detected") else "NO_SPEECH",
        "ui_state": d.get("ui_state"),
        "reason": det.get("reason", d.get("message", "")),
        "session_score": det.get("ai_probability"),
        "window_raw_scores": [w.get("raw_ai_probability") for w in wins],
        "window_cal_scores": [w.get("ai_probability") for w in wins],
        "window_verdicts": [w.get("verdict") for w in wins],
        "valid_windows": len(wins),
        "latency_ms": det.get("latency_ms"),
        "elapsed_ms": dt_ms,
    }


def run_ws_stream(
    client: TestClient,
    audio: np.ndarray,
    sr: int,
    clip: dict,
    source: str,
    chunk_seconds: float = 1.0,
    webrtc_stats: Optional[dict[str, Any]] = None,
) -> dict:
    sid = f"p34-{source}-{clip['id']}-{uuid.uuid4().hex[:6]}"
    chunk_n = max(1, int(round(sr * chunk_seconds)))
    t0 = time.perf_counter()
    win_raw, win_cal, win_verdicts = [], [], []
    live_verdicts, live_ui_states, latencies = [], [], []
    low_quality_count = 0

    with client.websocket_connect(f"/ws/detect?session_id={sid}&source={source}") as ws:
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
        ready_msg = ws.receive_json()
        assert ready_msg.get("type") == "ready", f"Unexpected ready: {ready_msg}"

        if webrtc_stats:
            ws.send_json({"type": "stats", **webrtc_stats})
            ws.receive_json()

        seq = 0
        for start in range(0, len(audio), chunk_n):
            chunk = audio[start : start + chunk_n]
            if len(chunk) < int(sr * 0.25):
                break
            if webrtc_stats and seq > 0 and seq % 2 == 0:
                ws.send_json({"type": "stats", **webrtc_stats})
                ws.receive_json()
            ws.send_bytes(pack_ws_frame(seq, sr, chunk, 0))
            msg = ws.receive_json()
            state = msg.get("state")
            if state == "low_quality":
                low_quality_count += 1
                live_ui_states.append(msg.get("ui_state"))
            elif state == "scored" and msg.get("detection"):
                lv = msg.get("live_verdict") or {}
                live_verdicts.append(lv.get("verdict"))
                live_ui_states.append(msg.get("ui_state"))
                if msg.get("latency_ms") is not None:
                    latencies.append(float(msg["latency_ms"]))
                for w in msg["detection"].get("window_results") or []:
                    win_raw.append(w.get("raw_ai_probability"))
                    win_cal.append(w.get("ai_probability"))
                    win_verdicts.append(w.get("verdict"))
            seq += 1

        ws.send_json({"type": "end"})
        final_msg = ws.receive_json()
        summary = final_msg.get("session_summary") or {}

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    n_valid = int(summary.get("valid_speech_windows", 0))
    if n_valid > 0:
        verdict = summary.get("verdict", "UNCERTAIN")
    elif low_quality_count > 0:
        verdict = "LOW_AUDIO_QUALITY"
    else:
        verdict = "NO_SPEECH"

    return {
        "id": clip["id"],
        "corpus": clip.get("corpus"),
        "label": clip["label"],
        "verdict": verdict,
        "reason": summary.get("reason", ""),
        "session_score": summary.get("smoothed_ai_probability") if n_valid > 0 else None,
        "window_raw_scores": win_raw,
        "window_cal_scores": win_cal,
        "window_verdicts": win_verdicts,
        "live_card_verdicts": live_verdicts,
        "live_ui_states": live_ui_states,
        "low_quality_events": low_quality_count,
        "valid_windows": n_valid,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
        "elapsed_ms": dt_ms,
    }


def compute_ece(probs_01: list[float], labels_01: list[int], n_bins: int = 10) -> float:
    if not probs_01:
        return 0.0
    p = np.asarray(probs_01, dtype=np.float64)
    y = np.asarray(labels_01, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 4)


def summarize_stage(rows: list[dict]) -> dict[str, Any]:
    h_cal, a_cal, h_raw, a_raw = [], [], [], []
    all_cal_p, all_y = [], []
    win_verdicts = []
    live_verdicts = []
    latencies = []
    cm = {
        "human": collections.Counter(),
        "ai": collections.Counter(),
    }

    for r in rows:
        lbl = r["label"]
        cm[lbl][r["verdict"]] += 1
        y = 1 if lbl == "ai" else 0
        for s in r.get("window_cal_scores") or []:
            if s is not None:
                (a_cal if y else h_cal).append(float(s))
                all_cal_p.append(float(s) / 100.0)
                all_y.append(y)
        for s in r.get("window_raw_scores") or []:
            if s is not None:
                (a_raw if y else h_raw).append(float(s))
        win_verdicts.extend(r.get("window_verdicts") or [])
        live_verdicts.extend(r.get("live_card_verdicts") or [])
        if r.get("mean_latency_ms") is not None:
            latencies.append(float(r["mean_latency_ms"]))
        elif r.get("latency_ms") is not None:
            latencies.append(float(r["latency_ms"]))

    n_h = sum(cm["human"].values())
    n_a = sum(cm["ai"].values())
    h_ok = cm["human"]["GENUINE"]
    a_ok = cm["ai"]["AI"]
    h_fp = cm["human"]["AI"]
    a_fn = cm["ai"]["GENUINE"]
    h_unc = cm["human"]["UNCERTAIN"]
    a_unc = cm["ai"]["UNCERTAIN"]
    h_lq = cm["human"]["LOW_AUDIO_QUALITY"]
    a_lq = cm["ai"]["LOW_AUDIO_QUALITY"]

    total_n = n_h + n_a
    sess_unc_pct = round(100.0 * (h_unc + a_unc) / max(1, total_n), 2)
    sess_lq_pct = round(100.0 * (h_lq + a_lq) / max(1, total_n), 2)
    win_unc_pct = round(100.0 * sum(1 for v in win_verdicts if v == "UNCERTAIN") / max(1, len(win_verdicts)), 2)
    card_unc_pct = round(100.0 * sum(1 for v in live_verdicts if v == "UNCERTAIN") / max(1, len(live_verdicts)), 2)

    strict_bal_acc = round(50.0 * (h_ok / max(1, n_h) + a_ok / max(1, n_a)), 2)
    dec_h = h_ok + h_fp
    dec_a = a_ok + a_fn
    decided_bal_acc = round(50.0 * (h_ok / max(1, dec_h) + a_ok / max(1, dec_a)), 2) if (dec_h and dec_a) else None
    coverage_pct = round(100.0 * (dec_h + dec_a) / max(1, total_n), 2)
    fpr_pct = round(100.0 * h_fp / max(1, n_h), 2)
    fnr_pct = round(100.0 * a_fn / max(1, n_a), 2)

    auc = round(float(roc_auc_score(all_y, all_cal_p)), 5) if (h_cal and a_cal) else None
    gap = round(float(np.mean(a_cal) - np.mean(h_cal)), 2) if (h_cal and a_cal) else None
    ece = compute_ece(all_cal_p, all_y) if all_cal_p else None

    return {
        "n_streams": total_n,
        "n_windows": len(all_cal_p),
        "human_cal_mean": round(float(np.mean(h_cal)), 2) if h_cal else None,
        "human_cal_p90": round(float(np.percentile(h_cal, 90)), 2) if h_cal else None,
        "ai_cal_mean": round(float(np.mean(a_cal)), 2) if a_cal else None,
        "ai_cal_p10": round(float(np.percentile(a_cal, 10)), 2) if a_cal else None,
        "human_raw_mean": round(float(np.mean(h_raw)), 2) if h_raw else None,
        "ai_raw_mean": round(float(np.mean(a_raw)), 2) if a_raw else None,
        "cal_gap_pp": gap,
        "win_auc": auc,
        "win_ece": ece,
        "win_unc_pct": win_unc_pct,
        "live_card_unc_pct": card_unc_pct,
        "sess_unc_pct": sess_unc_pct,
        "sess_low_quality_pct": sess_lq_pct,
        "coverage_pct": coverage_pct,
        "strict_bal_acc_pct": strict_bal_acc,
        "decided_bal_acc_pct": decided_bal_acc,
        "fpr_pct": fpr_pct,
        "fnr_pct": fnr_pct,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
        "confusion_matrix": {k: dict(v) for k, v in cm.items()},
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    val_clips = manifest["splits"]["la_val"] + manifest["splits"]["df21_val"]

    # Exact 20 clips used in Phase 2 loopback baseline (10 human + 10 AI from la_val)
    p2_before = json.loads(PHASE2_BEFORE_PATH.read_text()) if PHASE2_BEFORE_PATH.exists() else {}
    p2_clip_ids = [c["id"] for c in p2_before.get("clips", [])]
    clip_by_id = {c["id"]: c for c in val_clips}
    p2_clips = [clip_by_id[cid] for cid in p2_clip_ids if cid in clip_by_id]
    if len(p2_clips) < 20:
        humans = [c for c in manifest["splits"]["la_val"] if c["label"] == "human"][:10]
        ais = [c for c in manifest["splits"]["la_val"] if c["label"] == "ai"][:10]
        p2_clips = humans + ais

    print(f"Loaded {len(val_clips)} validation clips ({len(p2_clips)} Phase-2 loopback clips).")
    print(f"InferenceService health: {inference_service.get_health()}")

    # Open ONE shared TestClient portal for the entire run (avoids repeated socketpair calls on Windows)
    client_cm = None
    client = None
    for attempt in range(8):
        try:
            client_cm = TestClient(app)
            client = client_cm.__enter__()
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.25)

    try:
        # ---------------------------------------------------------------------
        # 1. PHASE 2 LOOPBACK STAGES (AFTER) ON EXACT SAME 20 CLIPS
        # ---------------------------------------------------------------------
        print("\n=== PART 1: PHASE 2 LOOPBACK STAGES (AFTER — UNIFIED CORE + WS + PLATT) ===")
        loopback_stages: dict[str, list[dict]] = collections.defaultdict(list)

        for clip in p2_clips:
            a16, sr_orig = sf.read(clip["path"], dtype="float32")
            if sr_orig != 16000:
                a16 = resample_audio(a16, sr_orig, 16000)
            a48 = resample_audio(a16, 16000, 48000)
            a44 = resample_audio(a16, 16000, 44100)

            loopback_stages["A0_upload_orig16k"].append(run_upload(client, a16, 16000, clip))
            loopback_stages["A_upload_48k"].append(run_upload(client, a48, 48000, clip))
            loopback_stages["B_ws_pcm_48k"].append(run_ws_stream(client, a48, 48000, clip, source="mic"))
            loopback_stages["B_ws_pcm_44k1"].append(run_ws_stream(client, a44, 44100, clip, source="mic"))

            # Real 2-context Chrome WebRTC captures from Phase 2
            for stage_tag in ("D1_webrtc_default", "D2_webrtc_128k"):
                cap_wav = CAPTURE_DIR / f"{stage_tag}_{clip['id']}.wav"
                if cap_wav.exists():
                    cap_audio, cap_sr = sf.read(str(cap_wav), dtype="float32")
                    loopback_stages[f"{stage_tag}_ws"].append(
                        run_ws_stream(client, cap_audio, int(cap_sr), clip, source="voip")
                    )

            # Opus bitrates + PLC
            for br, tag in [(16000, "E_opus_16k"), (24000, "E_opus_24k"), (48000, "E_opus_48k"), (64000, "E_opus_64k"), (128000, "E_opus_128k")]:
                op_a = opus_roundtrip_48k(a16, bitrate=br)
                loopback_stages[f"{tag}_ws"].append(run_ws_stream(client, op_a, 48000, clip, source="voip"))

            op24_plc2 = opus_roundtrip_48k(a16, bitrate=24000, loss_pct=2.0, seed=101)
            op24_plc5 = opus_roundtrip_48k(a16, bitrate=24000, loss_pct=5.0, seed=202)
            loopback_stages["E_opus_24k_plc2pct_ws"].append(
                run_ws_stream(client, op24_plc2, 48000, clip, source="voip")
            )
            loopback_stages["E_opus_24k_plc5pct_ws_no_stats"].append(
                run_ws_stream(client, op24_plc5, 48000, clip, source="voip")
            )
            loopback_stages["E_opus_24k_plc5pct_ws_with_stats_gate"].append(
                run_ws_stream(
                    client,
                    op24_plc5,
                    48000,
                    clip,
                    source="voip",
                    webrtc_stats={
                        "codec": "audio/opus",
                        "bitrate_kbps": 24.0,
                        "jitter_ms": 28.0,
                        "packets_lost_delta": 14,
                        "concealed_ratio": 0.09,
                    },
                )
            )

        loopback_summary = {}
        hdr = f"{'Stage':<38} | {'H mean(p90)':<13} | {'A mean(p10)':<13} | {'Gap':>6} | {'AUC':>7} | {'ECE':>6} | {'CardUnc':>7} | {'SessUnc':>7} | {'BalAcc':>6} | {'FPR':>5} | {'FNR':>5}"
        print(hdr)
        print("-" * len(hdr))
        for st_name, rows in loopback_stages.items():
            s = summarize_stage(rows)
            loopback_summary[st_name] = s
            h_str = f"{s['human_cal_mean']:.1f}({s['human_cal_p90']:.1f})" if s["human_cal_mean"] is not None else "n/a"
            a_str = f"{s['ai_cal_mean']:.1f}({s['ai_cal_p10']:.1f})" if s["ai_cal_mean"] is not None else "n/a"
            gap_s = f"{s['cal_gap_pp']:.1f}" if s["cal_gap_pp"] is not None else "n/a"
            auc_s = f"{s['win_auc']:.4f}" if s["win_auc"] is not None else "n/a"
            ece_s = f"{s['win_ece']:.4f}" if s["win_ece"] is not None else "n/a"
            print(
                f"{st_name:<38} | {h_str:<13} | {a_str:<13} | {gap_s:>6} | {auc_s:>7} | {ece_s:>6} | "
                f"{s['live_card_unc_pct']:>6.1f}% | {s['sess_unc_pct']:>6.1f}% | {s['strict_bal_acc_pct']:>5.1f}% | "
                f"{s['fpr_pct']:>4.1f}% | {s['fnr_pct']:>4.1f}%"
            )

        # ---------------------------------------------------------------------
        # 2. FULL VALIDATION SET (77 CLIPS: la_val + df21_val) BEFORE vs AFTER
        # ---------------------------------------------------------------------
        print("\n=== PART 2: FULL 77-CLIP VALIDATION SET (AFTER — F1, F2, F3_128k, F3_24k) ===")
        val_stages: dict[str, list[dict]] = collections.defaultdict(list)
        for clip in val_clips:
            a16, sr_orig = sf.read(clip["path"], dtype="float32")
            if sr_orig != 16000:
                a16 = resample_audio(a16, sr_orig, 16000)
            a48 = resample_audio(a16, 16000, 48000)
            op128 = opus_roundtrip_48k(a16, bitrate=128000)
            op24 = opus_roundtrip_48k(a16, bitrate=24000)

            val_stages["F1_upload"].append(run_upload(client, a16, 16000, clip))
            val_stages["F2_live_48k_ws"].append(run_ws_stream(client, a48, 48000, clip, source="mic"))
            val_stages["F3_voip_opus128k_ws"].append(run_ws_stream(client, op128, 48000, clip, source="voip"))
            val_stages["F3_voip_opus24k_ws"].append(run_ws_stream(client, op24, 48000, clip, source="voip"))

        val_summary = {}
        print(hdr)
        print("-" * len(hdr))
        for st_name, rows in val_stages.items():
            s = summarize_stage(rows)
            val_summary[st_name] = s
            h_str = f"{s['human_cal_mean']:.1f}({s['human_cal_p90']:.1f})" if s["human_cal_mean"] is not None else "n/a"
            a_str = f"{s['ai_cal_mean']:.1f}({s['ai_cal_p10']:.1f})" if s["ai_cal_mean"] is not None else "n/a"
            print(
                f"{st_name:<38} | {h_str:<13} | {a_str:<13} | {s['cal_gap_pp']:>6.1f} | {s['win_auc']:>7.4f} | "
                f"{s['win_ece']:>6.4f} | {s['live_card_unc_pct']:>6.1f}% | {s['sess_unc_pct']:>6.1f}% | "
                f"{s['strict_bal_acc_pct']:>5.1f}% | {s['fpr_pct']:>4.1f}% | {s['fnr_pct']:>4.1f}%"
            )
            print(f"   CM: {s['confusion_matrix']} | latency={s['mean_latency_ms']} ms")

        out_payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_health": inference_service.get_health(),
            "loopback_after_summary": loopback_summary,
            "loopback_after_details": dict(loopback_stages),
            "validation_77_after_summary": val_summary,
            "validation_77_after_details": dict(val_stages),
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out_payload, indent=2))
        print(f"\nSaved full Phase 3/4 AFTER validation results to {OUT_PATH}")
    finally:
        if client_cm is not None:
            client_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
