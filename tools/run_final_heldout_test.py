#!/usr/bin/env python3
"""
FINAL HELD-OUT TEST SET EVALUATION (RUN ONCE AFTER FREEZING ALL PARAMETERS).

Evaluates the frozen SecureVoiceBank-AI unified pipeline on the completely
untouched held-out test splits:
  - la_test  : 60 clips (30 unseen human speakers + 30 unseen attacks A07-A19)
  - df21_test: 36 clips (16 speaker-disjoint human + 20 speaker-disjoint AI, real lossy codecs)
  - Combined : 96 streams across F1 Upload, F2 Live 48k WS, F2 Live 44.1k WS,
               F3 VoIP 128k Opus WS, and F3 VoIP 24k Opus WS.

Also measures:
  - 95% Wilson confidence intervals for Strict Balanced Accuracy, Decided Accuracy,
    FPR, FNR, and % UNCERTAIN.
  - Per-window GPU latency distribution (mean, p50, p95, p99).
  - Time-to-first-verdict (seconds of streamed audio).
  - Human -> AI and AI -> Human transition detection delay (seconds after splice).
"""
from __future__ import annotations

import collections
import json
import logging
import math
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "SecureVoiceBank-Backend"))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from models.shared import inference_service  # noqa: E402
from run_phase3_4_eval import (  # noqa: E402
    compute_ece,
    opus_roundtrip_48k,
    pack_ws_frame,
    resample_audio,
    run_upload,
    run_ws_stream,
)

logging.getLogger("securevoicebank.voice_detection").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
OUT_PATH = ROOT / "demo_output" / "eval" / "final_heldout_test_results.json"


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (point_pct, low_pct, high_pct) using exact Wilson score 95% CI."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (
        round(p * 100.0, 2),
        round(max(0.0, center - half) * 100.0, 2),
        round(min(1.0, center + half) * 100.0, 2),
    )


def summarize_with_ci(rows: list[dict]) -> dict[str, Any]:
    h_cal, a_cal, h_raw, a_raw = [], [], [], []
    all_cal_p, all_y = [], []
    win_verdicts, live_verdicts = [], []
    win_latencies = []
    cm = {"human": collections.Counter(), "ai": collections.Counter()}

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
        if r.get("window_latencies_ms"):
            win_latencies.extend([float(x) for x in r["window_latencies_ms"]])
        elif r.get("mean_latency_ms") is not None:
            win_latencies.append(float(r["mean_latency_ms"]))
        elif r.get("latency_ms") is not None:
            win_latencies.append(float(r["latency_ms"]))

    n_h = sum(cm["human"].values())
    n_a = sum(cm["ai"].values())
    n_tot = n_h + n_a

    h_ok = cm["human"]["GENUINE"]
    a_ok = cm["ai"]["AI"]
    h_fp = cm["human"]["AI"]
    a_fn = cm["ai"]["GENUINE"]
    h_unc = cm["human"]["UNCERTAIN"]
    a_unc = cm["ai"]["UNCERTAIN"]

    total_ok = h_ok + a_ok
    dec_h = h_ok + h_fp
    dec_a = a_ok + a_fn
    dec_tot = dec_h + dec_a

    strict_bal_acc = round(50.0 * (h_ok / max(1, n_h) + a_ok / max(1, n_a)), 2)
    decided_bal_acc = round(50.0 * (h_ok / max(1, dec_h) + a_ok / max(1, dec_a)), 2) if (dec_h and dec_a) else None

    overall_acc_pt, overall_acc_lo, overall_acc_hi = wilson_ci_pct(total_ok, n_tot)
    dec_acc_pt, dec_acc_lo, dec_acc_hi = wilson_ci_pct(total_ok, dec_tot)
    fpr_pt, fpr_lo, fpr_hi = wilson_ci_pct(h_fp, n_h)
    fnr_pt, fnr_lo, fnr_hi = wilson_ci_pct(a_fn, n_a)
    unc_pt, unc_lo, unc_hi = wilson_ci_pct(h_unc + a_unc, n_tot)
    cov_pt, cov_lo, cov_hi = wilson_ci_pct(dec_tot, n_tot)

    card_unc_pct = round(100.0 * sum(1 for v in live_verdicts if v == "UNCERTAIN") / max(1, len(live_verdicts)), 2)
    win_unc_pct = round(100.0 * sum(1 for v in win_verdicts if v == "UNCERTAIN") / max(1, len(win_verdicts)), 2)

    auc = round(float(roc_auc_score(all_y, all_cal_p)), 5) if (h_cal and a_cal) else None
    gap = round(float(np.mean(a_cal) - np.mean(h_cal)), 2) if (h_cal and a_cal) else None
    ece = compute_ece(all_cal_p, all_y) if all_cal_p else None

    lat_stats = {}
    if win_latencies:
        arr = np.asarray(win_latencies, dtype=np.float64)
        lat_stats = {
            "mean_ms": round(float(np.mean(arr)), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "max_ms": round(float(np.max(arr)), 2),
        }

    return {
        "n_streams": n_tot,
        "n_human": n_h,
        "n_ai": n_a,
        "n_windows": len(all_cal_p),
        "human_cal_mean": round(float(np.mean(h_cal)), 2) if h_cal else None,
        "human_cal_med": round(float(np.median(h_cal)), 2) if h_cal else None,
        "human_cal_p90": round(float(np.percentile(h_cal, 90)), 2) if h_cal else None,
        "ai_cal_mean": round(float(np.mean(a_cal)), 2) if a_cal else None,
        "ai_cal_med": round(float(np.median(a_cal)), 2) if a_cal else None,
        "ai_cal_p10": round(float(np.percentile(a_cal, 10)), 2) if a_cal else None,
        "cal_gap_pp": gap,
        "win_auc": auc,
        "win_ece": ece,
        "strict_bal_acc_pct": strict_bal_acc,
        "overall_strict_acc_ci95": [overall_acc_pt, overall_acc_lo, overall_acc_hi],
        "decided_bal_acc_pct": decided_bal_acc,
        "decided_acc_ci95": [dec_acc_pt, dec_acc_lo, dec_acc_hi],
        "coverage_ci95": [cov_pt, cov_lo, cov_hi],
        "fpr_ci95": [fpr_pt, fpr_lo, fpr_hi],
        "fnr_ci95": [fnr_pt, fnr_lo, fnr_hi],
        "sess_unc_ci95": [unc_pt, unc_lo, unc_hi],
        "win_unc_pct": win_unc_pct,
        "live_card_unc_pct": card_unc_pct,
        "latency": lat_stats,
        "confusion_matrix": {k: dict(v) for k, v in cm.items()},
    }


def run_ws_stream_with_ttv(
    client: TestClient,
    audio: np.ndarray,
    sr: int,
    clip: dict,
    source: str,
) -> dict:
    """Stream 1.0 s Float32 PCM over WS /ws/detect and also record time-to-first-verdict & per-window latencies."""
    sid = f"test-{source}-{clip['id']}-{uuid.uuid4().hex[:6]}"
    chunk_n = int(round(sr * 1.0))
    win_raw, win_cal, win_verdicts = [], [], []
    live_verdicts, win_latencies = [], []
    first_verdict_s = None
    first_decided_s = None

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
        ws.receive_json()

        seq = 0
        for start in range(0, len(audio), chunk_n):
            chunk = audio[start : start + chunk_n]
            if len(chunk) < int(sr * 0.25):
                break
            stream_t_s = (start + len(chunk)) / float(sr)
            ws.send_bytes(pack_ws_frame(seq, sr, chunk, 0))
            msg = ws.receive_json()
            if msg.get("state") == "scored" and msg.get("detection"):
                lv = msg.get("live_verdict") or {}
                v = lv.get("verdict")
                live_verdicts.append(v)
                if first_verdict_s is None:
                    first_verdict_s = round(stream_t_s, 2)
                if first_decided_s is None and v in ("AI", "GENUINE"):
                    first_decided_s = round(stream_t_s, 2)
                for w in msg["detection"].get("window_results") or []:
                    win_raw.append(w.get("raw_ai_probability"))
                    win_cal.append(w.get("ai_probability"))
                    win_verdicts.append(w.get("verdict"))
                    if w.get("latency_ms") is not None:
                        win_latencies.append(float(w["latency_ms"]))
            seq += 1

        ws.send_json({"type": "end"})
        final_msg = ws.receive_json()
        summary = final_msg.get("session_summary") or {}

    n_valid = int(summary.get("valid_speech_windows", 0))
    return {
        "id": clip["id"],
        "corpus": clip.get("corpus"),
        "label": clip["label"],
        "verdict": summary.get("verdict", "NO_SPEECH") if n_valid > 0 else "NO_SPEECH",
        "reason": summary.get("reason", ""),
        "session_score": summary.get("smoothed_ai_probability") if n_valid > 0 else None,
        "window_raw_scores": win_raw,
        "window_cal_scores": win_cal,
        "window_verdicts": win_verdicts,
        "live_card_verdicts": live_verdicts,
        "window_latencies_ms": win_latencies,
        "first_verdict_s": first_verdict_s,
        "first_decided_s": first_decided_s,
        "valid_windows": n_valid,
    }


def measure_transition(
    client: TestClient,
    first_16k: np.ndarray,
    second_16k: np.ndarray,
    direction: str,
    source: str,
    use_opus: bool = False,
) -> dict[str, Any]:
    """Concatenate 10s of class A + 10s of class B, stream over WS, measure transition delay."""
    seg_n = 16000 * 10
    p1 = np.tile(first_16k, (seg_n // max(1, len(first_16k))) + 1)[:seg_n]
    p2 = np.tile(second_16k, (seg_n // max(1, len(second_16k))) + 1)[:seg_n]
    combined_16k = np.concatenate([p1, p2]).astype(np.float32)

    if use_opus:
        stream_48k = opus_roundtrip_48k(combined_16k, bitrate=128000)
    else:
        stream_48k = resample_audio(combined_16k, 16000, 48000)

    target_after = "AI" if direction == "human_to_ai" else "GENUINE"
    expected_before = "GENUINE" if direction == "human_to_ai" else "AI"

    sid = f"trans-{source}-{direction}-{uuid.uuid4().hex[:6]}"
    chunk_n = 48000
    saw_before = False
    flip_delay_s = None
    timeline = []

    with client.websocket_connect(f"/ws/detect?session_id={sid}&source={source}") as ws:
        ws.send_json({
            "type": "config",
            "session_id": sid,
            "source": source,
            "sample_rate": 48000,
            "browser_processing": False,
        })
        ws.receive_json()

        for seq, start in enumerate(range(0, len(stream_48k), chunk_n)):
            chunk = stream_48k[start : start + chunk_n]
            if len(chunk) < 12000:
                break
            t_s = round((start + len(chunk)) / 48000.0, 2)
            ws.send_bytes(pack_ws_frame(seq, 48000, chunk, 0))
            msg = ws.receive_json()
            if msg.get("state") == "scored":
                v = msg.get("session_verdict")
                timeline.append({"t_s": t_s, "verdict": v, "win": msg.get("window_score"), "smooth": msg.get("smoothed_score")})
                if t_s <= 10.5 and v == expected_before:
                    saw_before = True
                if t_s > 10.0 and flip_delay_s is None and v == target_after:
                    flip_delay_s = round(t_s - 10.0, 2)

        ws.send_json({"type": "end"})
        final_msg = ws.receive_json()

    return {
        "direction": direction,
        "source": source,
        "use_opus": use_opus,
        "saw_initial_class": saw_before,
        "flip_delay_s": flip_delay_s,
        "final_verdict": (final_msg.get("session_summary") or {}).get("verdict"),
        "mixed_speech_detected": (final_msg.get("session_summary") or {}).get("mixed_speech_detected"),
        "timeline": timeline,
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    la_test = manifest["splits"]["la_test"]
    df21_test = manifest["splits"]["df21_test"]
    all_test = la_test + df21_test
    print(f"FINAL HELD-OUT TEST SET: la_test={len(la_test)} + df21_test={len(df21_test)} = {len(all_test)} streams")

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
        stages: dict[str, list[dict]] = collections.defaultdict(list)
        for idx, clip in enumerate(all_test):
            a16, sr_orig = sf.read(clip["path"], dtype="float32")
            if sr_orig != 16000:
                a16 = resample_audio(a16, sr_orig, 16000)
            a48 = resample_audio(a16, 16000, 48000)
            a44 = resample_audio(a16, 16000, 44100)
            op128 = opus_roundtrip_48k(a16, bitrate=128000)
            op24 = opus_roundtrip_48k(a16, bitrate=24000)

            stages["F1_upload"].append(run_upload(client, a16, 16000, clip))
            stages["F2_live_48k_ws"].append(run_ws_stream_with_ttv(client, a48, 48000, clip, source="mic"))
            stages["F2_live_44k1_ws"].append(run_ws_stream_with_ttv(client, a44, 44100, clip, source="mic"))
            stages["F3_voip_opus128k_ws"].append(run_ws_stream_with_ttv(client, op128, 48000, clip, source="voip"))
            stages["F3_voip_opus24k_ws"].append(run_ws_stream_with_ttv(client, op24, 48000, clip, source="voip"))
            if (idx + 1) % 24 == 0:
                print(f"  Completed {idx + 1}/{len(all_test)} held-out test clips...")

        print("\n=== FINAL HELD-OUT TEST RESULTS (COMBINED N=96, PLUS SPLIT BREAKDOWN) ===")
        summaries: dict[str, Any] = {}
        for st_name, rows in stages.items():
            s_all = summarize_with_ci(rows)
            s_la = summarize_with_ci([r for r in rows if r["corpus"] == "asvspoof2019_la"])
            s_df = summarize_with_ci([r for r in rows if r["corpus"] == "asvspoof2021_df"])
            ttv_vals = [r["first_decided_s"] for r in rows if r.get("first_decided_s") is not None]
            s_all["time_to_first_decided_s"] = {
                "mean": round(float(np.mean(ttv_vals)), 2),
                "median": round(float(np.median(ttv_vals)), 2),
                "p90": round(float(np.percentile(ttv_vals, 90)), 2),
            } if ttv_vals else None
            summaries[st_name] = {"combined": s_all, "la_test": s_la, "df21_test": s_df}

            print(f"\n[{st_name}]")
            for sub_name, s in [("COMBINED (96)", s_all), ("LA_TEST (60)", s_la), ("DF21_TEST (36)", s_df)]:
                print(
                    f"  {sub_name:<15} | BalAcc={s['strict_bal_acc_pct']:5.2f}% (Dec={s['decided_bal_acc_pct']}%) "
                    f"| Acc95%={s['overall_strict_acc_ci95']} | FPR={s['fpr_ci95']} | FNR={s['fnr_ci95']} "
                    f"| SessUnc={s['sess_unc_ci95'][0]:4.1f}% CardUnc={s['live_card_unc_pct']:4.1f}% "
                    f"| AUC={s['win_auc']} ECE={s['win_ece']} Gap={s['cal_gap_pp']}pp"
                )
                print(f"                  | CM={s['confusion_matrix']} | Lat={s['latency']}")
            if s_all.get("time_to_first_decided_s"):
                print(f"                  | Time-to-first-decided={s_all['time_to_first_decided_s']}")

        # Transition delay tests (5 H->A and 5 A->H pairs from la_test)
        print("\n=== TRANSITION DETECTION DELAY BENCHMARK (HELD-OUT LA_TEST) ===")
        humans = [c for c in la_test if c["label"] == "human"][:5]
        ais = [c for c in la_test if c["label"] == "ai"][:5]
        transitions = []
        for i in range(5):
            h_a, _ = sf.read(humans[i]["path"], dtype="float32")
            a_a, _ = sf.read(ais[i]["path"], dtype="float32")
            transitions.append(measure_transition(client, h_a, a_a, "human_to_ai", "mic", use_opus=False))
            transitions.append(measure_transition(client, a_a, h_a, "ai_to_human", "mic", use_opus=False))
            transitions.append(measure_transition(client, h_a, a_a, "human_to_ai", "voip", use_opus=True))
            transitions.append(measure_transition(client, a_a, h_a, "ai_to_human", "voip", use_opus=True))

        trans_summary = {}
        for src in ("mic", "voip"):
            for d in ("human_to_ai", "ai_to_human"):
                subset = [t for t in transitions if t["source"] == src and t["direction"] == d]
                delays = [t["flip_delay_s"] for t in subset if t["flip_delay_s"] is not None]
                trans_summary[f"{src}_{d}"] = {
                    "n_pairs": len(subset),
                    "detected_flips": len(delays),
                    "mean_delay_s": round(float(np.mean(delays)), 2) if delays else None,
                    "max_delay_s": round(float(np.max(delays)), 2) if delays else None,
                    "delays_s": delays,
                }
                print(f"  {src:<4} {d:<12}: {len(delays)}/{len(subset)} flipped, delays={delays}, mean={trans_summary[f'{src}_{d}']['mean_delay_s']}s")

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_health": inference_service.get_health(),
            "heldout_summary": summaries,
            "transition_summary": trans_summary,
            "transition_details": transitions,
            "heldout_details": dict(stages),
        }, indent=2))
        print(f"\nSaved final held-out test results to {OUT_PATH}")
    finally:
        if client_cm is not None:
            client_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
