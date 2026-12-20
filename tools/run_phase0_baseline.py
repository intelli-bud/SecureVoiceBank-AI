#!/usr/bin/env python3
"""
Phase 0 Baseline Measurement for SecureVoiceBank-AI:
Measures the CURRENT (unmodified) backend on the validation splits (la_val + df21_val)
across:
  - F1 Upload (/api/detect)
  - F2 Live Mic (/api/live-detect source=live, 48 kHz 2s Float32 WAV chunks)
  - F3 VoIP 128k Opus (/api/live-detect source=voip, 48 kHz Opus 128 kbps -> 2s Float32 WAV)
  - F3 VoIP 24k Opus  (/api/live-detect source=voip, 48 kHz Opus 24 kbps  -> 2s Float32 WAV)

Outputs detailed JSON + printed summary tables (distributions, AUC, mean gap,
% UNCERTAIN, confusion matrices, and exact reasons for UNCERTAIN verdicts).
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import time
import uuid
from pathlib import Path

import av
import httpx
import numpy as np
import soundfile as sf
import soxr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase0_baseline.json"


def wav_float32_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), int(sr), format="WAV", subtype="FLOAT")
    return buf.getvalue()


def upsample_48k(audio_16k: np.ndarray) -> np.ndarray:
    return soxr.resample(np.asarray(audio_16k, dtype=np.float32), 16000, 48000, quality="VHQ").astype(np.float32)


def opus_roundtrip_48k(audio_16k: np.ndarray, bitrate: int = 128000) -> np.ndarray:
    a48 = upsample_48k(audio_16k)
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
    out = np.concatenate(dec).astype(np.float32) if dec else np.empty(0, dtype=np.float32)
    return out[: len(a48)]


def run_upload(client: httpx.Client, api_base: str, clip: dict) -> dict:
    audio, sr = sf.read(clip["path"], dtype="float32")
    t0 = time.perf_counter()
    r = client.post(
        f"{api_base}/api/detect",
        files={"file": (Path(clip["path"]).name, wav_float32_bytes(audio, sr), "audio/wav")},
        timeout=60.0,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    r.raise_for_status()
    d = r.json()
    det = d.get("detection") or {}
    wins = det.get("window_results") or []
    return {
        "id": clip["id"],
        "corpus": clip["corpus"],
        "label": clip["label"],
        "verdict": det.get("verdict") if d.get("speech_detected") else "NO_SPEECH",
        "reason": det.get("reason", d.get("message", "")),
        "session_score": det.get("ai_probability"),
        "window_raw_scores": [w.get("raw_ai_probability") for w in wins],
        "window_cal_scores": [w.get("ai_probability") for w in wins],
        "window_verdicts": [w.get("verdict") for w in wins],
        "window_snrs": [w.get("estimated_snr_db") for w in wins],
        "window_speech_ratios": [w.get("speech_ratio") for w in wins],
        "valid_windows": len(wins),
        "elapsed_ms": dt_ms,
    }


def run_stream(client: httpx.Client, api_base: str, clip: dict, audio_48k: np.ndarray, source: str) -> dict:
    sid = f"p0-{source}-{clip['id']}-{uuid.uuid4().hex[:6]}"
    sr = 48000
    chunk_n = sr * 2  # 2-second chunks identical to pcm-recorder-worklet.js
    t0 = time.perf_counter()
    win_raw, win_cal, win_verdicts, win_snrs, win_sr, live_verdicts, live_reasons = [], [], [], [], [], [], []
    seq = 0
    for start in range(0, len(audio_48k), chunk_n):
        chunk = audio_48k[start : start + chunk_n]
        if len(chunk) < int(sr * 0.25):
            break
        r = client.post(
            f"{api_base}/api/live-detect",
            files={"file": (f"{sid}_{seq}.wav", wav_float32_bytes(chunk, sr), "audio/wav")},
            data={"session_id": sid, "source": source, "seq": str(seq)},
            timeout=60.0,
        )
        r.raise_for_status()
        body = r.json()
        if body.get("state") == "scored" and body.get("detection"):
            lv = body.get("live_verdict") or {}
            live_verdicts.append(lv.get("verdict"))
            live_reasons.append(lv.get("reason", ""))
            for w in body["detection"].get("window_results") or []:
                win_raw.append(w.get("raw_ai_probability"))
                win_cal.append(w.get("ai_probability"))
                win_verdicts.append(w.get("verdict"))
                win_snrs.append(w.get("estimated_snr_db"))
                win_sr.append(w.get("speech_ratio"))
        seq += 1

    end_r = client.post(f"{api_base}/api/live-detect/end?session_id={sid}", timeout=30.0)
    end_r.raise_for_status()
    summary = end_r.json().get("session_summary") or {}
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "id": clip["id"],
        "corpus": clip["corpus"],
        "label": clip["label"],
        "verdict": summary.get("verdict", "NO_SPEECH") if summary.get("valid_speech_windows", 0) > 0 else "NO_SPEECH",
        "reason": summary.get("reason", ""),
        "session_score": summary.get("smoothed_ai_probability") if summary.get("valid_speech_windows", 0) > 0 else None,
        "window_raw_scores": win_raw,
        "window_cal_scores": win_cal,
        "window_verdicts": win_verdicts,
        "live_card_verdicts": live_verdicts,
        "live_card_reasons": live_reasons,
        "window_snrs": win_snrs,
        "window_speech_ratios": win_sr,
        "valid_windows": summary.get("valid_speech_windows", 0),
        "rejected_windows": summary.get("rejected_windows", 0),
        "rejected_reasons": summary.get("rejected_reasons", {}),
        "elapsed_ms": dt_ms,
    }


def summarize_condition(name: str, rows: list[dict]) -> dict:
    cm = {
        "human": {"GENUINE": 0, "UNCERTAIN": 0, "AI": 0, "NO_SPEECH": 0},
        "ai": {"GENUINE": 0, "UNCERTAIN": 0, "AI": 0, "NO_SPEECH": 0},
    }
    h_scores, a_scores = [], []
    h_wscores, a_wscores = [], []
    all_win_verdicts = collections.Counter()
    live_card_verdicts = collections.Counter()
    unc_reasons = collections.Counter()
    low_snr_windows = 0
    total_windows = 0

    for r in rows:
        lab = r["label"]
        v = r["verdict"] or "NO_SPEECH"
        cm[lab][v] = cm[lab].get(v, 0) + 1
        if r["session_score"] is not None:
            (h_scores if lab == "human" else a_scores).append(float(r["session_score"]))
        for ws in r["window_raw_scores"]:
            if ws is not None:
                (h_wscores if lab == "human" else a_wscores).append(float(ws))
        for wv in r["window_verdicts"]:
            all_win_verdicts[wv] += 1
            total_windows += 1
        for lv in r.get("live_card_verdicts", []):
            live_card_verdicts[lv] += 1
        for snr in r.get("window_snrs", []):
            if snr is not None and snr < 8.0:
                low_snr_windows += 1
        if v == "UNCERTAIN":
            unc_reasons[r["reason"][:90]] += 1

    def _stats(vals):
        if not vals:
            return None
        arr = np.array(vals, dtype=np.float64)
        return {
            "n": len(vals),
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    auc_sess = None
    if h_scores and a_scores:
        y = [0] * len(h_scores) + [1] * len(a_scores)
        s = h_scores + a_scores
        auc_sess = round(float(roc_auc_score(y, s)), 5)

    auc_win = None
    if h_wscores and a_wscores:
        y = [0] * len(h_wscores) + [1] * len(a_wscores)
        s = h_wscores + a_wscores
        auc_win = round(float(roc_auc_score(y, s)), 5)

    nh = sum(cm["human"].values())
    na = sum(cm["ai"].values())
    n_tot = nh + na
    unc_sess = cm["human"]["UNCERTAIN"] + cm["ai"]["UNCERTAIN"]
    unc_sess_pct = round(100.0 * unc_sess / max(1, n_tot), 2)
    unc_win_pct = round(100.0 * all_win_verdicts.get("UNCERTAIN", 0) / max(1, total_windows), 2)
    live_card_tot = sum(live_card_verdicts.values())
    unc_live_card_pct = round(100.0 * live_card_verdicts.get("UNCERTAIN", 0) / max(1, live_card_tot), 2) if live_card_tot else None

    # Strict balanced accuracy counting UNCERTAIN/NO_SPEECH as errors (honest, no abstention inflation)
    tpr_strict = cm["ai"]["AI"] / max(1, na)
    tnr_strict = cm["human"]["GENUINE"] / max(1, nh)
    bal_acc_strict = round(50.0 * (tpr_strict + tnr_strict), 2)
    fpr_hard = round(100.0 * cm["human"]["AI"] / max(1, nh), 2)
    fnr_hard = round(100.0 * cm["ai"]["GENUINE"] / max(1, na), 2)

    # Decided-only balanced accuracy (always reported alongside coverage!)
    dec_h = cm["human"]["GENUINE"] + cm["human"]["AI"]
    dec_a = cm["ai"]["GENUINE"] + cm["ai"]["AI"]
    coverage_pct = round(100.0 * (dec_h + dec_a) / max(1, n_tot), 2)
    bal_acc_decided = round(
        50.0 * ((cm["ai"]["AI"] / max(1, dec_a)) + (cm["human"]["GENUINE"] / max(1, dec_h))), 2
    ) if (dec_h and dec_a) else None

    mean_gap_sess = round(float(np.mean(a_scores) - np.mean(h_scores)), 2) if (h_scores and a_scores) else None
    mean_gap_win = round(float(np.mean(a_wscores) - np.mean(h_wscores)), 2) if (h_wscores and a_wscores) else None

    return {
        "condition": name,
        "n_human": nh,
        "n_ai": na,
        "confusion_matrix": cm,
        "session_score_human": _stats(h_scores),
        "session_score_ai": _stats(a_scores),
        "window_raw_human": _stats(h_wscores),
        "window_raw_ai": _stats(a_wscores),
        "auc_session": auc_sess,
        "auc_window_raw": auc_win,
        "mean_gap_session_pp": mean_gap_sess,
        "mean_gap_window_raw_pp": mean_gap_win,
        "uncertain_session_pct": unc_sess_pct,
        "uncertain_window_pct": unc_win_pct,
        "uncertain_live_card_pct": unc_live_card_pct,
        "coverage_pct": coverage_pct,
        "balanced_acc_strict_pct": bal_acc_strict,
        "balanced_acc_decided_pct": bal_acc_decided,
        "fpr_human_to_ai_pct": fpr_hard,
        "fnr_ai_to_genuine_pct": fnr_hard,
        "total_windows": total_windows,
        "low_snr_lt_8db_windows": low_snr_windows,
        "low_snr_lt_8db_pct": round(100.0 * low_snr_windows / max(1, total_windows), 2),
        "window_verdict_counts": dict(all_win_verdicts),
        "live_card_verdict_counts": dict(live_card_verdicts),
        "top_uncertain_reasons": unc_reasons.most_common(5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8004")
    ap.add_argument("--splits", nargs="+", default=["la_val", "df21_val"])
    ap.add_argument("--max-per-class", type=int, default=15)
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text())
    clips: list[dict] = []
    for sp in args.splits:
        sp_items = manifest["splits"].get(sp, [])
        hs = [c for c in sp_items if c["label"] == "human"][: args.max_per_class]
        ais = [c for c in sp_items if c["label"] == "ai"][: args.max_per_class]
        clips.extend(hs + ais)
    print(f"Loaded {len(clips)} clips across splits={args.splits} (human={sum(c['label']=='human' for c in clips)}, ai={sum(c['label']=='ai' for c in clips)})", flush=True)

    results = {"F1_upload": [], "F2_live_48k": [], "F3_voip_opus128k": [], "F3_voip_opus24k": []}
    with httpx.Client() as client:
        assert client.get(f"{args.api}/api/health", timeout=5.0).status_code == 200
        for idx, c in enumerate(clips, start=1):
            audio16, sr = sf.read(c["path"], dtype="float32")
            assert sr == 16000
            a48 = upsample_48k(audio16)
            v128 = opus_roundtrip_48k(audio16, 128000)
            v24 = opus_roundtrip_48k(audio16, 24000)

            r_u = run_upload(client, args.api, c)
            r_l = run_stream(client, args.api, c, a48, "live")
            r_v128 = run_stream(client, args.api, c, v128, "voip")
            r_v24 = run_stream(client, args.api, c, v24, "voip")

            results["F1_upload"].append(r_u)
            results["F2_live_48k"].append(r_l)
            results["F3_voip_opus128k"].append(r_v128)
            results["F3_voip_opus24k"].append(r_v24)
            print(
                f"[{idx:02d}/{len(clips)}] {c['id']:20s} ({c['label']:5s}) | "
                f"F1={r_u['verdict']:9s}({str(r_u['session_score']):>6s}) | "
                f"F2={r_l['verdict']:9s}({str(r_l['session_score']):>6s}) | "
                f"F3_128k={r_v128['verdict']:9s}({str(r_v128['session_score']):>6s}) | "
                f"F3_24k={r_v24['verdict']:9s}({str(r_v24['session_score']):>6s})",
                flush=True,
            )

    summaries = {}
    for cond, rows in results.items():
        summaries[cond] = {
            "overall": summarize_condition(cond, rows),
            "by_corpus": {
                corp: summarize_condition(f"{cond}:{corp}", [r for r in rows if r["corpus"] == corp])
                for corp in sorted({r["corpus"] for r in rows})
            },
        }

    out = {"splits": args.splits, "n_clips": len(clips), "summaries": summaries, "per_clip": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

    print("\n================ PHASE 0 BASELINE SUMMARY (OVERALL) ================")
    for cond, s in summaries.items():
        o = s["overall"]
        print(
            f"{cond:18s} | AUC_win={o['auc_window_raw']} AUC_sess={o['auc_session']} | "
            f"Gap_win={o['mean_gap_window_raw_pp']}pp | "
            f"UncSess={o['uncertain_session_pct']}% UncWin={o['uncertain_window_pct']}% UncCard={o['uncertain_live_card_pct']}% | "
            f"LowSNR<8dB={o['low_snr_lt_8db_pct']}% | "
            f"StrictBalAcc={o['balanced_acc_strict_pct']}% FPR={o['fpr_human_to_ai_pct']}% FNR={o['fnr_ai_to_genuine_pct']}%"
        )
        print(f"   CM: human={o['confusion_matrix']['human']} | ai={o['confusion_matrix']['ai']}")
        if o["top_uncertain_reasons"]:
            print(f"   Top UNCERTAIN reasons: {o['top_uncertain_reasons'][:3]}")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
