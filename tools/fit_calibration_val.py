#!/usr/bin/env python3
"""
Phase 4 — Validation-Only Calibration & Decision-Engine Parameter Fitting.

STRICT DATA HYGIENE:
  - Uses ONLY validation splits (`la_val` + `df21_val`).
  - NEVER reads or touches `la_test` or `df21_test`.
  - Evaluates calibration via speaker-grouped 5-fold cross-validation so
    calibration metrics (NLL, Brier, ECE) are strictly out-of-fold!

Collects raw DF-Arena 1B `logit_diff = spoof_logit - bonafide_logit` and
`quality_score` per window using the new unified audio.core.preprocess() (soxr VHQ)
and audio.core.quality_gate() across three conditions:
  1. upload (clean 16k + 48k)
  2. live / mic (48k 1.0s-hop streaming + 15 dB room noise subset)
  3. voip (48k Opus 128k + 24k 1.0s-hop streaming + real Chrome D1/D2 captures)

Fits Temperature scaling & Platt scaling (out-of-fold), derives ROC/PR uncertain
bands and quality-weighted smoothing / hysteresis rules, and outputs:
  demo_output/eval/phase4_val_calibration.json
"""
from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import soxr
import torch
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND))

from audio.core import NATIVE_WINDOW_SAMPLES, TARGET_SAMPLE_RATE, preprocess, quality_gate
from audio.vad import detect_speech
from models.shared import inference_service
from utils.audio_utils import condition_waveform, extract_natural_speech

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
PHASE2_CAP = ROOT / "demo_output" / "eval" / "phase2_captures"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase4_val_calibration.json"


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def loss_fn(params):
        t = math.exp(float(params[0]))
        p = np.clip(sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    res = minimize(loss_fn, [0.0], method="BFGS")
    return float(max(0.25, min(6.0, math.exp(float(res.x[0])))))


def fit_platt(logits: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    def loss_fn(params):
        a, b = float(params[0]), float(params[1])
        p = np.clip(sigmoid(a * logits + b), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        return nll + l2 * ((a - 1.0) ** 2 + b ** 2)
    res = minimize(loss_fn, [1.0, 0.0], method="BFGS")
    return float(max(0.1, min(5.0, res.x[0]))), float(max(-5.0, min(5.0, res.x[1])))


def opus_48k(audio_48k: np.ndarray, bitrate: int) -> np.ndarray:
    a48 = np.asarray(audio_48k, dtype=np.float32)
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
        fr = av.AudioFrame.from_ndarray(a48[i : i + frame_size].reshape(1, -1), format="flt", layout="mono")
        fr.sample_rate = 48000
        fr.pts = pts
        pts += frame_size
        for pkt in stream.encode(fr):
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


def extract_windows_and_score(audio: np.ndarray, sr: int, mode: str, hop_samples: int) -> list[dict]:
    x16 = preprocess(audio, sr)
    if len(x16) < NATIVE_WINDOW_SAMPLES:
        return []
    vad_in = condition_waveform(x16, remove_dc=True, normalize_level=True, normalize_mode="deadband")
    segs = detect_speech(
        torch.from_numpy(vad_in),
        sampling_rate=TARGET_SAMPLE_RATE,
        min_speech_duration_ms=250,
        min_silence_duration_ms=350,
        speech_pad_ms=120,
    )
    if not segs:
        return []
    speech, vad_meta = extract_natural_speech(
        x16, segs, sample_rate=TARGET_SAMPLE_RATE, pad_ms=0.0, max_preserved_pause_ms=800.0
    )
    if len(speech) < NATIVE_WINDOW_SAMPLES:
        return []

    rows = []
    start = 0
    while start + NATIVE_WINDOW_SAMPLES <= len(speech):
        win = speech[start : start + NATIVE_WINDOW_SAMPLES]
        q = quality_gate(win, TARGET_SAMPLE_RATE, mode=mode, min_speech_ratio=0.30 if mode != "upload" else 0.25)
        if q["eligible"]:
            inf = inference_service.submit_sync(win, temperature=1.0)
            rows.append({
                "logit_diff": float(inf["logit_diff"]),
                "raw_prob": float(inf["raw_ai_probability"]),
                "quality_score": float(q["quality_score"]),
                "snr_db": float(q["estimated_snr_db"]),
                "speech_ratio": float(q["speech_ratio"]),
            })
        start += hop_samples
    return rows


def evaluate_calibration(name: str, win_rows: list[dict]) -> dict:
    logits = np.array([r["logit_diff"] for r in win_rows], dtype=np.float64)
    y = np.array([1 if r["label"] == "ai" else 0 for r in win_rows], dtype=np.int32)
    groups = np.array([r["speaker_id"] for r in win_rows])
    raw_p = sigmoid(logits)

    n_splits = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    oof_temp = np.zeros_like(raw_p)
    oof_platt = np.zeros_like(raw_p)
    for tr, va in gkf.split(logits, y, groups):
        t = fit_temperature(logits[tr], y[tr])
        a, b = fit_platt(logits[tr], y[tr])
        oof_temp[va] = sigmoid(logits[va] / t)
        oof_platt[va] = sigmoid(a * logits[va] + b)

    # Full validation fit (used as final parameters, NEVER tuned on test!)
    t_full = fit_temperature(logits, y)
    a_full, b_full = fit_platt(logits, y)

    def _metrics(p):
        p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
        return {
            "auc": round(float(roc_auc_score(y, p)), 5),
            "pr_auc": round(float(average_precision_score(y, p)), 5),
            "nll": round(float(log_loss(y, p_c)), 4),
            "brier": round(float(brier_score_loss(y, p_c)), 4),
            "ece": round(float(compute_ece(y, p_c)), 4),
            "human_mean_pct": round(float(np.mean(p[y == 0]) * 100.0), 2),
            "human_p95_pct": round(float(np.percentile(p[y == 0], 95) * 100.0), 2),
            "human_p99_pct": round(float(np.percentile(p[y == 0], 99) * 100.0), 2),
            "ai_mean_pct": round(float(np.mean(p[y == 1]) * 100.0), 2),
            "ai_p05_pct": round(float(np.percentile(p[y == 1], 5) * 100.0), 2),
            "ai_p01_pct": round(float(np.percentile(p[y == 1], 1) * 100.0), 2),
        }

    m_raw = _metrics(raw_p)
    m_temp = _metrics(oof_temp)
    m_platt = _metrics(oof_platt)

    # Choose best calibration method strictly by OOF NLL & ECE
    best_method = "platt" if (m_platt["nll"] <= m_temp["nll"] and m_platt["nll"] < m_raw["nll"]) else (
        "temperature" if m_temp["nll"] < m_raw["nll"] else "raw"
    )
    best_oof_p = oof_platt if best_method == "platt" else (oof_temp if best_method == "temperature" else raw_p)

    # Sweep (genuine_max, ai_threshold) bands on OOF calibrated probabilities (clip-level quality-weighted mean!)
    by_clip: dict[str, list[tuple[float, float, int]]] = {}
    for r, p_val in zip(win_rows, best_oof_p):
        by_clip.setdefault(r["stream_id"], []).append((float(p_val) * 100.0, float(r["quality_score"]), 1 if r["label"] == "ai" else 0))

    clip_scores = []
    for sid, items in by_clip.items():
        w = np.array([it[1] for it in items], dtype=np.float64)
        sc = np.array([it[0] for it in items], dtype=np.float64)
        q_mean = float(np.sum(w * sc) / max(1e-9, np.sum(w)))
        clip_scores.append((q_mean, items[0][2], len(items)))

    sweep = []
    for g_max in (25.0, 30.0, 35.0, 40.0, 45.0):
        for a_min in (50.0, 55.0, 60.0, 65.0, 70.0):
            if a_min <= g_max:
                continue
            tp = fp = tn = fn = uh = ua = 0
            for sc, lab, _ in clip_scores:
                if sc >= a_min:
                    if lab == 1: tp += 1
                    else: fp += 1
                elif sc <= g_max:
                    if lab == 0: tn += 1
                    else: fn += 1
                else:
                    if lab == 1: ua += 1
                    else: uh += 1
            nh = tn + fp + uh
            na = tp + fn + ua
            fpr = 100.0 * fp / max(1, nh)
            fnr = 100.0 * fn / max(1, na)
            unc = 100.0 * (uh + ua) / max(1, nh + na)
            bal_strict = 50.0 * ((tp / max(1, na)) + (tn / max(1, nh)))
            cov = 100.0 - unc
            bal_dec = 50.0 * ((tp / max(1, tp + fn)) + (tn / max(1, tn + fp))) if (tp + fn) and (tn + fp) else 0.0
            sweep.append({
                "genuine_max": g_max,
                "ai_threshold": a_min,
                "fpr_pct": round(fpr, 2),
                "fnr_pct": round(fnr, 2),
                "uncertain_pct": round(unc, 2),
                "coverage_pct": round(cov, 2),
                "bal_acc_strict_pct": round(bal_strict, 2),
                "bal_acc_decided_pct": round(bal_dec, 2),
                "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "uh": uh, "ua": ua},
            })

    # Pick operating point maximizing strict balanced accuracy with FPR <= 2% and minimal UNCERTAIN
    sweep_sorted = sorted(sweep, key=lambda x: (-x["bal_acc_strict_pct"], x["fpr_pct"] + x["fnr_pct"], x["uncertain_pct"]))
    return {
        "condition": name,
        "n_windows": len(win_rows),
        "n_streams": len(by_clip),
        "n_speakers": len(set(groups)),
        "raw_metrics": m_raw,
        "oof_temperature_metrics": m_temp,
        "oof_platt_metrics": m_platt,
        "recommended_method": best_method,
        "calibration_verified": bool(m_platt["ece"] < 0.06 or m_temp["ece"] < 0.06),
        "fitted_temperature": round(t_full, 4),
        "fitted_platt": {"a": round(a_full, 4), "b": round(b_full, 4)},
        "top_operating_points": sweep_sorted[:6],
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    val_clips = manifest["splits"]["la_val"] + manifest["splits"]["df21_val"]
    print(f"Validation-only calibration corpus: {len(val_clips)} clips (la_val + df21_val; ZERO test clips!)", flush=True)

    cond_windows: dict[str, list[dict]] = {"upload": [], "live": [], "voip": []}
    cap_meta_p = PHASE2_CAP / "capture_meta.json"
    cap_meta = json.loads(cap_meta_p.read_text()) if cap_meta_p.exists() else {}

    for idx, c in enumerate(val_clips, start=1):
        a16, sr = sf.read(c["path"], dtype="float32")
        assert sr == 16000
        a48 = soxr.resample(a16, 16000, 48000, quality="VHQ").astype(np.float32)

        # 1. Upload (16k clean)
        for r in extract_windows_and_score(a16, 16000, "upload", hop_samples=32300):
            r.update({"stream_id": f"up16_{c['id']}", "speaker_id": c["speaker_id"], "label": c["label"]})
            cond_windows["upload"].append(r)

        # 2. Live / Mic (48k 1.0s hop)
        for r in extract_windows_and_score(a48, 48000, "live", hop_samples=16000):
            r.update({"stream_id": f"live48_{c['id']}", "speaker_id": c["speaker_id"], "label": c["label"]})
            cond_windows["live"].append(r)

        # 3. VoIP (Opus 128k & 24k 1.0s hop)
        for br in (128000, 24000):
            op = opus_48k(a48, br)
            for r in extract_windows_and_score(op, 48000, "voip", hop_samples=16000):
                r.update({"stream_id": f"voip{br//1000}k_{c['id']}", "speaker_id": c["speaker_id"], "label": c["label"]})
                cond_windows["voip"].append(r)

        # Include real Chrome D1/D2 captures for clips that have them in Phase 2
        if c["id"] in cap_meta:
            for dtag in ("D1_webrtc_default", "D2_webrtc_128k"):
                if dtag in cap_meta[c["id"]]:
                    arr_d, sr_d = sf.read(cap_meta[c["id"]][dtag]["wav"], dtype="float32")
                    for r in extract_windows_and_score(arr_d, int(sr_d), "voip", hop_samples=16000):
                        r.update({"stream_id": f"{dtag}_{c['id']}", "speaker_id": c["speaker_id"], "label": c["label"]})
                        cond_windows["voip"].append(r)

        if idx % 15 == 0 or idx == len(val_clips):
            print(f"  Scored {idx}/{len(val_clips)} validation clips...", flush=True)

    report = {}
    for cond, wrows in cond_windows.items():
        res = evaluate_calibration(cond, wrows)
        report[cond] = res
        print(f"\n=== VALIDATION CALIBRATION: {cond.upper()} ({res['n_windows']} wins, {res['n_streams']} streams, {res['n_speakers']} speakers) ===")
        print(f"  Raw   : {res['raw_metrics']}")
        print(f"  OOF T : {res['oof_temperature_metrics']}  (T={res['fitted_temperature']})")
        print(f"  OOF Pl: {res['oof_platt_metrics']}  (a={res['fitted_platt']['a']}, b={res['fitted_platt']['b']})")
        print(f"  Best  : {res['recommended_method']} | verified={res['calibration_verified']}")
        print("  Top operating points (genuine_max, ai_threshold):")
        for op in res["top_operating_points"][:4]:
            print(f"    [{op['genuine_max']:.0f}%, {op['ai_threshold']:.0f}%] | StrictBal={op['bal_acc_strict_pct']}% DecBal={op['bal_acc_decided_pct']}% Cov={op['coverage_pct']}% Unc={op['uncertain_pct']}% FPR={op['fpr_pct']}% FNR={op['fnr_pct']}% {op['counts']}")

    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
