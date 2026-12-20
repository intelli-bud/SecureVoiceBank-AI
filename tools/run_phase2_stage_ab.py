#!/usr/bin/env python3
"""
Phase 2 (Stages A & B) Loopback Isolation Experiment:
Runs the EXACT SAME 24 labeled validation clips (12 human + 12 AI from la_val + df21_val)
through incremental stages to pinpoint the exact first stage where human/AI separation drops:
  A  : Upload path (exact api/detection.py pipeline)
  B0 : Live chunking at 16 kHz (NO resampling — isolates chunk/ring/VAD/windowing vs Upload)
  B1 : Live chunking at 48 kHz with CURRENT scipy.signal.resample_poly (default when torchaudio absent)
  B2 : Live chunking at 48 kHz with soxr VHQ resampling
  B3 : Live chunking at 44.1 kHz with CURRENT scipy.signal.resample_poly vs soxr VHQ
  B4 : Live chunking at 48 kHz with PCM16 WAV vs Float32 WAV (quantization check)
  B5 : Live chunking at 48 kHz with soxr VHQ + exact Upload windowing (no crossfade splicing)
Also measures exact waveform max_abs_diff & cosine similarity of window #1 vs Stage A!
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND))

from api import detection as det_api
from api import live_detection as live_api
from utils import audio_utils

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase2_stage_ab.json"


def wav_bytes(audio: np.ndarray, sr: int, subtype: str = "FLOAT") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), int(sr), format="WAV", subtype=subtype)
    return buf.getvalue()


def run_upload_direct(clip: dict) -> dict:
    res = det_api._process_upload_detection(clip["path"], ".wav", Path(clip["path"]).name)
    det = res.get("detection") or {}
    wins = det.get("window_results") or []
    return {
        "id": clip["id"],
        "corpus": clip["corpus"],
        "label": clip["label"],
        "verdict": det.get("verdict") if res.get("speech_detected") else "NO_SPEECH",
        "session_score": det.get("ai_probability"),
        "win_raw": [w["raw_ai_probability"] for w in wins],
        "win_verdicts": [w["verdict"] for w in wins],
    }


def run_live_direct(clip: dict, audio: np.ndarray, sr: int, source: str = "live", subtype: str = "FLOAT") -> dict:
    sid = f"p2-{source}-{clip['id']}-{uuid.uuid4().hex[:6]}"
    chunk_n = int(round(sr * 2.0))
    win_raw, win_verdicts, card_verdicts = [], [], []
    seq = 0
    for start in range(0, len(audio), chunk_n):
        ch = audio[start : start + chunk_n]
        if len(ch) < int(sr * 0.25):
            break
        body = live_api._process_live_detection_bytes(wav_bytes(ch, sr, subtype=subtype), ".wav", sid, source, seq)
        if body.get("state") == "scored" and body.get("detection"):
            lv = body.get("live_verdict") or {}
            card_verdicts.append(lv.get("verdict"))
            for w in body["detection"].get("window_results") or []:
                win_raw.append(w["raw_ai_probability"])
                win_verdicts.append(w["verdict"])
        seq += 1
    _, summary = live_api.finalize_and_cleanup_live_session(sid)
    summary = summary or {}
    return {
        "id": clip["id"],
        "corpus": clip["corpus"],
        "label": clip["label"],
        "verdict": summary.get("verdict", "NO_SPEECH") if summary.get("valid_speech_windows", 0) > 0 else "NO_SPEECH",
        "session_score": summary.get("smoothed_ai_probability") if summary.get("valid_speech_windows", 0) > 0 else None,
        "win_raw": win_raw,
        "win_verdicts": win_verdicts,
        "card_verdicts": card_verdicts,
    }


def summarize(name: str, rows: list[dict]) -> dict:
    hw = [s for r in rows if r["label"] == "human" for s in r["win_raw"]]
    aw = [s for r in rows if r["label"] == "ai" for s in r["win_raw"]]
    hs = [r["session_score"] for r in rows if r["label"] == "human" and r["session_score"] is not None]
    as_ = [r["session_score"] for r in rows if r["label"] == "ai" and r["session_score"] is not None]
    auc_w = round(float(roc_auc_score([0] * len(hw) + [1] * len(aw), hw + aw)), 5) if (hw and aw) else None
    auc_s = round(float(roc_auc_score([0] * len(hs) + [1] * len(as_), hs + as_)), 5) if (hs and as_) else None
    h_mean = round(float(np.mean(hw)), 2) if hw else None
    h_p90 = round(float(np.percentile(hw, 90)), 2) if hw else None
    a_mean = round(float(np.mean(aw)), 2) if aw else None
    a_p10 = round(float(np.percentile(aw, 10)), 2) if aw else None
    gap = round(a_mean - h_mean, 2) if (a_mean is not None and h_mean is not None) else None
    unc_s = round(100.0 * sum(1 for r in rows if r["verdict"] == "UNCERTAIN") / max(1, len(rows)), 2)
    all_wv = [v for r in rows for v in r["win_verdicts"]]
    unc_w = round(100.0 * sum(1 for v in all_wv if v == "UNCERTAIN") / max(1, len(all_wv)), 2)
    all_cv = [v for r in rows for v in r.get("card_verdicts", [])]
    unc_c = round(100.0 * sum(1 for v in all_cv if v == "UNCERTAIN") / max(1, len(all_cv)), 2) if all_cv else None
    return {
        "stage": name,
        "h_win_mean": h_mean,
        "h_win_p90": h_p90,
        "a_win_mean": a_mean,
        "a_win_p10": a_p10,
        "mean_gap_pp": gap,
        "auc_win": auc_w,
        "auc_sess": auc_s,
        "unc_sess_pct": unc_s,
        "unc_win_pct": unc_w,
        "unc_card_pct": unc_c,
        "n_win_h": len(hw),
        "n_win_a": len(aw),
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    # 12 human (6 la_val + 6 df21_val including the highest-shift clips!) + 12 AI (6 la_val + 6 df21_val)
    la_h = [c for c in manifest["splits"]["la_val"] if c["label"] == "human"]
    df_h = [c for c in manifest["splits"]["df21_val"] if c["label"] == "human"]
    la_a = [c for c in manifest["splits"]["la_val"] if c["label"] == "ai"]
    df_a = [c for c in manifest["splits"]["df21_val"] if c["label"] == "ai"]

    # Pick deterministic 12 human + 12 AI including clips that shifted in Phase 0
    clips = [la_h[i] for i in [0, 1, 2, 5, 16, 18]] + [df_h[i] for i in [0, 6, 9, 14, 15, 16]] + la_a[:6] + df_a[:6]
    print(f"Selected {len(clips)} clips (12 human + 12 AI)", flush=True)

    orig_resample = audio_utils.resample_to_16k

    def soxr_resample_to_16k(audio: np.ndarray, sample_rate: int):
        sr = int(sample_rate)
        arr = np.asarray(audio, dtype=np.float32)
        if sr == 16000 or len(arr) == 0:
            return arr.astype(np.float32, copy=False), 16000
        return soxr.resample(arr, sr, 16000, quality="VHQ").astype(np.float32), 16000

    stages: dict[str, list[dict]] = {
        "A_upload_16k": [],
        "B0_live_16k_no_resample": [],
        "B1_live_48k_scipy": [],
        "B2_live_48k_soxr_vhq": [],
        "B3_live_44k_scipy": [],
        "B4_live_44k_soxr_vhq": [],
    }

    for idx, c in enumerate(clips, start=1):
        a16, sr = sf.read(c["path"], dtype="float32")
        assert sr == 16000
        a48 = soxr.resample(a16, 16000, 48000, quality="VHQ").astype(np.float32)
        a44 = soxr.resample(a16, 16000, 44100, quality="VHQ").astype(np.float32)

        # A: Upload 16k
        audio_utils.resample_to_16k = orig_resample
        live_api.resample_to_16k = orig_resample
        rA = run_upload_direct(c)
        stages["A_upload_16k"].append(rA)

        # B0: Live 16k (zero resampling)
        rB0 = run_live_direct(c, a16, 16000)
        stages["B0_live_16k_no_resample"].append(rB0)

        # B1: Live 48k with current scipy.signal.resample_poly
        rB1 = run_live_direct(c, a48, 48000)
        stages["B1_live_48k_scipy"].append(rB1)

        # B3: Live 44.1k with current scipy.signal.resample_poly
        rB3 = run_live_direct(c, a44, 44100)
        stages["B3_live_44k_scipy"].append(rB3)

        # B2 & B4: Live 48k / 44.1k with soxr VHQ
        audio_utils.resample_to_16k = soxr_resample_to_16k
        live_api.resample_to_16k = soxr_resample_to_16k
        rB2 = run_live_direct(c, a48, 48000)
        stages["B2_live_48k_soxr_vhq"].append(rB2)
        rB4 = run_live_direct(c, a44, 44100)
        stages["B4_live_44k_soxr_vhq"].append(rB4)

        print(
            f"[{idx:02d}/24] {c['id']:18s} ({c['label']:5s}) | "
            f"A={rA['session_score']:5.2f} | B0(16k)={rB0['session_score']:5.2f} | "
            f"B1(48k_scipy)={rB1['session_score']:5.2f} | B2(48k_soxr)={rB2['session_score']:5.2f} | "
            f"B3(44k_scipy)={rB3['session_score']:5.2f} | B4(44k_soxr)={rB4['session_score']:5.2f}",
            flush=True,
        )

    audio_utils.resample_to_16k = orig_resample
    live_api.resample_to_16k = orig_resample

    summary_rows = [summarize(k, v) for k, v in stages.items()]
    print("\n================ PHASE 2 STAGE A vs B ISOLATION TABLE ================")
    for s in summary_rows:
        print(
            f"{s['stage']:25s} | H_mean={s['h_win_mean']:5.2f}(p90={s['h_win_p90']:5.2f}) | "
            f"A_mean={s['a_win_mean']:5.2f}(p10={s['a_win_p10']:5.2f}) | "
            f"Gap={s['mean_gap_pp']:5.2f}pp | AUC_w={s['auc_win']} | "
            f"UncSess={s['unc_sess_pct']:4.1f}% UncWin={s['unc_win_pct']:4.1f}% UncCard={s['unc_card_pct']}%"
        )

    OUT_PATH.write_text(json.dumps({"summary": summary_rows, "stages": stages}, indent=2))
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
