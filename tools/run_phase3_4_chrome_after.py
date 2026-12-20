#!/usr/bin/env python3
"""
Exact 1-to-1 Phase 2 Loopback AFTER comparison on the exact 20 clips used in
demo_output/eval/phase2_loopback_baseline.json (including the real 2-context
Chrome WebRTC captures D1_webrtc_default & D2_webrtc_128k and Chrome C2_mic_on!).
"""
from __future__ import annotations

import collections
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "SecureVoiceBank-Backend"))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from run_phase3_4_eval import (  # noqa: E402
    opus_roundtrip_48k,
    resample_audio,
    run_upload,
    run_ws_stream,
    summarize_stage,
)

logging.getLogger("securevoicebank.voice_detection").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
CAPTURE_DIR = ROOT / "demo_output" / "eval" / "phase2_captures"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase2_loopback_after_exact20.json"


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    all_val = {c["id"]: c for c in (manifest["splits"]["la_val"] + manifest["splits"]["df21_val"])}

    d1_wavs = sorted((CAPTURE_DIR / "D1_webrtc_default").glob("*.wav"))
    clips = [all_val[p.stem] for p in d1_wavs if p.stem in all_val]
    print(f"Matched exact {len(clips)} Phase-2 loopback clips: {[c['id'] for c in clips]}")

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
        for clip in clips:
            cid = clip["id"]
            a16, sr_orig = sf.read(clip["path"], dtype="float32")
            if sr_orig != 16000:
                a16 = resample_audio(a16, sr_orig, 16000)
            a48 = resample_audio(a16, 16000, 48000)

            stages["A0_upload_orig16k"].append(run_upload(client, a16, 16000, clip))
            stages["A_upload_48k"].append(run_upload(client, a48, 48000, clip))
            stages["B_ws_pcm_48k"].append(run_ws_stream(client, a48, 48000, clip, source="mic"))

            # Real Chrome C2 (browser AEC/NS/AGC ON)
            c2_wav = CAPTURE_DIR / "C2_mic_on" / f"{cid}.wav"
            if c2_wav.exists():
                c2_a, c2_sr = sf.read(str(c2_wav), dtype="float32")
                stages["C2_chrome_mic_on_ws"].append(run_ws_stream(client, c2_a, int(c2_sr), clip, source="mic"))

            # Real 2-context Chrome WebRTC captures (D1 default & D2 128k)
            for tag in ("D1_webrtc_default", "D2_webrtc_128k"):
                wpath = CAPTURE_DIR / tag / f"{cid}.wav"
                if wpath.exists():
                    wa, wsr = sf.read(str(wpath), dtype="float32")
                    stages[f"{tag}_ws"].append(run_ws_stream(client, wa, int(wsr), clip, source="voip"))

            # Opus bitrates & PLC
            for br, tag in [(16000, "E_opus_16k"), (24000, "E_opus_24k"), (48000, "E_opus_48k"), (64000, "E_opus_64k"), (128000, "E_opus_128k")]:
                stages[f"{tag}_ws"].append(run_ws_stream(client, opus_roundtrip_48k(a16, bitrate=br), 48000, clip, source="voip"))

            stages["E_opus_24k_plc2pct_ws"].append(
                run_ws_stream(client, opus_roundtrip_48k(a16, bitrate=24000, loss_pct=2.0, seed=101), 48000, clip, source="voip")
            )
            stages["E_opus_24k_plc5pct_ws_no_stats"].append(
                run_ws_stream(client, opus_roundtrip_48k(a16, bitrate=24000, loss_pct=5.0, seed=202), 48000, clip, source="voip")
            )
            stages["E_opus_24k_plc5pct_ws_stats_gated"].append(
                run_ws_stream(
                    client,
                    opus_roundtrip_48k(a16, bitrate=24000, loss_pct=5.0, seed=202),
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

        summary = {}
        hdr = f"{'Stage':<35} | {'H mean(p90)':<13} | {'A mean(p10)':<13} | {'Gap':>6} | {'AUC':>7} | {'ECE':>6} | {'CardUnc':>7} | {'SessUnc':>7} | {'BalAcc':>6} | {'FPR':>5} | {'FNR':>5}"
        print(hdr)
        print("-" * len(hdr))
        for st_name, rows in stages.items():
            s = summarize_stage(rows)
            summary[st_name] = s
            h_str = f"{s['human_cal_mean']:.1f}({s['human_cal_p90']:.1f})" if s["human_cal_mean"] is not None else "n/a"
            a_str = f"{s['ai_cal_mean']:.1f}({s['ai_cal_p10']:.1f})" if s["ai_cal_mean"] is not None else "n/a"
            gap_s = f"{s['cal_gap_pp']:.1f}" if s["cal_gap_pp"] is not None else "n/a"
            auc_s = f"{s['win_auc']:.4f}" if s["win_auc"] is not None else "n/a"
            ece_s = f"{s['win_ece']:.4f}" if s["win_ece"] is not None else "n/a"
            print(
                f"{st_name:<35} | {h_str:<13} | {a_str:<13} | {gap_s:>6} | {auc_s:>7} | {ece_s:>6} | "
                f"{s['live_card_unc_pct']:>6.1f}% | {s['sess_unc_pct']:>6.1f}% | {s['strict_bal_acc_pct']:>5.1f}% | "
                f"{s['fpr_pct']:>4.1f}% | {s['fnr_pct']:>4.1f}%"
            )
            print(f"   CM: {s['confusion_matrix']}")

        OUT_PATH.write_text(json.dumps({"n_clips": len(clips), "clip_ids": [c["id"] for c in clips], "summary": summary, "details": dict(stages)}, indent=2))
        print(f"\nSaved to {OUT_PATH}")
    finally:
        if client_cm is not None:
            client_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
