#!/usr/bin/env python3
"""
STEP 1 gate: prove DF-Arena 1B is loaded and used exactly like the official
reference implementation (Speech-Arena-2025/DF_Arena_1B_V_1).

Memory-frugal (single model copy + mmap'd checkpoint):
  1. AutoModel.from_pretrained(..., output_loading_info=True) -> missing /
     unexpected / mismatched keys reported by transformers.
  2. Every parameter/buffer of the loaded model compared bit-for-bit against
     the raw pytorch_model.bin tensors (torch.load mmap=True).
  3. Official pipeline (AntispoofingPipeline: tile-pad -> model -> softmax)
     vs repo VoiceDetector._analyze_window on identical clips, fp32 then fp16.
  4. id2label, spoof index, softmax vs sigmoid, train/eval mode.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND))
MODEL_ID = "Speech-Arena-2025/DF_Arena_1B_V_1"


def load_clip_16k(path: str) -> np.ndarray:
    from utils.audio_utils import load_audio_with_metadata

    audio, sr, _ = load_audio_with_metadata(path)
    assert sr == 16000
    return audio.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "demo_output" / "verify" / "model_usage.json"))
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoModel, pipeline

    snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out: dict = {"snapshot": snapshot, "device": device, "torch": torch.__version__}

    # ---- 1. transformers loading report ----
    t0 = time.time()
    model, info = AutoModel.from_pretrained(snapshot, trust_remote_code=True, output_loading_info=True)
    out["load_s"] = round(time.time() - t0, 1)
    out["transformers_loading_info"] = {k: [str(x) for x in v] for k, v in info.items()}
    print("TRANSFORMERS LOADING INFO:", json.dumps(out["transformers_loading_info"], indent=1))

    # ---- 2. bit-exact parameter comparison vs raw checkpoint ----
    ckpt = torch.load(os.path.join(snapshot, "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
    msd = model.state_dict()
    renamed = {}
    for k in list(ckpt.keys()):
        if k not in msd:
            for a, b in (("weight_g", "parametrizations.weight.original0"), ("weight_v", "parametrizations.weight.original1")):
                if k.endswith(a) and k.replace(a, b) in msd:
                    renamed[k] = k.replace(a, b)
    not_in_model = [k for k in ckpt if k not in msd and k not in renamed]
    not_in_ckpt = [k for k in msd if k not in ckpt and k not in renamed.values()]
    max_diff, n_diff, diffs = 0.0, 0, []
    for k, v in ckpt.items():
        mk = renamed.get(k, k)
        if mk not in msd:
            continue
        mv = msd[mk]
        if mv.shape != v.shape:
            diffs.append(f"{k}: shape {tuple(v.shape)} vs {tuple(mv.shape)}")
            n_diff += 1
            continue
        d = float((mv.float() - v.float()).abs().max().item()) if v.numel() else 0.0
        if d > 0:
            n_diff += 1
            diffs.append(f"{k}: {d:.3e}")
        max_diff = max(max_diff, d)
    out["param_check"] = {
        "checkpoint_tensors": len(ckpt),
        "model_tensors": len(msd),
        "weight_norm_renamed": renamed,
        "ckpt_keys_not_in_model": not_in_model,
        "model_keys_not_in_ckpt": not_in_ckpt,
        "tensors_differing": n_diff,
        "max_abs_diff": max_diff,
        "first_diffs": diffs[:20],
    }
    print("PARAM CHECK:", json.dumps(out["param_check"], indent=1))
    del ckpt, msd

    out["id2label"] = {str(k): v for k, v in model.config.id2label.items()}
    model.eval()
    out["training_mode_after_eval"] = model.training

    # ---- 3. official pipeline vs repo detector on identical clips ----
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model.to(device)
    official_pipe_cls = get_class_from_dynamic_module(
        "pipeline_antispoofing.AntispoofingPipeline", snapshot
    )
    official = official_pipe_cls(model=model, device=device)

    from models import detector as det_mod

    det = det_mod.VoiceDetector.__new__(det_mod.VoiceDetector)
    # Reuse the SAME loaded model object to avoid a second 4.6 GB copy; replicate __init__ wiring.
    import threading

    det.model = model
    det.feature_extractor = official.feature_extractor
    det.device = device
    det.use_half = False
    det.spoof_idx, det.bonafide_idx = det._resolve_label_indices()
    det._infer_lock = threading.Lock()
    out["repo_spoof_idx"] = det.spoof_idx
    out["repo_bonafide_idx"] = det.bonafide_idx

    clips = []
    for i, p in enumerate(args.clips):
        lab = args.labels[i] if i < len(args.labels) else "unknown"
        a = load_clip_16k(p)
        clips.append((p, lab, a[:64600] if len(a) >= 64600 else a))

    rows = []
    for dtype in (["fp32", "fp16"] if device.startswith("cuda") else ["fp32"]):
        if dtype == "fp16":
            model.half()
            det.use_half = True
        for p, lab, seg in clips:
            if dtype == "fp32":
                with torch.inference_mode():
                    o = official(seg)
                ref_logits = [float(x) for x in o["logits"][0]]
                ref_probs = o["all_scores"]
            else:
                ref_logits, ref_probs = None, None
            r = det.analyze_single_window(seg)
            rows.append({
                "clip": Path(p).name,
                "label": lab,
                "dtype": dtype,
                "official_pipeline_label": o["label"] if dtype == "fp32" else None,
                "official_logits[0=spoof,1=bonafide]": [round(x, 4) for x in ref_logits] if ref_logits else None,
                "official_softmax": {k: round(v, 6) for k, v in ref_probs.items()} if ref_probs else None,
                "repo_raw_logits[spoof,bonafide]": r["raw_logits"],
                "repo_P(spoof)": round(r["raw_ai_probability"], 6),
            })
            print(json.dumps(rows[-1]))
    # fp16 vs fp32 deltas
    by = {}
    for r in rows:
        by.setdefault(r["clip"], {})[r["dtype"]] = r
    deltas = []
    for c, d in by.items():
        if "fp16" in d and "fp32" in d:
            l32 = d["fp32"]["repo_raw_logits[spoof,bonafide]"]
            l16 = d["fp16"]["repo_raw_logits[spoof,bonafide]"]
            o32 = d["fp32"]["official_logits[0=spoof,1=bonafide]"]
            deltas.append({
                "clip": c,
                "repo_fp32_vs_official_max_abs": round(max(abs(a - b) for a, b in zip(l32, o32)), 5),
                "fp16_vs_fp32_max_abs_logit": round(max(abs(a - b) for a, b in zip(l32, l16)), 5),
                "P_spoof_fp32": d["fp32"]["repo_P(spoof)"],
                "P_spoof_fp16": d["fp16"]["repo_P(spoof)"],
            })
    out["clip_logits"] = rows
    out["deltas"] = deltas
    print("DELTAS:", json.dumps(deltas, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
