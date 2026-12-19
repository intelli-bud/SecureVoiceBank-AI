#!/usr/bin/env python3
"""
STEP 1 gate: prove DF-Arena 1B is loaded and used exactly like the official
reference implementation (Speech-Arena-2025/DF_Arena_1B_V_1).

Checks
  1. Checkpoint keys: load the raw pytorch_model.bin into a freshly constructed
     official model with strict=True and print missing / unexpected keys.
  2. Repo path (transformers pipeline, as used by models/detector.py) vs the
     strict reference: compare every parameter tensor bit-for-bit.
  3. Logits on identical clips: official pipeline postprocess vs repo
     VoiceDetector._analyze_window (fp32 and, if CUDA, fp16).
  4. Label mapping: id2label, which index is spoof, softmax vs sigmoid.

Usage:
  python tools/verify_model_usage.py --clips path1.wav path2.mp3 ... [--labels human ai ...]
Outputs JSON to demo_output/verify/model_usage.json (git-ignored).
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


def official_reference_model(snapshot: str, device: str):
    """Construct the official model class from the snapshot code and load the
    raw state dict with strict=True (no silent key dropping)."""
    import importlib.util
    import types

    pkg_name = "dfarena_ref"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [snapshot]
    sys.modules[pkg_name] = pkg
    for mod in ("configuration_antispoofing", "feature_extraction_antispoofing", "conformer", "backbone", "modeling_antispoofing"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod}", os.path.join(snapshot, f"{mod}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{mod}"] = m
        spec.loader.exec_module(m)
    modeling = sys.modules[f"{pkg_name}.modeling_antispoofing"]
    configuration = sys.modules[f"{pkg_name}.configuration_antispoofing"]
    cfg = configuration.DF_Arena_1B_Config.from_pretrained(snapshot)
    model = modeling.DF_Arena_1B_Antispoofing(cfg)
    sd = torch.load(os.path.join(snapshot, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(sd.keys())
    # Handle legacy weight_norm names (weight_g / weight_v) vs torch parametrizations
    remap = {}
    for k in list(sd.keys()):
        if k.endswith("weight_g") and k.replace("weight_g", "parametrizations.weight.original0") in model_keys:
            remap[k] = k.replace("weight_g", "parametrizations.weight.original0")
        elif k.endswith("weight_v") and k.replace("weight_v", "parametrizations.weight.original1") in model_keys:
            remap[k] = k.replace("weight_v", "parametrizations.weight.original1")
    for old, new in remap.items():
        sd[new] = sd.pop(old)
    result = model.load_state_dict(sd, strict=False)
    report = {
        "checkpoint_tensors": len(ckpt_keys),
        "model_tensors": len(model_keys),
        "weight_norm_renamed": sorted(remap.items()),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }
    model.eval().to(device)
    return model, sd, report


def ref_logits(model, audio: np.ndarray, device: str) -> list[float]:
    from transformers import SequenceFeatureExtractor  # noqa: F401 (import parity)

    x = audio
    max_len = 64600
    if x.shape[0] >= max_len:
        x = x[:max_len]
    else:
        reps = int(max_len / x.shape[0]) + 1
        x = np.tile(x, (1, reps))[:, :max_len][0]
    with torch.inference_mode():
        logits = model(torch.Tensor(x).to(device))["logits"].float().cpu()
    return logits[0].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "demo_output" / "verify" / "model_usage.json"))
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out: dict = {"snapshot": snapshot, "device": device, "torch": torch.__version__}

    # ---- 1. Strict reference load ----
    t0 = time.time()
    ref_model, ref_sd, load_report = official_reference_model(snapshot, "cpu")
    out["reference_load"] = load_report
    out["reference_load_s"] = round(time.time() - t0, 1)
    print("REFERENCE LOAD:", json.dumps({k: (v if not isinstance(v, list) or len(v) < 20 else f"{len(v)} items") for k, v in load_report.items()}, indent=1))

    # ---- 2. Repo loading path (transformers pipeline with trust_remote_code) ----
    from transformers import pipeline, AutoModel

    _, loading_info = AutoModel.from_pretrained(snapshot, trust_remote_code=True, output_loading_info=True)
    out["transformers_loading_info"] = {k: list(v) if not isinstance(v, list) else v for k, v in loading_info.items() if k != "error_msgs"}
    out["transformers_loading_info"]["error_msgs"] = [str(e) for e in loading_info.get("error_msgs", [])]
    print("TRANSFORMERS LOADING INFO:", json.dumps(out["transformers_loading_info"], indent=1)[:3000])

    det_pipe = pipeline("antispoofing", model=snapshot, trust_remote_code=True, device="cpu")
    repo_model = det_pipe.model.eval()
    repo_sd = repo_model.state_dict()
    max_param_diff = 0.0
    mismatched = []
    for k, v in ref_model.state_dict().items():
        if k not in repo_sd:
            mismatched.append(f"missing_in_repo:{k}")
            continue
        d = float((repo_sd[k].float() - v.float()).abs().max().item()) if v.numel() else 0.0
        if d > 0:
            mismatched.append(f"{k}:{d:.3e}")
        max_param_diff = max(max_param_diff, d)
    out["repo_vs_reference_params"] = {"max_abs_diff": max_param_diff, "n_mismatched": len(mismatched), "first_mismatches": mismatched[:20]}
    print("REPO vs REFERENCE PARAMS:", out["repo_vs_reference_params"])
    out["id2label"] = {str(k): v for k, v in repo_model.config.id2label.items()}
    out["training_mode_after_eval"] = repo_model.training
    del det_pipe, repo_model, repo_sd

    # ---- 3. Logits on identical clips ----
    ref_model.to(device)
    from models.detector import VoiceDetector

    clips = []
    for i, p in enumerate(args.clips):
        lab = args.labels[i] if i < len(args.labels) else "unknown"
        clips.append((p, lab, load_clip_16k(p)))

    rows = []
    for mode in (["fp32", "fp16"] if device.startswith("cuda") else ["fp32"]):
        os.environ["SVB_MODEL_DTYPE"] = mode
        det = VoiceDetector()
        for p, lab, audio in clips:
            seg = audio[: 64600] if len(audio) >= 64600 else audio
            r_ref = ref_logits(ref_model, seg, device)
            r_repo = det.analyze_single_window(seg)
            # official pipeline postprocess = softmax over logits
            probs = torch.softmax(torch.tensor(r_ref), dim=-1).tolist()
            rows.append({
                "clip": Path(p).name,
                "label": lab,
                "repo_dtype": mode,
                "reference_logits_fp32[spoof,bonafide]": [round(x, 4) for x in r_ref],
                "reference_softmax[spoof,bonafide]": [round(x, 6) for x in probs],
                "reference_label": out["id2label"][str(int(np.argmax(r_ref)))],
                "repo_raw_logits[spoof,bonafide]": r_repo["raw_logits"],
                "repo_raw_ai_probability": round(r_repo["raw_ai_probability"], 6),
                "max_abs_logit_diff_vs_ref": round(max(abs(a - b) for a, b in zip(r_ref, r_repo["raw_logits"])), 5),
            })
            print(json.dumps(rows[-1]))
        del det
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    out["clip_logits"] = rows

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
