"""
Per-window forensic audio diagnostics (DEBUG_AUDIO=true, off by default).

When enabled via DEBUG_AUDIO=1|true|yes|on, dumps for every scored window across
all three flows (upload, live, voip):
  - Raw 16 kHz float32 WAV exactly as passed to DF-Arena 1B (subtype='FLOAT',
    preserving bit-exact float32 tensor values without PCM16 requantization)
  - Accompanying JSON metadata containing sample_rate, length, duration_s, RMS,
    peak, clipping_pct, nan_count, inf_count, vad_speech_pct, model raw logits,
    raw/calibrated probabilities, label mapping, latency_ms, and verdict info.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import soundfile as sf

from utils.logging_utils import log_diagnostic


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEBUG_AUDIO_DIR = PROJECT_ROOT / "demo_output" / "debug_audio"


def is_debug_audio_enabled() -> bool:
    raw = os.getenv("DEBUG_AUDIO")
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_debug_audio_dir() -> Path:
    custom = (os.getenv("DEBUG_AUDIO_DIR") or "").strip()
    if custom:
        return Path(custom)
    return DEFAULT_DEBUG_AUDIO_DIR


def _safe_stem(value: Optional[str], fallback: str = "session") -> str:
    text = (value or fallback).strip()
    cleaned = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text)
    return (cleaned or fallback)[:64]


def _dbfs(val: float) -> float:
    return round(float(20.0 * math.log10(max(float(val), 1e-6))), 3)


def dump_debug_audio_window(
    *,
    flow: str,
    window_audio: np.ndarray,
    sample_rate: int,
    window_index: int,
    infer_result: dict[str, Any],
    vad_speech_ratio: float,
    session_id: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    Dump exact model-input float32 WAV + structured JSON diagnostics when
    DEBUG_AUDIO is enabled. Returns the written metadata dict or None.
    """
    if not is_debug_audio_enabled():
        return None

    try:
        flow_clean = (flow or "unknown").strip().lower()
        out_dir = get_debug_audio_dir() / flow_clean
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_arr = np.asarray(window_audio, dtype=np.float32)
        nan_count = int(infer_result.get("nan_count", int(np.isnan(raw_arr).sum())))
        inf_count = int(infer_result.get("inf_count", int(np.isinf(raw_arr).sum())))
        finite_arr = np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )

        n = int(len(finite_arr))
        rms = float(np.sqrt(np.mean(finite_arr * finite_arr))) if n > 0 else 0.0
        peak = float(np.max(np.abs(finite_arr))) if n > 0 else 0.0
        clipping_pct = float(np.mean(np.abs(finite_arr) >= 0.99) * 100.0) if n > 0 else 0.0

        tag = _safe_stem(session_id, fallback=flow_clean)
        ts_ms = int(time.time() * 1000)
        stem = f"{tag}_w{int(window_index):04d}_{ts_ms}"
        wav_path = out_dir / f"{stem}.wav"
        json_path = out_dir / f"{stem}.json"

        # Float32 IEEE WAV preserves exact tensor samples sent to DF-Arena 1B
        sf.write(str(wav_path), finite_arr, int(sample_rate), subtype="FLOAT")

        raw_logits_by_index = infer_result.get("raw_logits_by_index")
        raw_logits_named = infer_result.get("raw_logits")
        label_mapping = infer_result.get("label_mapping", {})

        meta: dict[str, Any] = {
            "flow": flow_clean,
            "session_id": session_id,
            "window_index": int(window_index),
            "timestamp_ms": ts_ms,
            "wav_path": str(wav_path),
            "sample_rate": int(sample_rate),
            "length_samples": n,
            "duration_s": round(n / float(max(1, int(sample_rate))), 6),
            "dtype": str(raw_arr.dtype),
            "model_dtype": infer_result.get("model_dtype"),
            "rms": round(rms, 6),
            "rms_dbfs": _dbfs(rms),
            "peak": round(peak, 6),
            "peak_dbfs": _dbfs(peak),
            "clipping_pct": round(clipping_pct, 4),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "vad_speech_pct": round(float(vad_speech_ratio) * 100.0, 2),
            "model_raw_logits": {
                "by_index": raw_logits_by_index,
                "spoof_bonafide": raw_logits_named,
                "logit_diff_spoof_minus_bonafide": infer_result.get("logit_diff"),
            },
            "probabilities": {
                "raw_spoof": infer_result.get("raw_ai_probability"),
                "raw_bonafide": infer_result.get("raw_genuine_probability"),
                "calibrated_spoof": infer_result.get("ai_probability"),
                "calibrated_bonafide": infer_result.get("genuine_probability"),
                "temperature": infer_result.get("temperature"),
                "platt_a": infer_result.get("platt_a"),
                "platt_b": infer_result.get("platt_b"),
                "calibration_verified": (extra or {}).get("calibration_verified"),
            },
            "quality_gate": {
                "status": (extra or {}).get("quality_gate_status"),
                "flags": (extra or {}).get("quality_flags"),
                "quality_score": (extra or {}).get("quality_score"),
            },
            "label_mapping": label_mapping,
            "latency_ms": infer_result.get("inference_ms"),
        }
        if extra:
            meta["extra"] = extra

        json_path.write_text(json.dumps(meta, indent=2, default=str))

        log_diagnostic(
            "debug_audio_window",
            flow=flow_clean,
            session_id=session_id,
            window_index=int(window_index),
            wav_path=str(wav_path),
            sample_rate=int(sample_rate),
            length_samples=n,
            rms=meta["rms"],
            peak=meta["peak"],
            clipping_pct=meta["clipping_pct"],
            nan_count=nan_count,
            vad_speech_pct=meta["vad_speech_pct"],
            raw_logits=raw_logits_by_index,
            raw_spoof_prob=meta["probabilities"]["raw_spoof"],
            calibrated_spoof_prob=meta["probabilities"]["calibrated_spoof"],
            latency_ms=meta["latency_ms"],
        )
        return meta
    except Exception as err:
        log_diagnostic("debug_audio_dump_error", level=logging.WARNING, flow=flow, error=str(err))
        return None
