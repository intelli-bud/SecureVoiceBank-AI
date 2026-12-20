import logging
import os
import threading
import time
from typing import Any, Optional

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import pipeline

from audio.core import preprocess as shared_preprocess, quality_gate as shared_quality_gate
from models.temporal import (
    CLASSIFICATION_LABELS,
    TemporalVoiceAggregator,
    calibrate_logits,
    get_mode_config,
)
from utils.audio_utils import analyze_audio_quality
from utils.debug_audio import dump_debug_audio_window
from utils.logging_utils import log_diagnostic

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "Speech-Arena-2025/DF_Arena_1B_V_1"

SAMPLE_RATE = 16000

# DF-Arena 1B native input length: 64,600 samples (~4.04 seconds at 16 kHz)
WINDOW_SAMPLES = 64600

# 50% overlapping sliding windows (~2.02 seconds hop)
HOP_SAMPLES = WINDOW_SAMPLES // 2  # 32,300 samples

# Minimum useful audio length for upload short-clip analysis
MIN_AUDIO_SAMPLES = 16000

# Default upload decision threshold (kept as module constant for compatibility;
# VoIP and Live modes use their own calibrated DetectionModeConfig profiles).
AI_THRESHOLD = get_mode_config("upload").ai_threshold / 100.0


# ============================================================
# VOICE DETECTOR
# ============================================================


class VoiceDetector:

    def __init__(self):
        print("Loading SecureVoiceBank voice detector...")

        # ----------------------------------------------------
        # Select device & precision
        # ----------------------------------------------------
        self.use_half = False
        if torch.cuda.is_available():
            self.device = "cuda:0"
            gpu_name = torch.cuda.get_device_name(0)
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
            print(f"Using GPU: {gpu_name} ({total_vram_gb:.2f} GB VRAM)")

            dtype_pref = os.getenv("SVB_MODEL_DTYPE", "auto").strip().lower()
            if dtype_pref == "fp16" or (dtype_pref == "auto" and total_vram_gb < 8.5):
                self.use_half = True
        else:
            self.device = "cpu"
            print("CUDA not available. Using CPU.")

        # ----------------------------------------------------
        # Download / locate model (prefer local cache first)
        # ----------------------------------------------------
        print("Checking DF-Arena 1B model...")

        try:
            self.model_path = snapshot_download(
                repo_id=MODEL_ID,
                local_files_only=True,
            )
        except Exception:
            self.model_path = snapshot_download(repo_id=MODEL_ID)

        print(f"Model path: {self.model_path}")

        # ----------------------------------------------------
        # Load DF-Arena 1B model
        # ----------------------------------------------------
        print("Loading DF-Arena 1B...")

        self.detector = pipeline(
            "antispoofing",
            model=self.model_path,
            trust_remote_code=True,
            device=self.device,
        )

        self.model = self.detector.model
        self.feature_extractor = self.detector.feature_extractor
        self.model.eval()

        if self.use_half and self.device.startswith("cuda"):
            self.model.half()
            torch.cuda.empty_cache()
            print("DF-Arena 1B running in float16 on CUDA (<8.5 GB GPU memory optimization).")

        # Explicitly verify and bind class label indices from model config
        self.spoof_idx, self.bonafide_idx = self._resolve_label_indices()
        self._infer_lock = threading.Lock()

        log_diagnostic(
            "model_initialized",
            model_id=MODEL_ID,
            device=self.device,
            dtype="float16" if self.use_half else "float32",
            spoof_idx=self.spoof_idx,
            bonafide_idx=self.bonafide_idx,
            id2label=getattr(self.model.config, "id2label", {}),
            training_mode=self.model.training,
        )

        # Single warmup pass to initialize CUDA kernels
        if self.device.startswith("cuda"):
            try:
                warmup_audio = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
                self._analyze_window(warmup_audio, temperature=1.0)
                torch.cuda.synchronize()
                print("DF-Arena 1B GPU warmup complete.")
            except Exception as warmup_error:
                print(f"DF-Arena 1B GPU warmup skipped: {warmup_error}")

        print("DF-Arena 1B loaded successfully.")
        print(f"Model device: {self.device}")

    def _resolve_label_indices(self) -> tuple[int, int]:
        """Resolve exact spoof vs bonafide class indices from DF-Arena config."""
        cfg = getattr(self.model, "config", None)
        id2label = getattr(cfg, "id2label", None) or {}
        spoof_idx = None
        bonafide_idx = None
        for idx_key, label_val in id2label.items():
            idx = int(idx_key)
            label_norm = str(label_val).strip().lower()
            if label_norm in ("spoof", "fake", "ai", "synthetic"):
                spoof_idx = idx
            elif label_norm in ("bonafide", "bona_fide", "genuine", "real", "human"):
                bonafide_idx = idx

        if spoof_idx is None or bonafide_idx is None:
            raise RuntimeError(f"Could not verify spoof/bonafide labels in model config: {id2label}")
        if spoof_idx == bonafide_idx:
            raise RuntimeError(f"Invalid duplicate label indices in model config: {id2label}")
        return spoof_idx, bonafide_idx

    # ========================================================
    # ANALYZE ONE WINDOW
    # ========================================================

    def _analyze_window(
        self,
        audio_window: np.ndarray,
        temperature: float = 1.0,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
    ) -> dict[str, Any]:
        """
        Run DF-Arena 1B on a single 1D 16 kHz float32 audio window and return
        verified raw logits, raw softmax probabilities, and temperature-calibrated
        probabilities.
        """
        arr = np.asarray(audio_window, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono audio window, got shape {arr.shape}")
        if len(arr) == 0:
            raise ValueError("Cannot run inference on empty audio window.")
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        if nan_count > 0 or inf_count > 0:
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        t0 = time.perf_counter()
        try:
            with self._infer_lock, torch.inference_mode():
                # AntispoofingFeatureExtractor tiles/truncates to exact 64,600 samples
                extracted = self.feature_extractor(arr)["input_values"]
                if not isinstance(extracted, torch.Tensor):
                    extracted = torch.as_tensor(extracted, dtype=torch.float32)
                model_dtype = torch.float16 if (self.use_half and self.device.startswith("cuda")) else torch.float32
                input_tensor = extracted.to(device=self.device, dtype=model_dtype)
                model_outputs = self.model(input_values=input_tensor)
                logits_tensor = model_outputs["logits"].float()
                if logits_tensor.ndim == 2:
                    logits_vec = logits_tensor[0]
                else:
                    logits_vec = logits_tensor.reshape(-1)
                raw_logits = [float(logits_vec[0].item()), float(logits_vec[1].item())]
        except Exception as infer_error:
            log_diagnostic(
                "inference_error",
                level=logging.ERROR,
                error=str(infer_error),
                num_samples=len(arr),
                dtype=str(arr.dtype),
                device=self.device,
            )
            raise

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        spoof_logit = raw_logits[self.spoof_idx]
        bonafide_logit = raw_logits[self.bonafide_idx]
        raw_ai_prob, cal_ai_prob, logit_diff = calibrate_logits(
            spoof_logit=spoof_logit,
            bonafide_logit=bonafide_logit,
            temperature=temperature,
            platt_a=platt_a,
            platt_b=platt_b,
        )

        peak = float(np.max(np.abs(arr)))
        clipping_pct = float(np.mean(np.abs(arr) >= 0.99) * 100.0)
        id2label_raw = getattr(self.model.config, "id2label", {}) or {}
        label_mapping = {
            "id2label": {str(k): str(v) for k, v in id2label_raw.items()},
            "spoof_idx": int(self.spoof_idx),
            "bonafide_idx": int(self.bonafide_idx),
        }

        return {
            "ai_probability": float(cal_ai_prob),
            "genuine_probability": float(1.0 - cal_ai_prob),
            "raw_ai_probability": float(raw_ai_prob),
            "raw_genuine_probability": float(1.0 - raw_ai_prob),
            "raw_logits": [round(spoof_logit, 4), round(bonafide_logit, 4)],
            "raw_logits_by_index": [round(raw_logits[0], 6), round(raw_logits[1], 6)],
            "logit_diff": round(logit_diff, 4),
            "temperature": float(temperature),
            "platt_a": float(platt_a),
            "platt_b": float(platt_b),
            "inference_ms": inference_ms,
            "amp_min": round(float(np.min(arr)), 5),
            "amp_max": round(float(np.max(arr)), 5),
            "peak": round(peak, 6),
            "clipping_pct": round(clipping_pct, 4),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "rms": round(float(np.sqrt(np.mean(arr * arr))), 6),
            "dtype": str(arr.dtype),
            "model_dtype": "float16" if (self.use_half and self.device.startswith("cuda")) else "float32",
            "label_mapping": label_mapping,
            "num_samples": len(arr),
            "duration_s": round(len(arr) / float(SAMPLE_RATE), 3),
        }

    def analyze_single_window(
        self,
        audio_window: np.ndarray,
        temperature: float = 1.0,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
    ) -> dict[str, Any]:
        """Public wrapper for scoring a single validated 16 kHz mono float32 window."""
        return self._analyze_window(
            audio_window,
            temperature=temperature,
            platt_a=platt_a,
            platt_b=platt_b,
        )

    def detect_provisional_repeat(self, audio):
        """
        Deprecated for live/VoIP collecting states: partial buffers must never
        be scored as detection verdicts. Retained as a safe no-op helper only
        for backward import compatibility.
        """
        return None

    # ========================================================
    # CREATE 50%-OVERLAPPING WINDOWS (NO ZERO-PADDING!)
    # ========================================================

    def _create_windows(
        self,
        audio: np.ndarray,
        hop_samples: int = HOP_SAMPLES,
    ) -> list[dict[str, Any]]:
        audio_length = len(audio)

        if audio_length < MIN_AUDIO_SAMPLES:
            raise ValueError(
                "Audio is too short. At least 1 second of audio is required."
            )

        windows: list[dict[str, Any]] = []

        # Short recording (< 4.04s): use DF-Arena's native tile/repeat padding
        # (NEVER zero-padding, which biases DF-Arena strongly toward spoof).
        if audio_length < WINDOW_SAMPLES:
            num_repeats = (WINDOW_SAMPLES // audio_length) + 1
            tiled = np.tile(audio, num_repeats)[:WINDOW_SAMPLES].astype(np.float32)
            windows.append(
                {
                    "audio": tiled,
                    "start": 0,
                    "end": audio_length,
                    "is_padded": True,
                }
            )
            return windows

        # Overlapping full 64,600-sample windows with 0 padded samples
        hop = max(1, int(hop_samples))
        start = 0
        while start + WINDOW_SAMPLES <= audio_length:
            end = start + WINDOW_SAMPLES
            windows.append(
                {
                    "audio": audio[start:end].astype(np.float32, copy=False),
                    "start": start,
                    "end": end,
                    "is_padded": False,
                }
            )
            start += hop

        # If a meaningful trailing tail (>= 0.5s) remains beyond the last window,
        # align a final full 64,600-sample window to the end of the recording
        # so the tail is analyzed with zero padding!
        last_end = windows[-1]["end"] if windows else 0
        if audio_length - last_end >= SAMPLE_RATE // 2:
            tail_start = audio_length - WINDOW_SAMPLES
            windows.append(
                {
                    "audio": audio[tail_start:audio_length].astype(np.float32, copy=False),
                    "start": tail_start,
                    "end": audio_length,
                    "is_padded": False,
                }
            )

        return windows

    # ========================================================
    # MAIN DETECTION FUNCTION (UPLOAD & BATCH RECORDINGS)
    # ========================================================

    def detect(
        self,
        audio: np.ndarray,
        source_mode: str = "upload",
        audio_quality: Optional[dict[str, Any]] = None,
        debug_tag: Optional[str] = None,
        window_infer_fn: Optional[Any] = None,
    ) -> dict[str, Any]:
        if not isinstance(audio, np.ndarray):
            raise TypeError("Audio must be a NumPy array.")
        if audio.ndim != 1:
            raise ValueError("Audio must be mono (1-dimensional).")

        audio = audio.astype(np.float32, copy=False)
        cfg = get_mode_config(source_mode)
        windows = self._create_windows(audio, hop_samples=cfg.hop_samples)

        aggregator = TemporalVoiceAggregator(cfg)
        window_results: list[dict[str, Any]] = []
        latencies_ms: list[float] = []

        for index, window_data in enumerate(windows, start=1):
            start_seconds = window_data["start"] / float(SAMPLE_RATE)
            end_seconds = window_data["end"] / float(SAMPLE_RATE)
            # Apply the exact same per-window DC cleanup + clip guard as Live/VoIP
            # so Upload, F2, and F3 feed bit-consistent float32 tensors to DF-Arena.
            win_audio = shared_preprocess(
                window_data["audio"],
                SAMPLE_RATE,
                remove_dc=True,
                clip_ceiling=0.98,
            )

            win_quality = shared_quality_gate(
                win_audio,
                SAMPLE_RATE,
                mode=cfg.mode,
                min_speech_ratio=cfg.min_speech_ratio,
                min_rms_dbfs=cfg.min_rms_dbfs,
                min_snr_db=cfg.min_snr_db,
                is_padded=bool(window_data.get("is_padded", False)),
            )
            if audio_quality and "speech_ratio" in audio_quality:
                win_quality["speech_ratio"] = max(
                    win_quality["speech_ratio"],
                    float(audio_quality["speech_ratio"]),
                )

            if window_infer_fn is not None:
                result = window_infer_fn(
                    win_audio,
                    temperature=cfg.temperature,
                    platt_a=cfg.platt_a,
                    platt_b=cfg.platt_b,
                )
            else:
                result = self._analyze_window(
                    win_audio,
                    temperature=cfg.temperature,
                    platt_a=cfg.platt_a,
                    platt_b=cfg.platt_b,
                )
            latencies_ms.append(float(result.get("inference_ms", 0.0)))
            rec = aggregator.add_window(
                raw_logits=result["raw_logits"],
                logit_diff=result["logit_diff"],
                raw_ai_prob=result["raw_ai_probability"],
                calibrated_ai_prob=result["ai_probability"],
                quality=win_quality,
                start_s=start_seconds,
                end_s=end_seconds,
            )

            dump_debug_audio_window(
                flow=cfg.mode,
                window_audio=win_audio,
                sample_rate=SAMPLE_RATE,
                window_index=index,
                infer_result=result,
                vad_speech_ratio=rec.speech_ratio,
                session_id=debug_tag,
                extra={
                    "start_s": round(start_seconds, 3),
                    "end_s": round(end_seconds, 3),
                    "is_padded": win_quality["is_padded"],
                    "window_verdict": rec.window_verdict,
                    "smoothed_ai_pct": rec.smoothed_ai_pct,
                    "estimated_snr_db": rec.estimated_snr_db,
                    "quality_gate_status": win_quality.get("status"),
                    "quality_score": win_quality.get("quality_score"),
                    "quality_flags": win_quality.get("quality_flags", []),
                    "calibration_verified": cfg.calibration_verified,
                },
            )

            window_results.append(
                {
                    "window": index,
                    "start": round(start_seconds, 2),
                    "end": round(end_seconds, 2),
                    "ai_probability": rec.calibrated_ai_pct,
                    "genuine_probability": round(100.0 - rec.calibrated_ai_pct, 2),
                    "raw_ai_probability": rec.raw_ai_pct,
                    "smoothed_ai_probability": rec.smoothed_ai_pct,
                    "raw_logits": rec.raw_logits,
                    "verdict": rec.window_verdict,
                    "classification": CLASSIFICATION_LABELS[rec.window_verdict],
                    "speech_ratio": rec.speech_ratio,
                    "rms_dbfs": rec.rms_dbfs,
                    "estimated_snr_db": rec.estimated_snr_db,
                    "quality_score": rec.quality_score,
                    "latency_ms": result.get("inference_ms"),
                    "is_padded": win_quality["is_padded"],
                }
            )

            log_diagnostic(
                "window_scored",
                mode=cfg.mode,
                window_index=index,
                total_windows=len(windows),
                sample_rate=SAMPLE_RATE,
                channels=1,
                dtype=result["dtype"],
                duration_s=result["duration_s"],
                amp_min=result["amp_min"],
                amp_max=result["amp_max"],
                rms=result["rms"],
                rms_dbfs=rec.rms_dbfs,
                vad_speech_ratio=rec.speech_ratio,
                estimated_snr_db=rec.estimated_snr_db,
                raw_logits=rec.raw_logits,
                raw_ai_pct=rec.raw_ai_pct,
                calibrated_ai_pct=rec.calibrated_ai_pct,
                smoothed_ai_pct=rec.smoothed_ai_pct,
                window_verdict=rec.window_verdict,
                inference_ms=result["inference_ms"],
            )

        summary = aggregator.evaluate(for_final_report=True)
        mean_lat = round(float(np.mean(latencies_ms)), 2) if latencies_ms else None

        log_diagnostic(
            "recording_verdict",
            mode=cfg.mode,
            verdict=summary["verdict"],
            classification=summary["classification"],
            confidence=summary["confidence"],
            smoothed_ai_pct=summary["smoothed_ai_probability"],
            average_ai_pct=summary["average_ai_probability"],
            peak_ai_pct=summary["peak_ai_probability"],
            windows_analyzed=summary["valid_speech_windows"],
            ai_windows=summary["ai_windows"],
            genuine_windows=summary["genuine_windows"],
            uncertain_windows=summary["uncertain_windows"],
            reason=summary["reason"],
        )

        return {
            "verdict": summary["verdict"],
            "classification": summary["classification"],
            "ui_state": summary["ui_state"],
            "reason": summary["reason"],
            "confidence": summary["confidence"],
            "ai_probability": summary["smoothed_ai_probability"],
            "genuine_probability": summary["smoothed_genuine_probability"],
            "window_score": summary["window_score"],
            "smoothed_score": summary["smoothed_ai_probability"],
            "calibrated_probability": summary["calibrated_probability"],
            "calibration_verified": summary["calibration_verified"],
            "average_ai_probability": summary["average_ai_probability"],
            "average_genuine_probability": summary["average_genuine_probability"],
            "maximum_ai_probability": summary["peak_ai_probability"],
            "threshold": round(cfg.ai_threshold, 2),
            "windows_analyzed": len(window_results),
            "valid_window_count": summary["valid_speech_windows"],
            "effective_independent_windows": summary["effective_independent_windows"],
            "ai_windows": summary["ai_windows"],
            "genuine_windows": summary["genuine_windows"],
            "uncertain_windows": summary["uncertain_windows"],
            "latency_ms": mean_lat,
            "audio_quality": audio_quality,
            "window_results": window_results,
            "model": "DF-Arena 1B",
        }
