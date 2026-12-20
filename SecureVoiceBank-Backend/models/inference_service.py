"""
Singleton bounded-queue DF-Arena 1B Inference Service.

Runs model forward passes on a dedicated worker thread completely off the
FastAPI asyncio event loop, with:
  - Bounded queue backpressure (prevents unbounded latency/memory buildup)
  - Explicit runtime status: READY (CUDA GPU) | DEGRADED (CPU fallback) | UNAVAILABLE
  - Latency telemetry and clean error propagation (failures must NEVER display as genuine)
"""
from __future__ import annotations

import asyncio
from concurrent.futures import Future
import os
import queue
import threading
import time
from typing import Any, Optional

import numpy as np

from models.detector import VoiceDetector
from utils.logging_utils import log_diagnostic


class ModelUnavailableError(RuntimeError):
    """Raised when DF-Arena 1B is unavailable or failed to initialize."""


class InferenceQueueFullError(RuntimeError):
    """Raised when the bounded inference queue is saturated."""


class InferenceService:
    def __init__(self, max_queue_size: Optional[int] = None):
        q_max = max_queue_size or int(os.getenv("SVB_INFERENCE_QUEUE_MAX", "32"))
        self.max_queue_size = max(4, min(256, q_max))
        self._queue: queue.Queue[tuple[np.ndarray, float, float, float, Future]] = queue.Queue(
            maxsize=self.max_queue_size
        )
        self._stop_event = threading.Event()
        self._stats_lock = threading.Lock()
        self._total_inferences = 0
        self._total_latency_ms = 0.0
        self._last_latency_ms: Optional[float] = None
        self._last_error: Optional[str] = None

        self.detector: Optional[VoiceDetector] = None
        self.init_error: Optional[str] = None
        try:
            self.detector = VoiceDetector()
            self.status = "READY" if self.detector.device.startswith("cuda") else "DEGRADED"
        except Exception as err:
            self.init_error = str(err)
            self.status = "UNAVAILABLE"
            self._last_error = str(err)
            log_diagnostic("inference_service_unavailable", error=str(err))

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="svb-dfarena-worker",
            daemon=True,
        )
        self._worker.start()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            audio_window, temperature, platt_a, platt_b, fut = item
            try:
                if self.detector is None:
                    raise ModelUnavailableError(self.init_error or "DF-Arena 1B detector is unavailable.")
                if fut.cancelled():
                    continue
                t0 = time.perf_counter()
                res = self.detector.analyze_single_window(
                    audio_window,
                    temperature=temperature,
                    platt_a=platt_a,
                    platt_b=platt_b,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._stats_lock:
                    self._total_inferences += 1
                    self._total_latency_ms += dt_ms
                    self._last_latency_ms = round(dt_ms, 2)
                if not fut.done():
                    fut.set_result(res)
            except Exception as err:
                with self._stats_lock:
                    self._last_error = str(err)
                if not fut.done():
                    fut.set_exception(err)
            finally:
                self._queue.task_done()

    def submit_sync(
        self,
        audio_window: np.ndarray,
        temperature: float = 1.0,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        if self.detector is None or self.status == "UNAVAILABLE":
            raise ModelUnavailableError(self.init_error or "DF-Arena 1B model unavailable.")
        fut: Future = Future()
        try:
            self._queue.put_nowait(
                (audio_window, float(temperature), float(platt_a), float(platt_b), fut)
            )
        except queue.Full as exc:
            raise InferenceQueueFullError(
                f"Inference queue full ({self.max_queue_size} pending windows)."
            ) from exc
        return fut.result(timeout=timeout_s)

    async def submit_async(
        self,
        audio_window: np.ndarray,
        temperature: float = 1.0,
        platt_a: float = 1.0,
        platt_b: float = 0.0,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        if self.detector is None or self.status == "UNAVAILABLE":
            raise ModelUnavailableError(self.init_error or "DF-Arena 1B model unavailable.")
        fut: Future = Future()
        try:
            self._queue.put_nowait(
                (audio_window, float(temperature), float(platt_a), float(platt_b), fut)
            )
        except queue.Full as exc:
            raise InferenceQueueFullError(
                f"Inference queue full ({self.max_queue_size} pending windows)."
            ) from exc
        wrapped = asyncio.wrap_future(fut)
        return await asyncio.wait_for(wrapped, timeout=timeout_s)

    def get_health(self) -> dict[str, Any]:
        with self._stats_lock:
            mean_ms = (
                round(self._total_latency_ms / self._total_inferences, 2)
                if self._total_inferences > 0
                else None
            )
            last_ms = self._last_latency_ms
            total = self._total_inferences
            last_err = self._last_error

        det = self.detector
        return {
            "model_status": self.status,  # READY | DEGRADED | UNAVAILABLE
            "degraded": self.status != "READY",
            "model_id": "Speech-Arena-2025/DF_Arena_1B_V_1",
            "device": det.device if det else "none",
            "dtype": ("float16" if (det and det.use_half and det.device.startswith("cuda")) else "float32") if det else "none",
            "eval_mode": bool(det and not det.model.training),
            "label_mapping": {
                "spoof_idx": det.spoof_idx if det else None,
                "bonafide_idx": det.bonafide_idx if det else None,
                "id2label": {str(k): str(v) for k, v in (getattr(det.model.config, "id2label", {}) or {}).items()} if det else {},
            },
            "queue_depth": self._queue.qsize(),
            "max_queue_size": self.max_queue_size,
            "total_inferences": total,
            "mean_latency_ms": mean_ms,
            "last_latency_ms": last_ms,
            "init_error": self.init_error,
            "last_error": last_err,
        }
