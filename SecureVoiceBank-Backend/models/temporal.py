"""
Temporal voice authenticity decision engine, validation-fitted per-condition
Platt calibration, quality-weighted smoothing, hysteresis, overlap-aware
evidence tracking, and fast human->AI switch detection for SecureVoiceBank.

Calibration parameters were fitted strictly via speaker-grouped 5-fold CV on
validation splits (la_val + df21_val, ZERO test clips) in tools/fit_calibration_val.py:
  - upload: Platt (a=1.8003, b=-1.5745) | OOF ECE 0.0387 -> 0.0088, NLL 0.0552 -> 0.0252
  - live  : Platt (a=1.5028, b=-2.2052) | OOF ECE 0.0505 -> 0.0128, NLL 0.0836 -> 0.0377
  - voip  : Platt (a=1.5076, b=-2.4648) | OOF ECE 0.0624 -> 0.0097, NLL 0.1010 -> 0.0394
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Any, Optional

import numpy as np


CLASSIFICATION_LABELS = {
    "GENUINE": "GENUINE VOICE",
    "AI": "AI / SYNTHETIC VOICE DETECTED",
    "UNCERTAIN": "UNCERTAIN",
}

UI_STATE_LABELS = {
    "GENUINE": "GENUINE VOICE",
    "AI": "AI / SYNTHETIC VOICE DETECTED",
    "UNCERTAIN": "UNCERTAIN",
    "COLLECTING": "COLLECTING SPEECH",
    "LOW_QUALITY": "LOW AUDIO QUALITY",
    "NO_SPEECH": "NO SPEECH DETECTED",
    "UNAVAILABLE": "MODEL UNAVAILABLE",
}


def _env_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, min(max_val, float(raw.strip())))
    except ValueError:
        return default


def _env_int(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, min(max_val, int(raw.strip())))
    except ValueError:
        return default


@dataclass(frozen=True)
class DetectionModeConfig:
    mode: str  # "voip" | "live" | "upload"
    window_samples: int = 64600  # 4.0375 s at 16 kHz (DF-Arena 1B native length)
    hop_samples: int = 16000  # 1.00 s hop for fast ~1s live updates
    min_speech_ratio: float = 0.35
    smoothing_n: int = 5
    ema_alpha: float = 0.45
    ai_threshold: float = 60.0  # Enter-AI smoothed calibrated %
    ai_exit_threshold: float = 50.0  # Hysteresis exit-AI %
    window_ai_threshold: float = 60.0  # Per-window AI % cutoff
    genuine_max_threshold: float = 35.0  # Enter-GENUINE smoothed calibrated %
    genuine_exit_threshold: float = 45.0  # Hysteresis exit-GENUINE %
    min_consecutive_ai: int = 2  # Consecutive AI windows required (2x @ 1s hop = 5s span)
    ai_majority_ratio: float = 0.50  # Share of recent N windows that are AI
    fast_switch_threshold: float = 82.0  # Fast human->AI switch floor (2 consecutive clean AI wins)
    temperature: float = 1.0  # Optional legacy temperature override (1.0 when Platt active)
    platt_a: float = 1.0
    platt_b: float = 0.0
    calibration_verified: bool = False
    min_snr_db: float = 6.0
    min_rms_dbfs: float = -52.0
    max_zero_fraction: float = 0.35
    allow_single_window_ai: bool = False


def get_mode_config(source_mode: str = "voip") -> DetectionModeConfig:
    """
    Return the validation-fitted calibration & temporal decision configuration for
    a pipeline mode ('voip', 'live'/'mic', or 'upload'), overridable via env vars.
    """
    mode = (source_mode or "voip").strip().lower()
    if mode == "mic":
        mode = "live"
    if mode not in ("voip", "live", "upload"):
        mode = "voip"

    use_platt = os.getenv("SVB_USE_PLATT_CALIBRATION", "true").strip().lower() in ("1", "true", "yes", "on")

    if mode == "voip":
        ai_th = _env_float("SVB_VOIP_AI_THRESHOLD", 65.0, 45.0, 99.0)
        win_ai_th = _env_float("SVB_VOIP_WINDOW_AI_THRESHOLD", min(65.0, ai_th), 45.0, 99.0)
        gen_max = _env_float("SVB_VOIP_GENUINE_MAX", 35.0, 10.0, min(60.0, win_ai_th - 5.0))
        platt_a = _env_float("SVB_VOIP_PLATT_A", 1.5076 if use_platt else 1.0, 0.2, 5.0)
        platt_b = _env_float("SVB_VOIP_PLATT_B", -2.4648 if use_platt else 0.0, -5.0, 5.0)
        return DetectionModeConfig(
            mode="voip",
            window_samples=64600,
            hop_samples=_env_int("SVB_VOIP_HOP_SAMPLES", 16000, 8000, 32300),
            min_speech_ratio=_env_float("SVB_VOIP_MIN_SPEECH_RATIO", 0.35, 0.15, 0.90),
            smoothing_n=_env_int("SVB_VOIP_SMOOTHING_N", 5, 3, 15),
            ema_alpha=_env_float("SVB_VOIP_EMA_ALPHA", 0.42, 0.10, 0.85),
            ai_threshold=ai_th,
            ai_exit_threshold=max(gen_max + 5.0, ai_th - 10.0),
            window_ai_threshold=win_ai_th,
            genuine_max_threshold=gen_max,
            genuine_exit_threshold=min(ai_th - 5.0, gen_max + 10.0),
            min_consecutive_ai=_env_int("SVB_VOIP_MIN_CONSECUTIVE_AI", 2, 1, 10),
            ai_majority_ratio=_env_float("SVB_VOIP_AI_MAJORITY_RATIO", 0.50, 0.40, 1.0),
            fast_switch_threshold=_env_float("SVB_VOIP_FAST_SWITCH_THRESHOLD", 82.0, 60.0, 99.0),
            temperature=_env_float("SVB_VOIP_TEMPERATURE", 1.0, 0.25, 4.0),
            platt_a=platt_a,
            platt_b=platt_b,
            calibration_verified=use_platt,
            min_snr_db=_env_float("SVB_VOIP_MIN_SNR_DB", 6.0, 0.0, 20.0),
            allow_single_window_ai=False,
        )

    if mode == "live":
        ai_th = _env_float("SVB_LIVE_AI_THRESHOLD", _env_float("SVB_UNCERTAIN_HIGH", 60.0, 45.0, 98.0), 45.0, 98.0)
        gen_max = _env_float("SVB_LIVE_GENUINE_MAX", _env_float("SVB_UNCERTAIN_LOW", 35.0, 10.0, 60.0), 10.0, min(60.0, ai_th - 5.0))
        win_ai_th = _env_float("SVB_LIVE_WINDOW_AI_THRESHOLD", min(60.0, ai_th), 45.0, 98.0)
        platt_a = _env_float("SVB_LIVE_PLATT_A", 1.5028 if use_platt else 1.0, 0.2, 5.0)
        platt_b = _env_float("SVB_LIVE_PLATT_B", -2.2052 if use_platt else 0.0, -5.0, 5.0)
        return DetectionModeConfig(
            mode="live",
            window_samples=64600,
            hop_samples=_env_int("SVB_LIVE_HOP_SAMPLES", 16000, 8000, 32300),
            min_speech_ratio=_env_float("SVB_MIN_SPEECH_FRACTION", 0.35, 0.15, 0.90),
            smoothing_n=_env_int("SVB_VERDICT_SMOOTHING_N", 5, 1, 15),
            ema_alpha=_env_float("SVB_LIVE_EMA_ALPHA", 0.45, 0.10, 0.85),
            ai_threshold=ai_th,
            ai_exit_threshold=max(gen_max + 5.0, ai_th - 10.0),
            window_ai_threshold=win_ai_th,
            genuine_max_threshold=gen_max,
            genuine_exit_threshold=min(ai_th - 5.0, gen_max + 10.0),
            min_consecutive_ai=_env_int("SVB_LIVE_MIN_CONSECUTIVE_AI", 2, 1, 8),
            ai_majority_ratio=_env_float("SVB_LIVE_AI_MAJORITY_RATIO", 0.50, 0.40, 1.0),
            fast_switch_threshold=_env_float("SVB_LIVE_FAST_SWITCH_THRESHOLD", 80.0, 60.0, 99.0),
            temperature=_env_float("SVB_LIVE_TEMPERATURE", 1.0, 0.25, 4.0),
            platt_a=platt_a,
            platt_b=platt_b,
            calibration_verified=use_platt,
            min_snr_db=_env_float("SVB_LIVE_MIN_SNR_DB", 5.0, 0.0, 20.0),
            allow_single_window_ai=False,
        )

    # Upload mode (file analysis — F1 non-regression + verified Platt calibration)
    ai_th = _env_float("SVB_UPLOAD_AI_THRESHOLD", 58.0, 40.0, 95.0)
    gen_max = _env_float("SVB_UPLOAD_GENUINE_MAX", 35.0, 10.0, min(55.0, ai_th - 5.0))
    platt_a = _env_float("SVB_UPLOAD_PLATT_A", 1.8003 if use_platt else 1.0, 0.2, 5.0)
    platt_b = _env_float("SVB_UPLOAD_PLATT_B", -1.5745 if use_platt else 0.0, -5.0, 5.0)
    return DetectionModeConfig(
        mode="upload",
        window_samples=64600,
        hop_samples=32300,
        min_speech_ratio=0.25,
        smoothing_n=5,
        ema_alpha=0.50,
        ai_threshold=ai_th,
        ai_exit_threshold=max(gen_max + 5.0, ai_th - 8.0),
        window_ai_threshold=ai_th,
        genuine_max_threshold=gen_max,
        genuine_exit_threshold=min(ai_th - 5.0, gen_max + 8.0),
        min_consecutive_ai=2,
        ai_majority_ratio=0.50,
        fast_switch_threshold=80.0,
        temperature=_env_float("SVB_UPLOAD_TEMPERATURE", 1.0, 0.25, 4.0),
        platt_a=platt_a,
        platt_b=platt_b,
        calibration_verified=use_platt,
        min_snr_db=4.0,
        allow_single_window_ai=True,
    )


def calibrate_logits(
    spoof_logit: float,
    bonafide_logit: float,
    temperature: float = 1.0,
    platt_a: float = 1.0,
    platt_b: float = 0.0,
) -> tuple[float, float, float]:
    """
    Compute exact raw 2-class softmax spoof probability and per-condition
    calibrated spoof probability from DF-Arena 1B raw class logits:
      - raw_prob = sigmoid(spoof_logit - bonafide_logit) == softmax([spoof, bonafide])[0]
      - cal_prob = sigmoid((platt_a * logit_diff + platt_b) / temperature)

    Returns: (raw_ai_prob, calibrated_ai_prob, logit_diff) in [0, 1].
    """
    logit_diff = float(spoof_logit) - float(bonafide_logit)
    clamped_raw = max(-30.0, min(30.0, logit_diff))
    raw_prob = 1.0 / (1.0 + math.exp(-clamped_raw))

    t = max(0.25, float(temperature))
    cal_z = (float(platt_a) * logit_diff + float(platt_b)) / t
    clamped_cal = max(-30.0, min(30.0, cal_z))
    cal_prob = 1.0 / (1.0 + math.exp(-clamped_cal))
    return raw_prob, cal_prob, logit_diff


def check_window_eligibility(
    quality: dict[str, Any],
    cfg: DetectionModeConfig,
) -> tuple[bool, Optional[str]]:
    """
    Determine whether an audio window passes the unified quality gate.
    Returns (is_eligible, rejection_reason).
    """
    if "eligible" in quality:
        if not quality["eligible"]:
            return False, quality.get("reason") or quality.get("status") or "ineligible"
        return True, None

    dur = float(quality.get("duration_s", 0.0))
    speech_ratio = float(quality.get("speech_ratio", 0.0))
    rms_dbfs = float(quality.get("rms_dbfs", -120.0))
    zero_fraction = float(quality.get("zero_fraction", 1.0))

    if cfg.mode in ("voip", "live") and dur < 3.95:
        return False, f"window_too_short ({dur:.2f}s < 4.00s)"

    if rms_dbfs < cfg.min_rms_dbfs:
        return False, f"silence_or_ultra_low_energy (rms={rms_dbfs:.1f} dBFS)"

    if zero_fraction > cfg.max_zero_fraction:
        return False, f"excessive_zero_dropout (zero_fraction={zero_fraction:.2f})"

    if speech_ratio < cfg.min_speech_ratio:
        return False, f"insufficient_speech_ratio ({speech_ratio:.2f} < {cfg.min_speech_ratio:.2f})"

    return True, None


def classify_window_state(
    calibrated_ai_pct: float,
    quality: dict[str, Any],
    cfg: DetectionModeConfig,
) -> tuple[str, str]:
    """
    Classify a single valid speech window into GENUINE, AI, or UNCERTAIN.
    Never treats degraded/noisy/compressed audio as automatic spoof evidence.
    """
    snr_db = float(quality.get("estimated_snr_db", 40.0))
    snr_reliable = bool(quality.get("snr_reliable", True))
    noise_floor = float(quality.get("noise_floor_rms", 0.0))
    clipping = float(quality.get("clipping_ratio", 0.0))
    plc_ratio = float(quality.get("webrtc_concealed_ratio", 0.0))
    plc_lost_delta = int(quality.get("webrtc_packets_lost_delta", 0))
    severe_degradation = (
        (snr_reliable and snr_db < cfg.min_snr_db and noise_floor >= 5e-4)
        or clipping > 0.03
        or plc_ratio >= 0.03
        or plc_lost_delta >= 4
        or bool(quality.get("is_padded", False))
    )

    if severe_degradation and calibrated_ai_pct < 96.0:
        if calibrated_ai_pct <= cfg.genuine_max_threshold:
            return "GENUINE", "genuine_despite_degradation"
        return "UNCERTAIN", "degraded_audio_quality"

    if calibrated_ai_pct >= cfg.window_ai_threshold:
        return "AI", "window_exceeds_ai_threshold"

    if calibrated_ai_pct <= cfg.genuine_max_threshold:
        return "GENUINE", "window_below_genuine_threshold"

    return "UNCERTAIN", "borderline_window_score"


def _quality_weighted_score(records: list[ScoredWindowRecord], use_recency: bool = False) -> float:
    """
    Compute quality-weighted trimmed/blended score across scored windows so noisy
    or degraded windows have reduced weight while clean speech dominates.
    """
    if not records:
        return 0.0
    if len(records) == 1:
        return float(records[0].calibrated_ai_pct)

    scores = np.array([r.calibrated_ai_pct for r in records], dtype=np.float64)
    weights = np.array([max(0.15, float(r.quality_score)) for r in records], dtype=np.float64)
    if use_recency and len(records) >= 2:
        recency = np.linspace(0.65, 1.0, len(records), dtype=np.float64)
        weights = weights * recency

    # Weighted median is both outlier-resistant AND quality-aware!
    order = np.argsort(scores)
    s_sorted = scores[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(idx, len(s_sorted) - 1)
    w_median = float(s_sorted[idx])
    w_mean = float(np.sum(weights * scores) / np.sum(weights))
    # 70% quality-weighted median + 30% quality-weighted mean resists single spikes
    # while remaining responsive to real speaker transitions.
    return round(0.70 * w_median + 0.30 * w_mean, 2)


@dataclass
class ScoredWindowRecord:
    window_index: int
    start_s: float
    end_s: float
    duration_s: float
    raw_logits: list[float]
    logit_diff: float
    raw_ai_pct: float
    calibrated_ai_pct: float
    smoothed_ai_pct: float
    ema_ai_pct: float
    window_verdict: str  # "GENUINE" | "AI" | "UNCERTAIN"
    window_reason: str
    speech_ratio: float
    rms_dbfs: float
    estimated_snr_db: float
    degraded_quality: bool
    quality_score: float
    quality_flags: list[str]
    timestamp: float


class TemporalVoiceAggregator:
    """
    Session-level decision engine separating:
      (1) per-window calibrated score
      (2) quality-weighted smoothed live score with hysteresis & fast human->AI switch
      (3) authoritative session verdict with overlap-aware effective evidence tracking.
    """

    def __init__(self, cfg: DetectionModeConfig):
        self.cfg = cfg
        self.windows: list[ScoredWindowRecord] = []
        self.rejected_windows: int = 0
        self.rejected_reasons: dict[str, int] = {}
        self.collecting_chunks: int = 0
        self.silence_chunks: int = 0
        self._ema_ai_pct: Optional[float] = None
        self._last_live_verdict: str = "UNCERTAIN"
        self._sustained_ai_block_detected: bool = False
        self._sustained_ai_block_smoothed_pct: float = 0.0

    def record_rejected(self, reason: str) -> None:
        self.rejected_windows += 1
        key = (reason or "rejected").split(" ")[0]
        self.rejected_reasons[key] = self.rejected_reasons.get(key, 0) + 1

    def record_collecting(self) -> None:
        self.collecting_chunks += 1

    def record_silence(self) -> None:
        self.silence_chunks += 1

    def effective_independent_windows(self, count: Optional[int] = None) -> float:
        """
        Account for overlapping windows so overlapping hops are NEVER treated as
        independent evidence:
          N_eff = 1 + (K - 1) * min(1.0, hop_samples / window_samples)
        """
        k = len(self.windows) if count is None else int(count)
        if k <= 0:
            return 0.0
        step_frac = min(1.0, float(self.cfg.hop_samples) / float(max(1, self.cfg.window_samples)))
        return round(1.0 + (k - 1) * step_frac, 3)

    def add_window(
        self,
        raw_logits: list[float],
        logit_diff: float,
        raw_ai_prob: float,
        calibrated_ai_prob: float,
        quality: dict[str, Any],
        start_s: float = 0.0,
        end_s: float = 4.04,
    ) -> ScoredWindowRecord:
        cal_pct = round(max(0.0, min(100.0, float(calibrated_ai_prob) * 100.0)), 2)
        raw_pct = round(max(0.0, min(100.0, float(raw_ai_prob) * 100.0)), 2)
        win_verdict, win_reason = classify_window_state(cal_pct, quality, self.cfg)
        q_score = round(float(quality.get("quality_score", 1.0)), 4)

        # Quality-weighted EMA
        if self._ema_ai_pct is None:
            self._ema_ai_pct = cal_pct
        else:
            eff_alpha = max(0.10, min(0.85, self.cfg.ema_alpha * max(0.35, q_score)))
            self._ema_ai_pct = eff_alpha * cal_pct + (1.0 - eff_alpha) * self._ema_ai_pct
        ema_pct = round(float(self._ema_ai_pct), 2)

        temp_rec = ScoredWindowRecord(
            window_index=len(self.windows) + 1,
            start_s=round(float(start_s), 2),
            end_s=round(float(end_s), 2),
            duration_s=round(float(quality.get("duration_s", end_s - start_s)), 2),
            raw_logits=[round(float(v), 4) for v in raw_logits],
            logit_diff=round(float(logit_diff), 4),
            raw_ai_pct=raw_pct,
            calibrated_ai_pct=cal_pct,
            smoothed_ai_pct=cal_pct,
            ema_ai_pct=ema_pct,
            window_verdict=win_verdict,
            window_reason=win_reason,
            speech_ratio=round(float(quality.get("speech_ratio", 1.0)), 4),
            rms_dbfs=round(float(quality.get("rms_dbfs", -20.0)), 2),
            estimated_snr_db=round(float(quality.get("estimated_snr_db", 25.0)), 2),
            degraded_quality=bool(quality.get("degraded_quality", False)),
            quality_score=q_score,
            quality_flags=list(quality.get("quality_flags", [])),
            timestamp=time.time(),
        )

        n = max(1, int(self.cfg.smoothing_n))
        recent_with_cur = self.windows[-(n - 1) :] + [temp_rec] if n > 1 else [temp_rec]
        smoothed_pct = _quality_weighted_score(recent_with_cur, use_recency=(self.cfg.mode != "upload"))
        temp_rec.smoothed_ai_pct = smoothed_pct
        self.windows.append(temp_rec)

        # Track sustained multi-window AI blocks (for mixed human + AI calls)
        recent_recs = self.windows[-n:]
        trailing_consec = self._trailing_consecutive_ai()
        recent_ai_count = sum(1 for w in recent_recs if w.window_verdict == "AI")
        recent_ai_ratio = recent_ai_count / float(len(recent_recs))
        last_two = self.windows[-2:] if len(self.windows) >= 2 else []
        fast_switch_block = (
            len(last_two) == 2
            and all(
                w.window_verdict == "AI"
                and w.calibrated_ai_pct >= self.cfg.fast_switch_threshold
                and not w.degraded_quality
                for w in last_two
            )
        )
        block_ai_floor = max(self.cfg.ai_threshold, 70.0) if self.cfg.mode == "upload" else self.cfg.ai_threshold
        if (
            (
                trailing_consec >= self.cfg.min_consecutive_ai
                and recent_ai_ratio >= self.cfg.ai_majority_ratio
                and smoothed_pct >= block_ai_floor
            )
            or fast_switch_block
        ):
            self._sustained_ai_block_detected = True
            block_score = (
                float(np.mean([w.calibrated_ai_pct for w in last_two]))
                if fast_switch_block
                else smoothed_pct
            )
            self._sustained_ai_block_smoothed_pct = max(
                self._sustained_ai_block_smoothed_pct, round(block_score, 2)
            )

        return temp_rec

    def _trailing_consecutive_ai(self) -> int:
        streak = 0
        for w in reversed(self.windows):
            if w.window_verdict == "AI":
                streak += 1
            else:
                break
        return streak

    def _trailing_consecutive_genuine(self) -> int:
        streak = 0
        for w in reversed(self.windows):
            if w.window_verdict == "GENUINE":
                streak += 1
            else:
                break
        return streak

    def _max_consecutive_ai(self) -> int:
        best = 0
        cur = 0
        for w in self.windows:
            if w.window_verdict == "AI":
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    def evaluate(self, for_final_report: bool = False) -> dict[str, Any]:
        """
        Compute authoritative live or final session verdict, keeping:
          - window_score (latest single window)
          - smoothed_score (quality-weighted smoothed score)
          - session_verdict (final or hysteresis-stabilized live decision)
        clearly separated and consistent.
        """
        total_valid = len(self.windows)
        if total_valid == 0:
            return {
                "verdict": "UNCERTAIN",
                "classification": CLASSIFICATION_LABELS["UNCERTAIN"],
                "ui_state": UI_STATE_LABELS["UNCERTAIN"],
                "reason": "No valid speech windows analyzed yet.",
                "mode": self.cfg.mode,
                "calibration_verified": self.cfg.calibration_verified,
                "window_score": None,
                "smoothed_ai_probability": 0.0,
                "smoothed_genuine_probability": 0.0,
                "calibrated_probability": None,
                "ema_ai_probability": 0.0,
                "average_ai_probability": 0.0,
                "average_genuine_probability": 0.0,
                "average_confidence": 0.0,
                "confidence": 0.0,
                "peak_ai_probability": 0.0,
                "valid_speech_windows": 0,
                "effective_independent_windows": 0.0,
                "ai_windows": 0,
                "genuine_windows": 0,
                "uncertain_windows": 0,
                "rejected_windows": self.rejected_windows,
                "rejected_reasons": dict(self.rejected_reasons),
                "collecting_chunks": self.collecting_chunks,
                "silence_chunks": self.silence_chunks,
                "smoothing_window_n": self.cfg.smoothing_n,
                "windows_in_median": 0,
                "recent_ai_ratio": 0.0,
                "trailing_consecutive_ai": 0,
                "max_consecutive_ai": 0,
                "mixed_speech_detected": False,
                "ai_threshold": self.cfg.ai_threshold,
                "window_ai_threshold": self.cfg.window_ai_threshold,
                "genuine_max_threshold": self.cfg.genuine_max_threshold,
                "uncertain_low": self.cfg.genuine_max_threshold,
                "uncertain_high": self.cfg.ai_threshold,
            }

        n = max(1, int(self.cfg.smoothing_n))
        recent = self.windows[-n:]
        latest = self.windows[-1]
        n_eff = self.effective_independent_windows(total_valid)

        ai_windows = sum(1 for w in self.windows if w.window_verdict == "AI")
        genuine_windows = sum(1 for w in self.windows if w.window_verdict == "GENUINE")
        uncertain_windows = sum(1 for w in self.windows if w.window_verdict == "UNCERTAIN")

        recent_ai_count = sum(1 for w in recent if w.window_verdict == "AI")
        recent_ai_ratio = recent_ai_count / float(len(recent))
        trailing_consec = self._trailing_consecutive_ai()
        trailing_gen = self._trailing_consecutive_genuine()
        max_consec = self._max_consecutive_ai()

        latest_smoothed_ai = _quality_weighted_score(recent, use_recency=(self.cfg.mode != "upload"))
        latest_ema_ai = latest.ema_ai_pct
        avg_smoothed_ai = round(float(np.mean([w.smoothed_ai_pct for w in self.windows])), 2)
        avg_smoothed_genuine = round(100.0 - avg_smoothed_ai, 2)
        peak_ai = round(float(max(w.calibrated_ai_pct for w in self.windows)), 2)

        if for_final_report:
            decision_ai_pct = _quality_weighted_score(self.windows, use_recency=False)
        else:
            decision_ai_pct = latest_smoothed_ai

        # =====================================================================
        # DECISION LOGIC WITH HYSTERESIS + FAST HUMAN->AI SWITCH DETECTION
        # =====================================================================
        mixed_speech_detected = False

        # Fast human->AI transition: 2 consecutive high-quality windows >= fast_switch_threshold
        # immediately alert even if prior windows in the rolling median were genuine human!
        last_two = self.windows[-2:] if len(self.windows) >= 2 else []
        fast_switch_ai = (
            len(last_two) == 2
            and all(
                w.window_verdict == "AI"
                and w.calibrated_ai_pct >= self.cfg.fast_switch_threshold
                and not w.degraded_quality
                for w in last_two
            )
        )

        # Hysteresis thresholds for live mode (prevents jitter across decision boundary)
        enter_ai_th = self.cfg.ai_threshold
        hold_ai_th = self.cfg.ai_exit_threshold if (not for_final_report and self._last_live_verdict == "AI") else enter_ai_th
        enter_gen_th = self.cfg.genuine_max_threshold
        hold_gen_th = self.cfg.genuine_exit_threshold if (not for_final_report and self._last_live_verdict == "GENUINE") else enter_gen_th

        # Condition A: Sustained rolling AI (multi-window confirmation + hysteresis)
        rolling_ai_confirmed = (
            decision_ai_pct >= hold_ai_th
            and recent_ai_ratio >= self.cfg.ai_majority_ratio
            and (
                trailing_consec >= self.cfg.min_consecutive_ai
                or (for_final_report and max_consec >= self.cfg.min_consecutive_ai)
                or (not for_final_report and self._last_live_verdict == "AI" and trailing_gen < 2)
            )
        )

        # Condition B: Fast human->AI transition OR sustained mixed-speech AI block
        mixed_ai_confirmed = (
            fast_switch_ai
            or (
                self._sustained_ai_block_detected
                and max_consec >= self.cfg.min_consecutive_ai
                and (for_final_report or trailing_consec >= self.cfg.min_consecutive_ai)
            )
        )

        # Condition C: Short clean clip / single-window overwhelming AI confirmation
        # On short streams that only yield 1 clean valid window (never in multi-window calls
        # with genuine windows, so isolated 1-window glitches in genuine calls are strictly rejected!)
        short_clean_ai = (
            total_valid == 1
            and not latest.degraded_quality
            and latest.quality_score >= 0.70
            and (
                (self.cfg.allow_single_window_ai and decision_ai_pct >= self.cfg.ai_threshold)
                or (decision_ai_pct >= 92.0)  # Validation human p99 < 70% after Platt!
            )
        )

        if fast_switch_ai and decision_ai_pct < enter_ai_th:
            verdict = "AI"
            mixed_speech_detected = genuine_windows > 0
            effective_ai_pct = round(float(np.mean([w.calibrated_ai_pct for w in last_two])), 2)
            reason = (
                f"Fast human->AI transition detected: 2 consecutive high-confidence AI windows "
                f"(mean {effective_ai_pct:.1f}% >= {self.cfg.fast_switch_threshold:.0f}%)."
            )
        elif rolling_ai_confirmed:
            verdict = "AI"
            mixed_speech_detected = genuine_windows > 0
            effective_ai_pct = decision_ai_pct
            reason = (
                f"Sustained synthetic voice evidence: quality-weighted AI {decision_ai_pct:.1f}% "
                f"(>= {hold_ai_th:.0f}%), {recent_ai_count}/{len(recent)} recent AI windows, "
                f"{max(trailing_consec, max_consec)} consecutive AI windows (N_eff={n_eff:.2f})."
            )
        elif mixed_ai_confirmed:
            verdict = "AI"
            mixed_speech_detected = genuine_windows > 0
            effective_ai_pct = max(decision_ai_pct, self._sustained_ai_block_smoothed_pct)
            reason = (
                f"Sustained AI/spoof speech segment detected ({max_consec} consecutive AI windows, "
                f"block AI {self._sustained_ai_block_smoothed_pct:.1f}%)"
                + (" mixed with genuine speech." if mixed_speech_detected else ".")
            )
        elif short_clean_ai:
            verdict = "AI"
            effective_ai_pct = decision_ai_pct
            reason = (
                f"Clean high-confidence synthetic speech window ({decision_ai_pct:.1f}% calibrated AI; "
                f"quality={latest.quality_score:.2f})."
            )
        else:
            effective_ai_pct = decision_ai_pct
            recent_degraded_ratio = sum(1 for w in recent if w.degraded_quality) / float(len(recent))

            # Fast AI->human recovery when hysteresis clears (at least 2 clean genuine windows)
            if (
                decision_ai_pct <= hold_gen_th
                and trailing_consec < 2
                and recent_ai_ratio < self.cfg.ai_majority_ratio
            ):
                verdict = "GENUINE"
                if ai_windows > 0:
                    reason = (
                        f"Consistent genuine human speech (smoothed AI {decision_ai_pct:.1f}%); "
                        f"{ai_windows} isolated high-score window(s) suppressed by quality-weighted smoothing."
                    )
                else:
                    reason = f"Consistent genuine human speech (smoothed AI {decision_ai_pct:.1f}%, N_eff={n_eff:.2f})."
            else:
                verdict = "UNCERTAIN"
                if recent_degraded_ratio >= 0.5:
                    reason = (
                        f"Audio quality degraded (noise/clipping/PLC); smoothed AI {decision_ai_pct:.1f}% "
                        "kept UNCERTAIN rather than issuing a false alert."
                    )
                elif decision_ai_pct >= enter_ai_th:
                    reason = (
                        f"Elevated score ({decision_ai_pct:.1f}%) awaiting multi-window confirmation "
                        f"({trailing_consec}/{self.cfg.min_consecutive_ai} consecutive AI)."
                    )
                else:
                    reason = (
                        f"Borderline calibrated score ({decision_ai_pct:.1f}% within uncertain band "
                        f"{self.cfg.genuine_max_threshold:.0f}%-{self.cfg.ai_threshold:.0f}%)."
                    )

        if not for_final_report:
            self._last_live_verdict = verdict

        effective_genuine_pct = round(max(0.0, min(100.0, 100.0 - effective_ai_pct)), 2)

        if verdict == "AI":
            confidence = round(effective_ai_pct, 2)
        elif verdict == "GENUINE":
            confidence = round(effective_genuine_pct, 2)
        else:
            confidence = round(min(65.0, max(effective_ai_pct, effective_genuine_pct)), 2)

        avg_confidence = round(
            float(
                np.mean(
                    [
                        w.smoothed_ai_pct
                        if verdict == "AI"
                        else (
                            100.0 - w.smoothed_ai_pct
                            if verdict == "GENUINE"
                            else min(65.0, max(w.smoothed_ai_pct, 100.0 - w.smoothed_ai_pct))
                        )
                        for w in self.windows
                    ]
                )
            ),
            2,
        )

        return {
            "verdict": verdict,
            "classification": CLASSIFICATION_LABELS[verdict],
            "ui_state": UI_STATE_LABELS[verdict],
            "reason": reason,
            "mode": self.cfg.mode,
            "calibration_verified": self.cfg.calibration_verified,
            "window_score": latest.calibrated_ai_pct,
            "window_raw_score": latest.raw_ai_pct,
            "smoothed_ai_probability": round(effective_ai_pct, 2),
            "smoothed_genuine_probability": effective_genuine_pct,
            "calibrated_probability": round(effective_ai_pct, 2) if self.cfg.calibration_verified else None,
            "ema_ai_probability": latest_ema_ai,
            "average_ai_probability": avg_smoothed_ai,
            "average_genuine_probability": avg_smoothed_genuine,
            "average_confidence": avg_confidence,
            "confidence": confidence,
            "peak_ai_probability": peak_ai,
            "valid_speech_windows": total_valid,
            "effective_independent_windows": n_eff,
            "ai_windows": ai_windows,
            "genuine_windows": genuine_windows,
            "uncertain_windows": uncertain_windows,
            "rejected_windows": self.rejected_windows,
            "rejected_reasons": dict(self.rejected_reasons),
            "collecting_chunks": self.collecting_chunks,
            "silence_chunks": self.silence_chunks,
            "smoothing_window_n": self.cfg.smoothing_n,
            "windows_in_median": len(recent),
            "recent_ai_ratio": round(recent_ai_ratio, 4),
            "trailing_consecutive_ai": trailing_consec,
            "max_consecutive_ai": max_consec,
            "mixed_speech_detected": mixed_speech_detected,
            "ai_threshold": self.cfg.ai_threshold,
            "ai_exit_threshold": self.cfg.ai_exit_threshold,
            "window_ai_threshold": self.cfg.window_ai_threshold,
            "genuine_max_threshold": self.cfg.genuine_max_threshold,
            "genuine_exit_threshold": self.cfg.genuine_exit_threshold,
            "uncertain_low": self.cfg.genuine_max_threshold,
            "uncertain_high": self.cfg.ai_threshold,
        }
