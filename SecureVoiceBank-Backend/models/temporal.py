"""
Temporal voice authenticity analysis, mode-specific calibration, and 3-state
decision logic for SecureVoiceBank (GENUINE HUMAN / AI / SPOOF / UNCERTAIN).

Design principles:
- Separate calibration profiles for VoIP (Opus/WebRTC), Live Mic, and Audio Upload.
- Never let a single abnormal window flip a genuine call to AI / SPOOF.
- Require multi-window temporal consistency (rolling median + majority + consecutive
  AI windows) before issuing an AI / SPOOF alert in VoIP mode.
- Prefer UNCERTAIN over false AI alerts when audio is degraded or borderline.
- Keep live card verdicts and Call Security Summary derived from the exact same
  aggregated state.
"""
from dataclasses import dataclass
import math
import os
import time
from typing import Any, Optional

import numpy as np


CLASSIFICATION_LABELS = {
    "GENUINE": "GENUINE HUMAN",
    "AI": "AI / SPOOF",
    "UNCERTAIN": "UNCERTAIN",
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
    hop_samples: int = 32300  # 2.01875 s (50% overlap)
    min_speech_ratio: float = 0.45
    smoothing_n: int = 5
    ema_alpha: float = 0.35
    ai_threshold: float = 85.0  # Smoothed AI % required for final AI/SPOOF
    window_ai_threshold: float = 80.0  # Per-window AI % cutoff
    genuine_max_threshold: float = 50.0  # <= this is clearly GENUINE
    min_consecutive_ai: int = 3  # Consecutive AI windows required
    ai_majority_ratio: float = 0.60  # Minimum share of last N windows that are AI
    temperature: float = 1.0  # Logit temperature scaling (1.0 = calibrated DF-Arena softmax)
    min_snr_db: float = 8.0  # Below this (with active noise floor), mark degraded (matches very_low_snr)
    min_rms_dbfs: float = -55.0
    max_zero_fraction: float = 0.35
    allow_single_window_ai: bool = False  # Only True for short upload recordings


def get_mode_config(source_mode: str = "voip") -> DetectionModeConfig:
    """
    Return the calibrated threshold & temporal analysis configuration for a given
    pipeline mode ('voip', 'live', or 'upload'), overridable via environment variables.
    """
    mode = (source_mode or "voip").strip().lower()
    if mode not in ("voip", "live", "upload"):
        mode = "voip"

    if mode == "voip":
        ai_th = _env_float("SVB_VOIP_AI_THRESHOLD", 85.0, 50.0, 99.0)
        win_ai_th = _env_float("SVB_VOIP_WINDOW_AI_THRESHOLD", min(80.0, ai_th), 45.0, 99.0)
        gen_max = _env_float("SVB_VOIP_GENUINE_MAX", 50.0, 10.0, min(75.0, win_ai_th - 5.0))
        return DetectionModeConfig(
            mode="voip",
            window_samples=64600,
            hop_samples=_env_int("SVB_VOIP_HOP_SAMPLES", 24000, 16000, 32300),
            min_speech_ratio=_env_float("SVB_VOIP_MIN_SPEECH_RATIO", 0.45, 0.15, 0.90),
            smoothing_n=_env_int("SVB_VOIP_SMOOTHING_N", 5, 5, 15),
            ema_alpha=_env_float("SVB_VOIP_EMA_ALPHA", 0.35, 0.10, 0.80),
            ai_threshold=ai_th,
            window_ai_threshold=win_ai_th,
            genuine_max_threshold=gen_max,
            min_consecutive_ai=_env_int("SVB_VOIP_MIN_CONSECUTIVE_AI", 3, 2, 10),
            ai_majority_ratio=_env_float("SVB_VOIP_AI_MAJORITY_RATIO", 0.60, 0.50, 1.0),
            temperature=_env_float("SVB_VOIP_TEMPERATURE", 1.0, 0.50, 4.0),
            min_snr_db=_env_float("SVB_VOIP_MIN_SNR_DB", 8.0, 0.0, 20.0),
            allow_single_window_ai=False,
        )

    if mode == "live":
        ai_th = _env_float("SVB_LIVE_AI_THRESHOLD", _env_float("SVB_UNCERTAIN_HIGH", 65.0, 45.0, 98.0), 45.0, 98.0)
        gen_max = _env_float("SVB_LIVE_GENUINE_MAX", _env_float("SVB_UNCERTAIN_LOW", 38.0, 10.0, 60.0), 10.0, min(65.0, ai_th - 5.0))
        win_ai_th = _env_float("SVB_LIVE_WINDOW_AI_THRESHOLD", max(gen_max + 5.0, ai_th - 5.0), 45.0, 98.0)
        return DetectionModeConfig(
            mode="live",
            window_samples=64600,
            hop_samples=_env_int("SVB_LIVE_HOP_SAMPLES", 24000, 16000, 32300),
            min_speech_ratio=_env_float("SVB_MIN_SPEECH_FRACTION", 0.35, 0.15, 0.90),
            smoothing_n=_env_int("SVB_VERDICT_SMOOTHING_N", 5, 1, 15),
            ema_alpha=_env_float("SVB_LIVE_EMA_ALPHA", 0.40, 0.10, 0.85),
            ai_threshold=ai_th,
            window_ai_threshold=win_ai_th,
            genuine_max_threshold=gen_max,
            min_consecutive_ai=_env_int("SVB_LIVE_MIN_CONSECUTIVE_AI", 2, 1, 8),
            ai_majority_ratio=_env_float("SVB_LIVE_AI_MAJORITY_RATIO", 0.50, 0.40, 1.0),
            temperature=_env_float("SVB_LIVE_TEMPERATURE", 1.0, 0.50, 4.0),
            min_snr_db=_env_float("SVB_LIVE_MIN_SNR_DB", 5.0, 0.0, 20.0),
            allow_single_window_ai=False,
        )

    # Upload mode (file analysis)
    ai_th = _env_float("SVB_UPLOAD_AI_THRESHOLD", 58.0, 40.0, 95.0)
    gen_max = _env_float("SVB_UPLOAD_GENUINE_MAX", 38.0, 10.0, min(55.0, ai_th - 5.0))
    return DetectionModeConfig(
        mode="upload",
        window_samples=64600,
        hop_samples=32300,
        min_speech_ratio=0.25,
        smoothing_n=5,
        ema_alpha=0.50,
        ai_threshold=ai_th,
        window_ai_threshold=ai_th,
        genuine_max_threshold=gen_max,
        min_consecutive_ai=2,
        ai_majority_ratio=0.50,
        temperature=_env_float("SVB_UPLOAD_TEMPERATURE", 1.0, 0.50, 4.0),
        min_snr_db=4.0,
        allow_single_window_ai=True,
    )


def calibrate_logits(
    spoof_logit: float,
    bonafide_logit: float,
    temperature: float = 1.0,
) -> tuple[float, float, float]:
    """
    Compute exact raw softmax spoof probability and temperature-calibrated
    spoof probability from DF-Arena 1B raw class logits.

    Returns: (raw_ai_prob, calibrated_ai_prob, logit_diff) in [0, 1].
    """
    logit_diff = float(spoof_logit) - float(bonafide_logit)
    clamped_raw = max(-30.0, min(30.0, logit_diff))
    raw_prob = 1.0 / (1.0 + math.exp(-clamped_raw))

    t = max(0.25, float(temperature))
    clamped_cal = max(-30.0, min(30.0, logit_diff / t))
    cal_prob = 1.0 / (1.0 + math.exp(-clamped_cal))
    return raw_prob, cal_prob, logit_diff


def check_window_eligibility(
    quality: dict[str, Any],
    cfg: DetectionModeConfig,
) -> tuple[bool, Optional[str]]:
    """
    Determine whether an audio window contains sufficient clean speech to score.
    Returns (is_eligible, rejection_reason).
    """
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
    noise_floor = float(quality.get("noise_floor_rms", 0.0))
    clipping = float(quality.get("clipping_ratio", 0.0))
    severe_degradation = (
        (snr_db < cfg.min_snr_db and noise_floor >= 5e-4)
        or clipping > 0.03
        or bool(quality.get("is_padded", False))
    )

    if severe_degradation and calibrated_ai_pct < 97.0:
        if calibrated_ai_pct <= cfg.genuine_max_threshold:
            return "GENUINE", "genuine_despite_noise"
        return "UNCERTAIN", "degraded_audio_quality"

    if calibrated_ai_pct >= cfg.window_ai_threshold:
        return "AI", "window_exceeds_ai_threshold"

    if calibrated_ai_pct <= cfg.genuine_max_threshold:
        return "GENUINE", "window_below_genuine_threshold"

    return "UNCERTAIN", "borderline_window_score"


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
    timestamp: float


class TemporalVoiceAggregator:
    """
    Session-level temporal aggregator enforcing multi-window consistency,
    outlier resistance (rolling median + EMA), and identical verdict/summary
    calculations for both live cards and post-call reports.
    """

    def __init__(self, cfg: DetectionModeConfig):
        self.cfg = cfg
        self.windows: list[ScoredWindowRecord] = []
        self.rejected_windows: int = 0
        self.rejected_reasons: dict[str, int] = {}
        self.collecting_chunks: int = 0
        self.silence_chunks: int = 0
        self._ema_ai_pct: Optional[float] = None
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

        # Rolling median over the last N valid windows (including current)
        n = max(1, int(self.cfg.smoothing_n))
        recent_scores = [w.calibrated_ai_pct for w in self.windows[-(n - 1) :]] + [cal_pct]
        smoothed_pct = round(float(np.median(recent_scores)), 2)

        # Exponential moving average (telemetry & tie-breaking context)
        if self._ema_ai_pct is None:
            self._ema_ai_pct = cal_pct
        else:
            alpha = self.cfg.ema_alpha
            self._ema_ai_pct = alpha * cal_pct + (1.0 - alpha) * self._ema_ai_pct
        ema_pct = round(float(self._ema_ai_pct), 2)

        record = ScoredWindowRecord(
            window_index=len(self.windows) + 1,
            start_s=round(float(start_s), 2),
            end_s=round(float(end_s), 2),
            duration_s=round(float(quality.get("duration_s", end_s - start_s)), 2),
            raw_logits=[round(float(v), 4) for v in raw_logits],
            logit_diff=round(float(logit_diff), 4),
            raw_ai_pct=raw_pct,
            calibrated_ai_pct=cal_pct,
            smoothed_ai_pct=smoothed_pct,
            ema_ai_pct=ema_pct,
            window_verdict=win_verdict,
            window_reason=win_reason,
            speech_ratio=round(float(quality.get("speech_ratio", 1.0)), 4),
            rms_dbfs=round(float(quality.get("rms_dbfs", -20.0)), 2),
            estimated_snr_db=round(float(quality.get("estimated_snr_db", 25.0)), 2),
            degraded_quality=bool(quality.get("degraded_quality", False)),
            quality_score=round(float(quality.get("quality_score", 1.0)), 4),
            timestamp=time.time(),
        )
        self.windows.append(record)

        # Track whether a sustained multi-window AI block occurred at any point
        # (enables detecting AI speech mixed into an otherwise genuine human call,
        # while still strictly forbidding 1-2 abnormal or borderline windows from triggering AI).
        recent_recs = self.windows[-n:]
        trailing_consec = self._trailing_consecutive_ai()
        recent_ai_count = sum(1 for w in recent_recs if w.window_verdict == "AI")
        recent_ai_ratio = recent_ai_count / float(len(recent_recs))
        # In upload mode, overlapping 50% windows share 2s of audio; require a clearly
        # high-confidence AI block (>= 78%) before overriding a genuine overall recording median.
        block_ai_floor = max(self.cfg.ai_threshold, 78.0) if self.cfg.mode == "upload" else self.cfg.ai_threshold
        if (
            trailing_consec >= self.cfg.min_consecutive_ai
            and recent_ai_ratio >= self.cfg.ai_majority_ratio
            and smoothed_pct >= block_ai_floor
        ):
            self._sustained_ai_block_detected = True
            self._sustained_ai_block_smoothed_pct = max(
                self._sustained_ai_block_smoothed_pct, smoothed_pct
            )

        return record

    def _trailing_consecutive_ai(self) -> int:
        streak = 0
        for w in reversed(self.windows):
            if w.window_verdict == "AI":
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
        Compute the single authoritative verdict, calibrated probabilities,
        confidence, and window counts used identically by BOTH live cards and
        the Call Security Summary.
        """
        total_valid = len(self.windows)
        if total_valid == 0:
            return {
                "verdict": "UNCERTAIN",
                "classification": CLASSIFICATION_LABELS["UNCERTAIN"],
                "reason": "No valid speech windows analyzed yet.",
                "mode": self.cfg.mode,
                "smoothed_ai_probability": 0.0,
                "smoothed_genuine_probability": 0.0,
                "ema_ai_probability": 0.0,
                "average_ai_probability": 0.0,
                "average_genuine_probability": 0.0,
                "average_confidence": 0.0,
                "confidence": 0.0,
                "peak_ai_probability": 0.0,
                "valid_speech_windows": 0,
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
            }

        n = max(1, int(self.cfg.smoothing_n))
        recent = self.windows[-n:]

        ai_windows = sum(1 for w in self.windows if w.window_verdict == "AI")
        genuine_windows = sum(1 for w in self.windows if w.window_verdict == "GENUINE")
        uncertain_windows = sum(1 for w in self.windows if w.window_verdict == "UNCERTAIN")

        recent_ai_count = sum(1 for w in recent if w.window_verdict == "AI")
        recent_ai_ratio = recent_ai_count / float(len(recent))
        trailing_consec = self._trailing_consecutive_ai()
        max_consec = self._max_consecutive_ai()

        # Primary aggregated probability: rolling median over the last N valid windows
        latest_smoothed_ai = round(float(np.median([w.calibrated_ai_pct for w in recent])), 2)
        latest_ema_ai = self.windows[-1].ema_ai_pct

        # Summary averages computed from the smoothed windows (never skewed by 1 outlier!)
        avg_smoothed_ai = round(float(np.mean([w.smoothed_ai_pct for w in self.windows])), 2)
        avg_smoothed_genuine = round(100.0 - avg_smoothed_ai, 2)
        # Informational forensic peak only — NEVER used for verdict
        peak_ai = round(float(max(w.calibrated_ai_pct for w in self.windows)), 2)

        # Effective AI probability governing the decision
        if for_final_report:
            # For final call report: use median across all valid windows (immune to isolated spikes)
            # unless a sustained multi-window AI block occurred during the call (mixed speech).
            session_median_ai = round(float(np.median([w.calibrated_ai_pct for w in self.windows])), 2)
            decision_ai_pct = session_median_ai
        else:
            decision_ai_pct = latest_smoothed_ai

        # =====================================================================
        # EXACT 3-STATE DECISION LOGIC (NEVER FLIPPED BY A SINGLE WINDOW)
        # =====================================================================
        mixed_speech_detected = False

        # Condition A: Current/rolling sustained AI (exact 3-part rule)
        rolling_ai_confirmed = (
            decision_ai_pct >= self.cfg.ai_threshold
            and recent_ai_ratio >= self.cfg.ai_majority_ratio
            and (
                trailing_consec >= self.cfg.min_consecutive_ai
                or (for_final_report and max_consec >= self.cfg.min_consecutive_ai)
            )
        )

        # Condition B: Mixed AI + Human call where a sustained multi-window AI block
        # (>= min_consecutive_ai consecutive AI windows, >= 60% of N-window block,
        # smoothed >= ai_threshold) occurred earlier in the call even if speaker switched back.
        mixed_ai_confirmed = (
            self._sustained_ai_block_detected
            and max_consec >= self.cfg.min_consecutive_ai
            and (for_final_report or trailing_consec >= self.cfg.min_consecutive_ai)
        )

        # Condition C: Upload single-window short file (explicitly allowed ONLY in upload mode)
        single_upload_ai = (
            self.cfg.allow_single_window_ai
            and total_valid == 1
            and decision_ai_pct >= self.cfg.ai_threshold
            and not self.windows[0].degraded_quality
        )

        if rolling_ai_confirmed:
            verdict = "AI"
            reason = (
                f"Sustained synthetic voice evidence: smoothed AI {decision_ai_pct:.1f}% "
                f"(>= {self.cfg.ai_threshold:.0f}%), {recent_ai_count}/{len(recent)} recent AI windows, "
                f"{max(trailing_consec, max_consec)} consecutive AI windows."
            )
            effective_ai_pct = decision_ai_pct
        elif mixed_ai_confirmed:
            verdict = "AI"
            mixed_speech_detected = genuine_windows > 0
            effective_ai_pct = max(decision_ai_pct, self._sustained_ai_block_smoothed_pct)
            reason = (
                f"Sustained AI/spoof speech segment detected ({max_consec} consecutive AI windows, "
                f"block smoothed AI {self._sustained_ai_block_smoothed_pct:.1f}%)"
                + (" mixed with genuine speech." if mixed_speech_detected else ".")
            )
        elif single_upload_ai:
            verdict = "AI"
            effective_ai_pct = decision_ai_pct
            reason = f"Single full-speech recording exceeded upload AI threshold ({decision_ai_pct:.1f}%)."
        else:
            # NOT AI / SPOOF -> Decide between GENUINE HUMAN and UNCERTAIN
            # Prefer UNCERTAIN over a false AI alert whenever borderline or degraded.
            effective_ai_pct = decision_ai_pct
            recent_degraded_ratio = sum(1 for w in recent if w.degraded_quality) / float(len(recent))

            if (
                decision_ai_pct <= self.cfg.genuine_max_threshold
                and trailing_consec < 2
                and recent_ai_ratio < self.cfg.ai_majority_ratio
            ):
                verdict = "GENUINE"
                if ai_windows > 0:
                    reason = (
                        f"Consistent genuine human speech (smoothed AI {decision_ai_pct:.1f}%); "
                        f"{ai_windows} isolated high-score window(s) suppressed by temporal smoothing."
                    )
                else:
                    reason = f"Consistent genuine human speech (smoothed AI {decision_ai_pct:.1f}%)."
            else:
                verdict = "UNCERTAIN"
                if recent_degraded_ratio >= 0.5:
                    reason = (
                        f"Audio quality degraded (low SNR or distortion); smoothed AI {decision_ai_pct:.1f}% "
                        "kept UNCERTAIN rather than issuing a false spoof alert."
                    )
                elif decision_ai_pct >= self.cfg.ai_threshold:
                    reason = (
                        f"Elevated score ({decision_ai_pct:.1f}%) without required multi-window "
                        f"consistency ({trailing_consec}/{self.cfg.min_consecutive_ai} consecutive AI, "
                        f"{recent_ai_count}/{len(recent)} recent AI)."
                    )
                else:
                    reason = (
                        f"Borderline smoothed AI score ({decision_ai_pct:.1f}% within uncertain range "
                        f"{self.cfg.genuine_max_threshold:.0f}%-{self.cfg.ai_threshold:.0f}%)."
                    )

        effective_genuine_pct = round(max(0.0, min(100.0, 100.0 - effective_ai_pct)), 2)

        # Honest, calibrated confidence aligned strictly with the displayed verdict
        if verdict == "AI":
            confidence = round(effective_ai_pct, 2)
        elif verdict == "GENUINE":
            confidence = round(effective_genuine_pct, 2)
        else:
            # Never display inflated 95% confidence on an UNCERTAIN result
            confidence = round(min(65.0, max(effective_ai_pct, effective_genuine_pct)), 2)

        # Per-window average confidence (computed from smoothed probabilities)
        avg_confidence = round(
            float(
                np.mean(
                    [
                        w.smoothed_ai_pct
                        if verdict == "AI"
                        else (100.0 - w.smoothed_ai_pct if verdict == "GENUINE" else min(65.0, max(w.smoothed_ai_pct, 100.0 - w.smoothed_ai_pct)))
                        for w in self.windows
                    ]
                )
            ),
            2,
        )

        # Summary averages: for mixed-speech AI calls, reflect the session smoothed averages transparently
        return {
            "verdict": verdict,
            "classification": CLASSIFICATION_LABELS[verdict],
            "reason": reason,
            "mode": self.cfg.mode,
            "smoothed_ai_probability": round(effective_ai_pct, 2),
            "smoothed_genuine_probability": effective_genuine_pct,
            "ema_ai_probability": latest_ema_ai,
            "average_ai_probability": avg_smoothed_ai,
            "average_genuine_probability": avg_smoothed_genuine,
            "average_confidence": avg_confidence,
            "confidence": confidence,
            "peak_ai_probability": peak_ai,
            "valid_speech_windows": total_valid,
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
            "window_ai_threshold": self.cfg.window_ai_threshold,
            "genuine_max_threshold": self.cfg.genuine_max_threshold,
            "uncertain_low": self.cfg.genuine_max_threshold,
            "uncertain_high": self.cfg.ai_threshold,
        }
