"""
SecureVoiceBank-AI — Unified Shared Audio Core (Upload, Live Mic F2, VoIP F3).

Guarantees exact numerical parity across all three detection paths:
  - ONE preprocess(): stereo-safe mono mix -> NaN/Inf sanitization ->
    soxr VHQ resample to 16 kHz -> DC offset removal -> clip guard (<= 0.98).
    No denoising, compression, or extra normalization.
  - ONE quality_gate(): RMS dBFS, peak, clipping %, zero-dropout fraction,
    Silero VAD speech ratio, noise floor / SNR, echo/double-talk & network
    degradation flags (browser AEC/NS/AGC, WebRTC PLC concealed ratio).
    Returns explicit status: OK | COLLECTING_SPEECH | NO_SPEECH | LOW_AUDIO_QUALITY.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import soxr


TARGET_SAMPLE_RATE = 16000
NATIVE_WINDOW_SAMPLES = 64600  # 4.0375 s at 16 kHz (DF-Arena 1B native length)
_EPS = 1e-8


def rms_to_dbfs(rms: float) -> float:
    return float(20.0 * math.log10(max(float(rms), 1e-6)))


def sanitize_and_mono(audio: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    """
    Convert input waveform to contiguous 1D finite float32 mono.
    Returns (mono_f32, orig_channels, nan_count, inf_count).
    Phase-coherent stereo mix: detects anti-phase stereo (r < -0.5) so opposing
    channels do not cancel to silence.
    """
    arr = np.asarray(audio)
    orig_channels = 1
    if arr.ndim > 1:
        if arr.shape[1] <= arr.shape[0]:
            ch_major = arr.T.astype(np.float32, copy=False)
        else:
            ch_major = arr.astype(np.float32, copy=False)
        orig_channels = int(ch_major.shape[0])
        if orig_channels == 1:
            arr = ch_major[0]
        elif orig_channels == 2:
            c0, c1 = ch_major[0], ch_major[1]
            e0 = float(np.dot(c0, c0))
            e1 = float(np.dot(c1, c1))
            if e0 > 1e-10 and e1 > 1e-10:
                corr = float(np.dot(c0, c1)) / math.sqrt(e0 * e1)
                arr = 0.5 * (c0 - c1) if corr < -0.5 else 0.5 * (c0 + c1)
            else:
                arr = 0.5 * (c0 + c1)
        else:
            arr = np.mean(ch_major, axis=0, dtype=np.float32)
    else:
        arr = arr.astype(np.float32, copy=False)

    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    if nan_count > 0 or inf_count > 0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float32)

    return arr, max(1, orig_channels), nan_count, inf_count


def resample_soxr_vhq(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """
    High-quality anti-aliased resampling using libsoxr VHQ (>120 dB stopband rejection).
    Identical across Upload, F2 Live Mic, and F3 VoIP.
    """
    sr_in = int(orig_sr)
    sr_out = int(target_sr)
    if sr_in <= 0 or sr_out <= 0:
        raise ValueError(f"Invalid sample rates: orig_sr={orig_sr}, target_sr={target_sr}")
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    if sr_in == sr_out or len(arr) == 0:
        return arr.copy()
    out = soxr.resample(arr, sr_in, sr_out, quality="VHQ")
    return np.ascontiguousarray(out, dtype=np.float32)


def preprocess(
    audio: np.ndarray,
    sample_rate: int,
    *,
    remove_dc: bool = True,
    clip_ceiling: float = 0.98,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Single shared preprocessing function used identically by Upload (F1),
    Live Mic (F2), and VoIP (F3):
      1. Stereo-safe mono conversion
      2. NaN / Inf sanitization
      3. High-quality soxr VHQ resample to 16 kHz
      4. DC offset removal
      5. Clip guard (peak attenuation only if peak > clip_ceiling; no normalization/denoising)
    """
    mono, orig_channels, nan_count, inf_count = sanitize_and_mono(audio)
    orig_sr = int(sample_rate)
    if len(mono) == 0:
        empty = np.empty(0, dtype=np.float32)
        if return_meta:
            return empty, {
                "orig_sample_rate": orig_sr,
                "sample_rate": TARGET_SAMPLE_RATE,
                "orig_channels": orig_channels,
                "channels": 1,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "dc_offset": 0.0,
                "clipped_guard_applied": False,
                "resampler": "soxr_vhq",
            }
        return empty

    resampled = resample_soxr_vhq(mono, orig_sr, TARGET_SAMPLE_RATE)

    dc_offset = 0.0
    if remove_dc and len(resampled) > 0:
        dc_offset = float(np.mean(resampled))
        if abs(dc_offset) > 1e-6:
            resampled = resampled - dc_offset

    clipped_guard_applied = False
    peak = float(np.max(np.abs(resampled))) if len(resampled) > 0 else 0.0
    if peak > clip_ceiling:
        resampled = resampled * (clip_ceiling / peak)
        clipped_guard_applied = True

    out = np.ascontiguousarray(resampled, dtype=np.float32)
    if not return_meta:
        return out

    return out, {
        "orig_sample_rate": orig_sr,
        "sample_rate": TARGET_SAMPLE_RATE,
        "orig_channels": orig_channels,
        "channels": 1,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "dc_offset": round(dc_offset, 6),
        "clipped_guard_applied": clipped_guard_applied,
        "resampler": "soxr_vhq",
        "prepared_duration_s": round(len(out) / float(TARGET_SAMPLE_RATE), 4),
    }


def detect_echo_or_double_talk(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> dict[str, Any]:
    """
    Lightweight DSP detector for acoustic echo (band-limited real-cepstrum spike
    between 35 ms and 220 ms) and dense double-talk / clipping overlap.

    Why real cepstrum instead of envelope autocorrelation:
      For y[n] = x[n] + alpha * x[n - d], envelope autocorrelation is bounded above
      by alpha / (1 + alpha^2) <= 0.50 and washes out on continuous speech, whereas
      log(|Y(f)|^2) = log(|X(f)|^2) + log(1 + alpha^2 + 2*alpha*cos(2*pi*f*d)) yields
      a sharp cepstral peak at quefrency d (35-220 ms), measured on 77 validation clips
      at max clean z=13.95 (Opus 24k max z=15.49) vs echo alpha=0.35 min z=41.66.
    Diagnostic + quality-weighting signal; never treated as spoof evidence.
    """
    n = len(audio)
    if n < int(sample_rate * 0.5):
        return {
            "echo_detected": False,
            "double_talk_suspected": False,
            "echo_corr": 0.0,
            "echo_zscore": 0.0,
            "echo_delay_ms": 0.0,
        }

    x = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-4:
        return {
            "echo_detected": False,
            "double_talk_suspected": False,
            "echo_corr": 0.0,
            "echo_zscore": 0.0,
            "echo_delay_ms": 0.0,
        }

    # Band-limited real cepstrum over 150 Hz - 6500 Hz for acoustic echo lags 35-220 ms
    win = np.hanning(n).astype(np.float32)
    spec = np.fft.rfft(x * win)
    log_pow = np.log(np.abs(spec) ** 2 + 1e-10)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    band = (freqs >= 150.0) & (freqs <= 6500.0)
    echo_z = 0.0
    echo_delay_ms = 0.0
    if np.any(band):
        lm = log_pow.copy()
        band_mean = float(np.mean(lm[band]))
        lm[~band] = band_mean
        lm -= band_mean
        cep = np.fft.irfft(lm, n=n)
        lo = int(0.035 * sample_rate)
        hi = min(int(0.220 * sample_rate), len(cep) // 2)
        if hi > lo + 16:
            seg = np.abs(cep[lo:hi])
            med = float(np.median(seg)) + 1e-12
            mad = float(np.median(np.abs(seg - med))) + 1e-12
            peak_idx = int(np.argmax(seg))
            peak_val = float(seg[peak_idx])
            echo_z = (peak_val - med) / (1.4826 * mad)
            echo_delay_ms = ((lo + peak_idx) / float(sample_rate)) * 1000.0

    # Threshold 24.0 sits cleanly between max clean/Opus-24k (15.5) and min alpha=0.35 echo (41.7)
    echo_detected = bool(echo_z > 24.0)

    # Double-talk / dense overlap proxy: very high sustained frame activity (>97% frames loud)
    # with unusually low crest factor in active speech
    frame_n = max(1, int(sample_rate * 0.01))
    n_frames = n // frame_n
    if n_frames >= 40:
        frames = x[: n_frames * frame_n].reshape(n_frames, frame_n)
        env = np.sqrt(np.mean(frames * frames, axis=1))
        active_ratio = float(np.mean(env > max(0.01, rms * 0.35)))
    else:
        active_ratio = 0.0
    peak = float(np.max(np.abs(x)))
    crest_factor = peak / (rms + _EPS)
    double_talk_suspected = bool(active_ratio > 0.97 and crest_factor < 3.2 and rms > 0.03)

    return {
        "echo_detected": echo_detected,
        "double_talk_suspected": double_talk_suspected,
        "echo_corr": round(min(1.0, echo_z / 100.0), 4),
        "echo_zscore": round(echo_z, 2),
        "echo_delay_ms": round(echo_delay_ms, 1),
        "crest_factor": round(crest_factor, 3),
    }


def quality_gate(
    audio_16k: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    mode: str = "live",
    speech_mask: Optional[np.ndarray] = None,
    speech_segments: Optional[list[dict]] = None,
    min_speech_ratio: float = 0.35,
    min_rms_dbfs: float = -52.0,
    max_clipping_pct: float = 4.0,
    max_zero_fraction: float = 0.35,
    min_snr_db: float = 6.0,
    browser_processing_active: bool = False,
    webrtc_concealed_ratio: float = 0.0,
    webrtc_packets_lost_delta: int = 0,
    is_padded: bool = False,
) -> dict[str, Any]:
    """
    Unified acoustic quality gate shared across Upload, Live Mic (F2), and VoIP (F3).

    Computes RMS, peak, clipping %, zero-dropout fraction, Silero VAD speech ratio,
    SNR estimate (only meaningful when non-speech frames exist inside the window),
    echo/double-talk indicator, and WebRTC network-degradation telemetry.

    Returns dict with:
      - status: "OK" | "COLLECTING_SPEECH" | "NO_SPEECH" | "LOW_AUDIO_QUALITY"
      - eligible: bool (True ONLY when status == "OK")
      - reason: str | None
      - quality_score: float in [0.1, 1.0] (used for quality-weighted smoothing!)
      - quality_flags: list[str]
      - all acoustic measurements
    """
    x = np.asarray(audio_16k, dtype=np.float32)
    n = len(x)
    dur_s = n / float(max(1, sample_rate))

    if n == 0:
        return {
            "status": "NO_SPEECH",
            "eligible": False,
            "reason": "empty_audio",
            "duration_s": 0.0,
            "num_samples": 0,
            "rms": 0.0,
            "rms_dbfs": -120.0,
            "peak": 0.0,
            "peak_dbfs": -120.0,
            "clipping_ratio": 0.0,
            "clipping_pct": 0.0,
            "zero_fraction": 1.0,
            "noise_floor_rms": 0.0,
            "noise_floor_dbfs": -120.0,
            "speech_rms": 0.0,
            "speech_rms_dbfs": -120.0,
            "speech_ratio": 0.0,
            "speech_duration_s": 0.0,
            "estimated_snr_db": 0.0,
            "high_freq_energy_ratio": 0.0,
            "echo_detected": False,
            "double_talk_suspected": False,
            "browser_processing_active": bool(browser_processing_active),
            "webrtc_concealed_ratio": float(webrtc_concealed_ratio),
            "webrtc_packets_lost_delta": int(webrtc_packets_lost_delta),
            "is_padded": bool(is_padded),
            "quality_flags": ["empty"],
            "degraded_quality": True,
            "quality_score": 0.0,
        }

    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clipping_ratio = float(np.mean(np.abs(x) >= 0.99))
    clipping_pct = clipping_ratio * 100.0
    zero_fraction = float(np.mean(np.abs(x) < 1e-6))

    # Speech mask & active speech RMS
    if speech_mask is not None and len(speech_mask) == n:
        active_mask = np.asarray(speech_mask, dtype=np.bool_)
        speech_samples = int(np.sum(active_mask))
        speech_ratio = min(1.0, speech_samples / float(n))
        speech_duration_s = speech_samples / float(max(1, sample_rate))
        speech_rms = float(np.sqrt(np.mean(x[active_mask] ** 2))) if speech_samples > 0 else 0.0
        non_speech_mask = ~active_mask
    elif speech_segments is not None:
        active_mask = np.zeros(n, dtype=np.bool_)
        for seg in speech_segments:
            s = max(0, min(n, int(seg["start"])))
            e = max(s, min(n, int(seg["end"])))
            if e > s:
                active_mask[s:e] = True
        speech_samples = int(np.sum(active_mask))
        speech_ratio = min(1.0, speech_samples / float(n))
        speech_duration_s = speech_samples / float(max(1, sample_rate))
        speech_rms = float(np.sqrt(np.mean(x[active_mask] ** 2))) if speech_samples > 0 else 0.0
        non_speech_mask = ~active_mask
    else:
        frame_len = max(1, int(round(0.02 * sample_rate)))
        n_frames = max(1, n // frame_len)
        frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        nf_est = float(np.percentile(frame_rms, 15))
        thresh = max(0.005, nf_est * 2.5)
        active_f = frame_rms > thresh
        speech_samples = int(np.sum(active_f)) * frame_len
        speech_ratio = min(1.0, speech_samples / float(n))
        speech_duration_s = speech_samples / float(max(1, sample_rate))
        speech_rms = float(np.sqrt(np.mean(frames[active_f] ** 2))) if np.any(active_f) else 0.0
        non_speech_mask = None

    # Noise floor & SNR:
    # CRITICAL FIX: if a VAD-extracted window has >= 88% continuous speech, there are
    # almost no silence frames inside the window, so the 15th-percentile 50ms frame RMS
    # measures quiet speech syllables (NOT background noise!). Only estimate noise floor
    # from non-speech frames when >= 150ms of non-speech exists, else fall back to 5th
    # percentile so continuous clean speech is never misflagged as low-SNR!
    if non_speech_mask is not None and int(np.sum(non_speech_mask)) >= int(sample_rate * 0.15):
        ns = x[non_speech_mask]
        nf_frame = max(1, int(sample_rate * 0.03))
        n_nf = len(ns) // nf_frame
        if n_nf >= 3:
            nf_frames = ns[: n_nf * nf_frame].reshape(n_nf, nf_frame)
            noise_floor_rms = float(np.percentile(np.sqrt(np.mean(nf_frames * nf_frames, axis=1)), 30))
        else:
            noise_floor_rms = float(np.sqrt(np.mean(ns * ns)))
        snr_reliable = True
    else:
        frame_n = max(1, int(sample_rate * 0.05))
        n_frames = n // frame_n
        if n_frames >= 6:
            f_rms = np.sqrt(np.mean(x[: n_frames * frame_n].reshape(n_frames, frame_n) ** 2, axis=1))
            noise_floor_rms = float(np.percentile(f_rms, 5))
        else:
            noise_floor_rms = rms
        snr_reliable = speech_ratio < 0.88

    if speech_rms < 1e-5:
        estimated_snr_db = 0.0
    elif noise_floor_rms < 1e-5:
        estimated_snr_db = 40.0
    else:
        estimated_snr_db = max(
            -5.0,
            min(45.0, 20.0 * math.log10((speech_rms + _EPS) / (noise_floor_rms + _EPS))),
        )

    # High-frequency energy ratio (3.5-7.5 kHz vs 0.1-7.5 kHz) — diagnostic only
    high_freq_ratio = 0.0
    if n >= 512 and rms >= 1e-5:
        spec_slice = x[: min(n, sample_rate * 4)]
        win = np.hanning(len(spec_slice)).astype(np.float32)
        power = np.abs(np.fft.rfft(spec_slice * win)) ** 2
        freqs = np.fft.rfftfreq(len(spec_slice), d=1.0 / sample_rate)
        band_total = float(np.sum(power[(freqs >= 100.0) & (freqs <= 7500.0)]))
        band_high = float(np.sum(power[(freqs >= 3500.0) & (freqs <= 7500.0)]))
        if band_total > 0.0:
            high_freq_ratio = band_high / band_total

    echo_info = detect_echo_or_double_talk(x, sample_rate)
    rms_dbfs = rms_to_dbfs(rms)
    speech_rms_dbfs = rms_to_dbfs(speech_rms)

    flags: list[str] = []
    quality_score = 1.0

    if speech_ratio < min_speech_ratio:
        flags.append("low_speech_ratio")
        quality_score *= 0.45
    elif speech_ratio < 0.55:
        flags.append("moderate_pauses")
        quality_score *= 0.88

    if snr_reliable and estimated_snr_db < min_snr_db and noise_floor_rms >= 5e-4:
        flags.append("very_low_snr")
        quality_score *= 0.45
    elif snr_reliable and estimated_snr_db < 13.0 and noise_floor_rms >= 5e-4:
        flags.append("moderate_noise")
        quality_score *= 0.80

    if clipping_pct > max_clipping_pct:
        flags.append("heavy_clipping")
        quality_score *= 0.45
    elif clipping_pct > 0.8:
        flags.append("mild_clipping")
        quality_score *= 0.88

    if zero_fraction > max_zero_fraction:
        flags.append("high_zero_dropout")
        quality_score *= 0.45

    if speech_rms_dbfs < -45.0 and speech_samples > 0:
        flags.append("very_quiet")
        quality_score *= 0.72

    if echo_info["echo_detected"]:
        flags.append("echo_detected")
        quality_score *= 0.72
    if echo_info["double_talk_suspected"]:
        flags.append("double_talk_suspected")
        quality_score *= 0.75

    if browser_processing_active:
        flags.append("browser_audio_processing_on")
        quality_score *= 0.65

    # WebRTC PLC concealment heavily shifts human speech toward spoof (proved in Phase 2 Stage E!)
    if webrtc_concealed_ratio >= 0.08 or webrtc_packets_lost_delta >= 12:
        flags.append("severe_packet_loss_plc")
        quality_score *= 0.35
    elif webrtc_concealed_ratio >= 0.03 or webrtc_packets_lost_delta >= 4:
        flags.append("moderate_packet_loss_plc")
        quality_score *= 0.65

    if high_freq_ratio < 0.0025 and speech_rms >= 1e-3:
        flags.append("narrowband_or_heavy_compression")
        quality_score *= 0.85

    quality_score = max(0.1, min(1.0, round(quality_score, 4)))

    # Hard eligibility gates (never score silence, short live windows, heavy dropout,
    # severe clipping, or catastrophic PLC packet loss)
    status = "OK"
    reason: Optional[str] = None
    if mode in ("live", "mic", "voip") and dur_s < 3.95:
        status = "COLLECTING_SPEECH"
        reason = f"window_too_short ({dur_s:.2f}s < 4.00s)"
    elif rms_dbfs < min_rms_dbfs or speech_samples == 0:
        status = "NO_SPEECH"
        reason = f"silence_or_ultra_low_energy (rms={rms_dbfs:.1f} dBFS)"
    elif speech_ratio < min_speech_ratio:
        status = "NO_SPEECH" if speech_ratio < 0.12 else "LOW_AUDIO_QUALITY"
        reason = f"insufficient_speech_ratio ({speech_ratio:.2f} < {min_speech_ratio:.2f})"
    elif zero_fraction > max_zero_fraction:
        status = "LOW_AUDIO_QUALITY"
        reason = f"excessive_zero_dropout ({zero_fraction:.2f})"
    elif clipping_pct > max_clipping_pct:
        status = "LOW_AUDIO_QUALITY"
        reason = f"heavy_clipping ({clipping_pct:.2f}% > {max_clipping_pct:.1f}%)"
    elif "severe_packet_loss_plc" in flags:
        status = "LOW_AUDIO_QUALITY"
        reason = f"severe_webrtc_packet_loss (concealed={webrtc_concealed_ratio*100:.1f}%, lost={webrtc_packets_lost_delta})"
    elif snr_reliable and estimated_snr_db < min_snr_db and noise_floor_rms >= 1e-3:
        status = "LOW_AUDIO_QUALITY"
        reason = f"very_low_snr ({estimated_snr_db:.1f} dB < {min_snr_db:.1f} dB)"

    degraded_quality = (
        status == "LOW_AUDIO_QUALITY"
        or quality_score < 0.65
        or any(
            f in flags
            for f in (
                "very_low_snr",
                "heavy_clipping",
                "high_zero_dropout",
                "severe_packet_loss_plc",
                "moderate_packet_loss_plc",
                "browser_audio_processing_on",
            )
        )
    )

    return {
        "status": status,
        "eligible": status == "OK",
        "reason": reason,
        "duration_s": round(dur_s, 3),
        "num_samples": n,
        "rms": round(rms, 6),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak": round(peak, 6),
        "peak_dbfs": round(rms_to_dbfs(peak), 2),
        "clipping_ratio": round(clipping_ratio, 6),
        "clipping_pct": round(clipping_pct, 4),
        "zero_fraction": round(zero_fraction, 6),
        "noise_floor_rms": round(noise_floor_rms, 6),
        "noise_floor_dbfs": round(rms_to_dbfs(noise_floor_rms), 2),
        "speech_rms": round(speech_rms, 6),
        "speech_rms_dbfs": round(speech_rms_dbfs, 2),
        "speech_ratio": round(speech_ratio, 4),
        "speech_duration_s": round(speech_duration_s, 3),
        "estimated_snr_db": round(estimated_snr_db, 2),
        "snr_reliable": snr_reliable,
        "high_freq_energy_ratio": round(high_freq_ratio, 6),
        "echo_detected": echo_info["echo_detected"],
        "double_talk_suspected": echo_info["double_talk_suspected"],
        "echo_corr": echo_info.get("echo_corr", 0.0),
        "browser_processing_active": bool(browser_processing_active),
        "webrtc_concealed_ratio": round(float(webrtc_concealed_ratio), 4),
        "webrtc_packets_lost_delta": int(webrtc_packets_lost_delta),
        "is_padded": bool(is_padded),
        "quality_flags": flags,
        "degraded_quality": degraded_quality,
        "quality_score": quality_score,
    }
