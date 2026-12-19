import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audio.preprocessing import convert_to_wav, decode_audio_with_pyav

try:
    import torch
    import torchaudio.functional as _ta_F
except Exception:  # pragma: no cover - optional fallback if torchaudio unavailable
    torch = None
    _ta_F = None


TARGET_SAMPLE_RATE = 16000
_EPS = 1e-8


def _rms_to_dbfs(rms: float) -> float:
    return float(20.0 * math.log10(max(float(rms), 1e-6)))


def _sanitize_and_mono(audio: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Ensure 1D finite float32 mono waveform and report original channel count.
    Guards against stereo-to-mono sign cancellation: if two channels are strongly
    anti-correlated (phase-inverted, r < -0.5), selects the stronger active
    channel instead of summing opposing phases to zero.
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
        else:
            # Check for phase-inverted stereo cancellation before averaging
            c0 = ch_major[0]
            c1 = ch_major[1]
            e0 = float(np.dot(c0, c0))
            e1 = float(np.dot(c1, c1))
            if orig_channels == 2 and e0 > 1e-10 and e1 > 1e-10:
                corr = float(np.dot(c0, c1)) / math.sqrt(e0 * e1)
                if corr < -0.5:
                    # Anti-phase stereo: average with inverted c1 to avoid cancellation
                    arr = 0.5 * (c0 - c1)
                else:
                    arr = 0.5 * (c0 + c1)
            else:
                arr = np.mean(ch_major, axis=0, dtype=np.float32)
    else:
        arr = arr.astype(np.float32, copy=False)

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    else:
        arr = arr.astype(np.float32, copy=False)

    return arr, max(1, orig_channels)


def resample_to_16k(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    """
    High-fidelity anti-aliased resample to 16 kHz float32.

    Uses wide-passband Kaiser-windowed sinc resampling (torchaudio, width=64,
    rolloff=0.99) when available so 6.5-7.9 kHz human voice harmonics are
    preserved without creating a neural-vocoder-like spectral cliff. Falls back
    to high-order scipy polyphase Kaiser-14 resampling if torchaudio is absent.
    """
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    arr = np.asarray(audio, dtype=np.float32)
    if sr == TARGET_SAMPLE_RATE or len(arr) == 0:
        return arr.astype(np.float32, copy=False), TARGET_SAMPLE_RATE

    if _ta_F is not None and torch is not None:
        with torch.inference_mode():
            t_in = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
            t_out = _ta_F.resample(
                t_in,
                orig_freq=sr,
                new_freq=TARGET_SAMPLE_RATE,
                lowpass_filter_width=64,
                rolloff=0.99,
            )
            return t_out.numpy().astype(np.float32, copy=False), TARGET_SAMPLE_RATE

    gcd = math.gcd(sr, TARGET_SAMPLE_RATE)
    up = TARGET_SAMPLE_RATE // gcd
    down = sr // gcd
    resampled = resample_poly(arr, up, down, window=("kaiser", 14.0)).astype(np.float32)
    return resampled, TARGET_SAMPLE_RATE


def condition_waveform(
    audio: np.ndarray,
    remove_dc: bool = True,
    normalize_level: bool = False,
    normalize_mode: str = "deadband",
    target_dbfs: float = -20.0,
    quiet_threshold_dbfs: float = -30.0,
    loud_threshold_dbfs: float = -8.0,
    max_boost_db: float = 18.0,
    min_active_dbfs: float = -55.0,
) -> np.ndarray:
    """
    Clean a 16 kHz mono float32 waveform before VAD / DF-Arena 1B inference:
    - Sanitize NaN/Inf values
    - Remove DC offset (eliminates low-frequency mic bias without altering spectral timbre)
    - Deadband level conditioning (when normalize_level=True and normalize_mode='deadband'):
      leaves normal-level speech (-30..-8 dBFS) completely untouched (no double normalization!),
      gently lifts abnormally quiet speech (< -30 dBFS -> -24 dBFS, never lifting silence),
      and safely attenuates overly hot/clipping audio (> -8 dBFS or peak > 0.98).
    """
    if len(audio) == 0:
        return np.empty(0, dtype=np.float32)

    x = np.nan_to_num(audio.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)

    if remove_dc:
        dc = float(np.mean(x))
        if abs(dc) > 1e-6:
            x = x - dc

    if normalize_level:
        active = x[np.abs(x) > 0.002]
        cur_rms = (
            float(np.sqrt(np.mean(active * active)))
            if len(active) >= 400
            else float(np.sqrt(np.mean(x * x)))
        )
        cur_dbfs = _rms_to_dbfs(cur_rms)
        if cur_dbfs >= min_active_dbfs and cur_rms >= 1e-5:
            should_scale = (
                normalize_mode != "deadband"
                or cur_dbfs < quiet_threshold_dbfs
                or cur_dbfs > loud_threshold_dbfs
            )
            if should_scale:
                target_rms = 10.0 ** (target_dbfs / 20.0)
                max_gain = 10.0 ** (max_boost_db / 20.0)
                gain = min(max_gain, max(0.15, target_rms / cur_rms))
                x = x * gain

    peak = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
    if peak > 0.98:
        x = x * (0.98 / peak)

    return x.astype(np.float32, copy=False)


def estimate_noise_floor_rms(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> float:
    """Estimate background noise floor RMS from the 15th-percentile 50 ms frame RMS."""
    frame_n = max(1, int(sample_rate * 0.05))
    n_frames = len(audio) // frame_n
    if n_frames < 4:
        return float(np.sqrt(np.mean(audio * audio))) if len(audio) > 0 else 0.0
    frames = audio[: n_frames * frame_n].reshape(n_frames, frame_n)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    return float(np.percentile(frame_rms, 15))


def analyze_audio_quality(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    speech_segments: list[dict] | None = None,
    speech_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute acoustic quality diagnostics for logging and uncertainty weighting.
    IMPORTANT: Compressed, narrowband, or noisy audio is NEVER treated as spoof
    evidence — these metrics are used strictly to gate invalid/silent windows
    and attenuate confidence toward UNCERTAIN when input quality is severely degraded.
    """
    n = len(audio)
    duration_s = n / float(max(1, sample_rate))
    if n == 0:
        return {
            "duration_s": 0.0,
            "num_samples": 0,
            "rms": 0.0,
            "rms_dbfs": -120.0,
            "peak": 0.0,
            "peak_dbfs": -120.0,
            "clipping_ratio": 0.0,
            "zero_fraction": 1.0,
            "noise_floor_rms": 0.0,
            "noise_floor_dbfs": -120.0,
            "speech_rms": 0.0,
            "speech_rms_dbfs": -120.0,
            "speech_ratio": 0.0,
            "speech_duration_s": 0.0,
            "estimated_snr_db": 0.0,
            "high_freq_energy_ratio": 0.0,
            "quality_flags": ["empty"],
            "degraded_quality": True,
            "quality_score": 0.0,
        }

    x = audio.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clipping_ratio = float(np.mean(np.abs(x) >= 0.99))
    zero_fraction = float(np.mean(np.abs(x) < 1e-6))
    noise_floor_rms = estimate_noise_floor_rms(x, sample_rate)

    if speech_mask is not None and len(speech_mask) == n:
        active_mask = np.asarray(speech_mask, dtype=np.bool_)
        speech_samples = int(np.sum(active_mask))
        speech_ratio = min(1.0, speech_samples / float(n))
        speech_duration_s = speech_samples / float(max(1, sample_rate))
        speech_rms = float(np.sqrt(np.mean(x[active_mask] ** 2))) if speech_samples > 0 else 0.0
    elif speech_segments is not None:
        speech_samples = 0
        speech_sq_sum = 0.0
        for seg in speech_segments:
            s = max(0, min(n, int(seg["start"])))
            e = max(s, min(n, int(seg["end"])))
            if e > s:
                seg_audio = x[s:e]
                speech_samples += len(seg_audio)
                speech_sq_sum += float(np.sum(seg_audio * seg_audio))
        speech_ratio = min(1.0, speech_samples / float(n))
        speech_duration_s = speech_samples / float(max(1, sample_rate))
        speech_rms = math.sqrt(speech_sq_sum / speech_samples) if speech_samples > 0 else 0.0
    else:
        frame_len = max(1, int(round(0.02 * sample_rate)))
        n_frames = max(1, n // frame_len)
        frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        thresh = max(0.005, noise_floor_rms * 2.5)
        active_frames = frame_rms > thresh
        speech_samples = int(np.sum(active_frames)) * frame_len
        speech_ratio = min(1.0, speech_samples / float(n))
        speech_duration_s = speech_samples / float(max(1, sample_rate))
        if np.any(active_frames):
            speech_rms = float(np.sqrt(np.mean(frames[active_frames] ** 2)))
        else:
            speech_rms = 0.0

    # Estimate SNR against background noise floor
    if speech_rms < 1e-5:
        estimated_snr_db = 0.0
    elif noise_floor_rms < 1e-5:
        estimated_snr_db = 40.0
    else:
        estimated_snr_db = max(
            -5.0,
            min(45.0, 20.0 * math.log10((speech_rms + _EPS) / (noise_floor_rms + _EPS))),
        )

    # Spectral bandwidth ratio (3.5-7.5 kHz vs 0.1-7.5 kHz) — diagnostic only
    high_freq_ratio = 0.0
    if n >= 512 and rms >= 1e-5:
        # Analyze up to 4 seconds for fast O(N log N) FFT
        spec_slice = x[: min(n, sample_rate * 4)]
        window = np.hanning(len(spec_slice)).astype(np.float32)
        power = np.abs(np.fft.rfft(spec_slice * window)) ** 2
        freqs = np.fft.rfftfreq(len(spec_slice), d=1.0 / sample_rate)
        band_total = float(np.sum(power[(freqs >= 100.0) & (freqs <= 7500.0)]))
        band_high = float(np.sum(power[(freqs >= 3500.0) & (freqs <= 7500.0)]))
        if band_total > 0.0:
            high_freq_ratio = band_high / band_total

    flags: list[str] = []
    quality_score = 1.0

    if speech_ratio < 0.35:
        flags.append("low_speech_ratio")
        quality_score *= 0.55
    elif speech_ratio < 0.55:
        flags.append("moderate_pauses")
        quality_score *= 0.85

    if estimated_snr_db < 8.0 and noise_floor_rms >= 5e-4:
        flags.append("very_low_snr")
        quality_score *= 0.50
    elif estimated_snr_db < 14.0 and noise_floor_rms >= 5e-4:
        flags.append("moderate_noise")
        quality_score *= 0.80

    if clipping_ratio > 0.02:
        flags.append("heavy_clipping")
        quality_score *= 0.60
    elif clipping_ratio > 0.005:
        flags.append("mild_clipping")
        quality_score *= 0.88

    if zero_fraction > 0.20:
        flags.append("high_zero_dropout")
        quality_score *= 0.60

    rms_dbfs = _rms_to_dbfs(rms)
    speech_rms_dbfs = _rms_to_dbfs(speech_rms)
    if speech_rms_dbfs < -42.0 and speech_samples > 0:
        flags.append("very_quiet")
        quality_score *= 0.70

    if high_freq_ratio < 0.003 and speech_rms >= 1e-3:
        flags.append("narrowband_or_heavy_compression")
        quality_score *= 0.85

    quality_score = max(0.1, min(1.0, round(quality_score, 4)))
    degraded_quality = quality_score < 0.65 or any(
        f in flags for f in ("very_low_snr", "heavy_clipping", "low_speech_ratio", "high_zero_dropout")
    )

    return {
        "duration_s": round(duration_s, 3),
        "num_samples": n,
        "rms": round(rms, 6),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak": round(peak, 6),
        "peak_dbfs": round(_rms_to_dbfs(peak), 2),
        "clipping_ratio": round(clipping_ratio, 6),
        "zero_fraction": round(zero_fraction, 6),
        "noise_floor_rms": round(noise_floor_rms, 6),
        "noise_floor_dbfs": round(_rms_to_dbfs(noise_floor_rms), 2),
        "speech_rms": round(speech_rms, 6),
        "speech_rms_dbfs": round(speech_rms_dbfs, 2),
        "speech_ratio": round(speech_ratio, 4),
        "speech_duration_s": round(speech_duration_s, 3),
        "estimated_snr_db": round(estimated_snr_db, 2),
        "high_freq_energy_ratio": round(high_freq_ratio, 6),
        "quality_flags": flags,
        "degraded_quality": degraded_quality,
        "quality_score": quality_score,
    }


def extract_natural_speech(
    audio: np.ndarray,
    speech_segments: list[dict],
    sample_rate: int = TARGET_SAMPLE_RATE,
    pad_ms: float = 120.0,
    max_preserved_pause_ms: float = 450.0,
    crossfade_ms: float = 20.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Extract speech while preserving natural intra-utterance pauses and smooth
    onset/offset acoustic context.

    Why: Hard-splicing tightly cropped VAD segments removes breath/onset/offset
    boundaries and introduces step discontinuities that both destabilize human
    VoIP predictions and degrade DF-Arena 1B recall on synthetic speech.
    """
    n = len(audio)
    if n == 0 or not speech_segments:
        return np.empty(0, dtype=np.float32), {
            "raw_speech_samples": 0,
            "merged_regions": 0,
            "crossfade_joins": 0,
            "speech_ratio": 0.0,
        }

    raw_speech_samples = 0
    pad_samples = int(round(sample_rate * pad_ms / 1000.0))
    max_gap_samples = int(round(sample_rate * max_preserved_pause_ms / 1000.0))

    merged: list[list[int]] = []
    for seg in speech_segments:
        raw_s = max(0, min(n, int(seg["start"])))
        raw_e = max(raw_s, min(n, int(seg["end"])))
        if raw_e <= raw_s:
            continue
        raw_speech_samples += raw_e - raw_s

        s = max(0, raw_s - pad_samples)
        e = min(n, raw_e + pad_samples)
        if merged and (s - merged[-1][1]) <= max_gap_samples:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    if not merged:
        return np.empty(0, dtype=np.float32), {
            "raw_speech_samples": 0,
            "merged_regions": 0,
            "crossfade_joins": 0,
            "speech_ratio": 0.0,
        }

    x = audio.astype(np.float32, copy=False)
    if len(merged) == 1:
        s, e = merged[0]
        extracted = x[s:e].copy()
        crossfade_joins = 0
    else:
        cf = int(round(sample_rate * crossfade_ms / 1000.0))
        out = x[merged[0][0] : merged[0][1]].copy()
        crossfade_joins = 0
        for s, e in merged[1:]:
            nxt = x[s:e]
            if cf > 1 and len(out) > cf and len(nxt) > cf:
                t = np.linspace(0.0, math.pi, cf, dtype=np.float32)
                fade_in = 0.5 * (1.0 - np.cos(t))
                fade_out = 1.0 - fade_in
                blended = out[-cf:] * fade_out + nxt[:cf] * fade_in
                out = np.concatenate([out[:-cf], blended, nxt[cf:]])
                crossfade_joins += 1
            else:
                out = np.concatenate([out, nxt])
        extracted = out.astype(np.float32, copy=False)

    effective_speech_ratio = min(1.0, raw_speech_samples / float(max(1, len(extracted))))
    return extracted, {
        "raw_speech_samples": raw_speech_samples,
        "merged_regions": len(merged),
        "crossfade_joins": crossfade_joins,
        "speech_ratio": round(effective_speech_ratio, 4),
    }


def load_audio_with_metadata(file_path: str) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Load audio as a clean mono 16 kHz float32 waveform alongside decode metadata.
    Tries soundfile fast path -> PyAV -> librosa.
    """
    try:
        raw_audio, orig_sr = sf.read(file_path, dtype="float32", always_2d=False)
        mono, orig_channels = _sanitize_and_mono(raw_audio)
        orig_dur = len(mono) / float(max(1, int(orig_sr)))
        resampled, sr = resample_to_16k(mono, int(orig_sr))
        meta = {
            "orig_sample_rate": int(orig_sr),
            "orig_channels": orig_channels,
            "orig_duration_s": round(orig_dur, 4),
            "decode_backend": "soundfile",
        }
        return resampled, sr, meta
    except Exception:
        pass

    try:
        return decode_audio_with_pyav(file_path, TARGET_SAMPLE_RATE)
    except Exception:
        pass

    import librosa

    audio, sample_rate = librosa.load(
        file_path,
        sr=TARGET_SAMPLE_RATE,
        mono=True,
    )
    mono, _ = _sanitize_and_mono(audio)
    meta = {
        "orig_sample_rate": int(sample_rate),
        "orig_channels": 1,
        "orig_duration_s": round(len(mono) / float(max(1, int(sample_rate))), 4),
        "decode_backend": "librosa",
    }
    return mono, int(sample_rate), meta


def load_audio(file_path: str) -> tuple[np.ndarray, int]:
    """
    Load audio as a mono floating-point waveform at 16 kHz.
    Backward-compatible wrapper around load_audio_with_metadata.
    """
    audio, sample_rate, _ = load_audio_with_metadata(file_path)
    return audio, sample_rate


def decode_and_prepare_audio_with_metadata(
    input_path: str,
    input_suffix: str,
    remove_dc: bool = True,
    normalize_level: bool = False,
    target_dbfs: float = -20.0,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Single shared audio preparation pipeline for upload (/api/detect),
    live microphone, and VoIP (/api/live-detect):
    decode -> mono mix -> anti-aliased resample (once) -> 16 kHz float32 -> DC cleanup.

    Returns (audio, sample_rate, metadata).
    """
    suffix = (input_suffix or "").lower()
    wav_path = None
    try:
        if suffix in (".wav", ".flac", ".ogg"):
            try:
                sf.info(input_path)
                audio, sr, meta = load_audio_with_metadata(input_path)
            except Exception:
                try:
                    audio, sr, meta = decode_audio_with_pyav(input_path, TARGET_SAMPLE_RATE)
                except Exception:
                    wav_path = convert_to_wav(input_path)
                    audio, sr, meta = load_audio_with_metadata(wav_path)
                    meta["decode_backend"] = "ffmpeg->soundfile"
        else:
            # Prefer in-process PyAV for WebM/Opus/MP3/M4A/AAC (fast, zero temp WAV, no PATH dependency)
            try:
                audio, sr, meta = decode_audio_with_pyav(input_path, TARGET_SAMPLE_RATE)
            except Exception:
                wav_path = convert_to_wav(input_path)
                audio, sr, meta = load_audio_with_metadata(wav_path)
                meta["decode_backend"] = "ffmpeg->soundfile"

        dc_offset = float(np.mean(audio)) if len(audio) > 0 else 0.0
        audio = condition_waveform(
            audio,
            remove_dc=remove_dc,
            normalize_level=normalize_level,
            target_dbfs=target_dbfs,
        )
        meta["sample_rate"] = int(sr)
        meta["channels"] = 1
        meta["prepared_duration_s"] = round(len(audio) / float(max(1, int(sr))), 4)
        meta["dc_offset"] = round(dc_offset, 6)
        return audio, int(sr), meta
    finally:
        if wav_path:
            Path(wav_path).unlink(missing_ok=True)


def decode_native_audio_with_metadata(
    input_path: str,
    input_suffix: str,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Decode audio to 1D finite float32 mono at its NATIVE sample rate (without
    resampling or DC removal yet). Used by streaming live/VoIP sessions so the
    rolling ring buffer can be resampled continuously in one pass with zero
    per-chunk FIR edge transients or DC step discontinuities.
    """
    suffix = (input_suffix or "").lower()
    wav_path = None
    try:
        if suffix in (".wav", ".flac", ".ogg"):
            try:
                raw_audio, orig_sr = sf.read(input_path, dtype="float32", always_2d=False)
                mono, orig_channels = _sanitize_and_mono(raw_audio)
                sr = int(orig_sr)
                meta = {
                    "orig_sample_rate": sr,
                    "sample_rate": sr,
                    "orig_channels": orig_channels,
                    "channels": 1,
                    "orig_duration_s": round(len(mono) / float(max(1, sr)), 4),
                    "prepared_duration_s": round(len(mono) / float(max(1, sr)), 4),
                    "decode_backend": "soundfile-native",
                }
                return mono, sr, meta
            except Exception:
                pass

        # Fallback for WebM/Opus/MP3/M4A/AAC -> decode via PyAV/ffmpeg at 16 kHz
        try:
            audio, sr, meta = decode_audio_with_pyav(input_path, TARGET_SAMPLE_RATE)
        except Exception:
            wav_path = convert_to_wav(input_path)
            audio, sr, meta = load_audio_with_metadata(wav_path)
            meta["decode_backend"] = "ffmpeg->soundfile"
        meta["sample_rate"] = int(sr)
        meta["channels"] = 1
        meta["prepared_duration_s"] = round(len(audio) / float(max(1, int(sr))), 4)
        return audio, int(sr), meta
    finally:
        if wav_path:
            Path(wav_path).unlink(missing_ok=True)


def decode_native_audio_bytes_with_metadata(
    payload: bytes,
    input_suffix: str,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Decode audio bytes directly in memory to 1D finite float32 mono at its NATIVE
    sample rate (zero temp files / zero disk I/O for WAV/FLAC/OGG/PyAV streams).
    Falls back to a temporary file only if ffmpeg conversion is required.
    """
    import io
    import tempfile

    suffix = (input_suffix or "").lower()
    if suffix in (".wav", ".flac", ".ogg"):
        try:
            raw_audio, orig_sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
            mono, orig_channels = _sanitize_and_mono(raw_audio)
            sr = int(orig_sr)
            meta = {
                "orig_sample_rate": sr,
                "sample_rate": sr,
                "orig_channels": orig_channels,
                "channels": 1,
                "orig_duration_s": round(len(mono) / float(max(1, sr)), 4),
                "prepared_duration_s": round(len(mono) / float(max(1, sr)), 4),
                "decode_backend": "soundfile-memory",
            }
            return mono, sr, meta
        except Exception:
            pass

    # Try in-memory PyAV decode before touching disk
    try:
        import av

        container = av.open(io.BytesIO(payload))
        try:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise RuntimeError("No audio stream found in container")
            orig_sr = int(stream.rate or TARGET_SAMPLE_RATE)
            orig_channels = int(stream.channels or 1)
            resampler = av.audio.resampler.AudioResampler(
                format="flt",
                layout="mono",
                rate=TARGET_SAMPLE_RATE,
            )
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
        finally:
            container.close()

        audio = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float32)
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        meta = {
            "orig_sample_rate": orig_sr,
            "sample_rate": TARGET_SAMPLE_RATE,
            "orig_channels": orig_channels,
            "channels": 1,
            "orig_duration_s": round(len(audio) / float(TARGET_SAMPLE_RATE), 4),
            "prepared_duration_s": round(len(audio) / float(TARGET_SAMPLE_RATE), 4),
            "decode_backend": "pyav-memory",
        }
        return audio, TARGET_SAMPLE_RATE, meta
    except Exception:
        pass

    # Final fallback: write temp file for ffmpeg
    temp_input = tempfile.NamedTemporaryFile(suffix=suffix or ".webm", delete=False)
    input_path = temp_input.name
    try:
        temp_input.write(payload)
        temp_input.close()
        return decode_native_audio_with_metadata(input_path, suffix)
    finally:
        if not temp_input.closed:
            temp_input.close()
        Path(input_path).unlink(missing_ok=True)


def decode_and_prepare_audio(input_path: str, input_suffix: str) -> tuple[np.ndarray, int]:
    """
    Backward-compatible shared audio preparation entry point returning (audio, sample_rate).
    """
    audio, sample_rate, _ = decode_and_prepare_audio_with_metadata(input_path, input_suffix)
    return audio, sample_rate
