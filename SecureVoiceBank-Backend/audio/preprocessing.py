import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


TARGET_SAMPLE_RATE = 16000


def _resolve_ffmpeg() -> str | None:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    exe_dir = Path(sys.executable).resolve().parent
    for candidate_name in ("ffmpeg", "ffmpeg.exe"):
        env_ffmpeg = exe_dir / candidate_name
        if env_ffmpeg.exists():
            return str(env_ffmpeg)

    return None


def decode_audio_with_pyav(
    input_path: str,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Decode any FFmpeg-supported container/codec (WebM/Opus, OGG, MP3, M4A, AAC,
    FLAC, WAV) in-memory using PyAV -> mono 16 kHz float32 waveform.
    """
    import av

    container = av.open(str(input_path))
    try:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError("No audio stream found in input file.")

        stream = audio_streams[0]
        orig_sr = int(stream.rate or 0)
        orig_channels = int(stream.channels or 1)

        # Decode at native channel layout first so anti-phase stereo cancellation
        # can be detected before mono downmixing and resampling.
        resampler = av.audio.resampler.AudioResampler(
            format="flt",
            rate=target_sample_rate,
        )

        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            if orig_sr <= 0 and frame.sample_rate:
                orig_sr = int(frame.sample_rate)
            if orig_channels <= 0 and frame.layout:
                orig_channels = int(frame.layout.nb_channels)
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.size > 0:
                    # PyAV planar 'flt' returns (channels, samples) or (1, samples*channels) for packed
                    if arr.ndim == 2 and arr.shape[0] == 1 and orig_channels > 1 and arr.shape[1] % orig_channels == 0:
                        arr = arr.reshape(-1, orig_channels).T
                    chunks.append(arr.astype(np.float32, copy=False))

        # Flush resampler tail
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            if arr.size > 0:
                if arr.ndim == 2 and arr.shape[0] == 1 and orig_channels > 1 and arr.shape[1] % orig_channels == 0:
                    arr = arr.reshape(-1, orig_channels).T
                chunks.append(arr.astype(np.float32, copy=False))
    finally:
        container.close()

    if not chunks:
        audio = np.empty(0, dtype=np.float32)
    else:
        combined = np.concatenate(chunks, axis=-1)
        if combined.ndim == 2 and combined.shape[0] == 2:
            c0, c1 = combined[0], combined[1]
            e0 = float(np.dot(c0, c0))
            e1 = float(np.dot(c1, c1))
            if e0 > 1e-10 and e1 > 1e-10 and (float(np.dot(c0, c1)) / np.sqrt(e0 * e1)) < -0.5:
                audio = (0.5 * (c0 - c1)).astype(np.float32)
            else:
                audio = (0.5 * (c0 + c1)).astype(np.float32)
        elif combined.ndim == 2:
            audio = np.mean(combined, axis=0, dtype=np.float32)
        else:
            audio = combined.reshape(-1).astype(np.float32, copy=False)

    orig_duration_s = len(audio) / float(target_sample_rate) if target_sample_rate > 0 else 0.0
    metadata = {
        "orig_sample_rate": orig_sr or target_sample_rate,
        "orig_channels": max(1, orig_channels),
        "orig_duration_s": round(orig_duration_s, 4),
        "decode_backend": "pyav",
    }
    return audio, int(target_sample_rate), metadata


def convert_to_wav(input_path: str) -> str:
    """
    Convert an input audio file to:
    - WAV
    - mono
    - 16 kHz
    - PCM 16-bit

    Uses the system ffmpeg CLI when available, and falls back transparently to
    PyAV (in-process FFmpeg libraries) when no external ffmpeg binary exists.
    """
    input_file = Path(input_path)

    output_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False,
    )
    output_path = output_file.name
    output_file.close()

    ffmpeg_bin = _resolve_ffmpeg()
    if ffmpeg_bin is not None:
        command = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_file),
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            output_path,
        ]
        try:
            subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )
            return output_path
        except subprocess.CalledProcessError as error:
            stderr_text = (error.stderr or b"").decode("utf-8", errors="ignore").strip()
            # Try PyAV fallback before failing
            try:
                audio, sr, _ = decode_audio_with_pyav(str(input_file), TARGET_SAMPLE_RATE)
                if len(audio) == 0:
                    raise RuntimeError("Decoded audio is empty.")
                sf.write(output_path, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
                return output_path
            except Exception:
                Path(output_path).unlink(missing_ok=True)
                raise RuntimeError(
                    f"ffmpeg audio conversion failed: {stderr_text or error}"
                ) from error
        except Exception:
            Path(output_path).unlink(missing_ok=True)
            raise

    # No external ffmpeg CLI binary found: decode via PyAV directly.
    try:
        audio, sr, _ = decode_audio_with_pyav(str(input_file), TARGET_SAMPLE_RATE)
        if len(audio) == 0:
            raise RuntimeError("Decoded audio is empty.")
        sf.write(output_path, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")
        return output_path
    except Exception as pyav_error:
        Path(output_path).unlink(missing_ok=True)
        raise RuntimeError(f"Audio conversion failed: {pyav_error}") from pyav_error
