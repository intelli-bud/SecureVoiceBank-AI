import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audio.preprocessing import convert_to_wav


TARGET_SAMPLE_RATE = 16000


def load_audio(file_path: str):
    """
    Load audio as a mono floating-point waveform
    at 16 kHz.

    Uses soundfile + polyphase resampling as a fast path
    (avoiding librosa's cold-start overhead on WAV/FLAC/OGG),
    falling back to librosa if needed.
    """

    try:
        audio, sample_rate = sf.read(file_path, dtype="float32", always_2d=False)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)

        if sample_rate != TARGET_SAMPLE_RATE and len(audio) > 0:
            gcd = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
            up = TARGET_SAMPLE_RATE // gcd
            down = int(sample_rate) // gcd
            audio = resample_poly(audio, up, down).astype(np.float32)
            sample_rate = TARGET_SAMPLE_RATE
        else:
            audio = audio.astype(np.float32, copy=False)

        return audio, int(sample_rate)
    except Exception:
        import librosa

        audio, sample_rate = librosa.load(
            file_path,
            sr=TARGET_SAMPLE_RATE,
            mono=True,
        )

        audio = audio.astype(np.float32)

        return audio, sample_rate


def decode_and_prepare_audio(input_path: str, input_suffix: str):
    """
    Single shared audio preparation pipeline for upload (/api/detect),
    live microphone, and VoIP (/api/live-detect):
    decode -> mono mix -> anti-aliased polyphase resample (once) -> 16 kHz float32.

    Standard WAV files take the direct soundfile + resample_poly fast path;
    all other formats (or non-standard WAVs) transcode once via ffmpeg to
    16 kHz mono PCM WAV and load as float32.
    """

    wav_path = None
    try:
        if (input_suffix or "").lower() == ".wav":
            try:
                sf.info(input_path)
                return load_audio(input_path)
            except Exception:
                wav_path = convert_to_wav(input_path)
                return load_audio(wav_path)
        else:
            wav_path = convert_to_wav(input_path)
            return load_audio(wav_path)
    finally:
        if wav_path:
            Path(wav_path).unlink(missing_ok=True)