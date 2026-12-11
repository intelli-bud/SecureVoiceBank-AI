import threading
import torch
from silero_vad import load_silero_vad, get_speech_timestamps


# Load the VAD model once when the backend starts.
model = load_silero_vad()
_vad_lock = threading.Lock()


def detect_speech(
    audio: torch.Tensor,
    threshold: float = 0.5,
    sampling_rate: int = 16000,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 250,
    speech_pad_ms: int = 100,
):
    """
    Detect speech regions in a 16 kHz audio waveform.

    Preserves natural short intra-utterance pauses (min_silence_duration_ms)
    and onset/offset margins (speech_pad_ms) so downstream antispoofing
    inference does not receive hard-spliced, pause-stripped vocal fragments.

    Returns a list of speech segments containing start and end sample positions.
    """
    if isinstance(audio, torch.Tensor):
        tensor = audio
    else:
        tensor = torch.as_tensor(audio, dtype=torch.float32)

    if tensor.numel() == 0:
        return []

    # Silero VAD holds mutable RNN state internally and resets it per call,
    # so serialize calls across worker threads for thread safety.
    with _vad_lock, torch.inference_mode():
        speech_timestamps = get_speech_timestamps(
            tensor,
            model,
            sampling_rate=sampling_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )

    return speech_timestamps
