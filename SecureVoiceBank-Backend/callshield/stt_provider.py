from abc import ABC, abstractmethod


class STTProvider(ABC):
    """
    Common interface for CallShield speech-to-text providers.

    Register the transcript callback before starting the session. Stream PCM
    chunks in capture order and stop the session when the stream ends. The
    provider may deliver updates from a worker thread.
    """

    @abstractmethod
    def start(self):
        """
        Start the STT session.
        """
        raise NotImplementedError

    @abstractmethod
    def send_audio(self, audio_bytes: bytes):
        """
        Send raw PCM audio to the STT provider.
        """
        raise NotImplementedError

    @abstractmethod
    def stop(self):
        """
        Stop the STT session.
        """
        raise NotImplementedError

    @abstractmethod
    def set_transcript_callback(self, callback):
        """
        Register callback(text, is_final) for transcript updates.

        Interim text can change. A true is_final marks a completed segment,
        which can be followed by more segments in the same session.
        """
        raise NotImplementedError