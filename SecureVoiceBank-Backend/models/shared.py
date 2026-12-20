from models.inference_service import (
    InferenceQueueFullError,
    InferenceService,
    ModelUnavailableError,
)

print("INITIALIZING SHARED SecureVoiceBank AI INFERENCE SERVICE")

inference_service = InferenceService()
detector = inference_service.detector

print(
    f"SHARED SecureVoiceBank AI INFERENCE SERVICE: status={inference_service.status} "
    f"device={detector.device if detector else 'none'}"
)
