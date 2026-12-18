import json
import logging
import os
from typing import Any


_LOGGER_NAME = "securevoicebank.voice_detection"


def get_voice_logger() -> logging.Logger:
    """
    Return the structured diagnostic logger for SecureVoiceBank voice authenticity
    detection (audio preprocessing, VAD/windowing, DF-Arena 1B inference,
    temporal aggregation, and error telemetry).
    """
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    level_name = os.getenv("SVB_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)
    return logger


from utils.security import sanitize_secret_text


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, str):
        return sanitize_secret_text(val, max_len=320)
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_value(v) for v in val]
    return val


def log_diagnostic(event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Emit a single-line structured JSON diagnostic record (secrets redacted)."""
    logger = get_voice_logger()
    payload = {"event": event, **{k: _sanitize_value(v) for k, v in fields.items()}}
    try:
        message = json.dumps(payload, default=str, separators=(",", ":"))
    except Exception:
        message = sanitize_secret_text(f"event={event}")
    logger.log(level, message)
