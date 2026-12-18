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


def log_diagnostic(event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Emit a single-line structured JSON diagnostic record."""
    logger = get_voice_logger()
    payload = {"event": event, **fields}
    try:
        message = json.dumps(payload, default=str, separators=(",", ":"))
    except Exception:
        message = f"event={event} fields={fields!r}"
    logger.log(level, message)
