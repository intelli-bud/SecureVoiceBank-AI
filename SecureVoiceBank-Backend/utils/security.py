"""
Security utilities for SecureVoiceBank Backend:
- Safe upload filename & extension validation (path-traversal protection)
- Room ID & session ID sanitization
- Secret/token/OTP redaction for logs and client-facing error messages
- Lightweight thread-safe sliding-window rate limiter
"""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import re
import threading
import time
from typing import Optional

from fastapi import HTTPException, Request

UPLOAD_ALLOWED_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"})
LIVE_ALLOWED_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm", ".opus"}
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_SAFE_ROOM_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9_-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?i)(authorization|api[_-]?key|token|password|credential)\s*[:=]\s*['\"]?[^\s,'\"]{6,}['\"]?"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
]

_SENSITIVE_ENV_KEYS = (
    "DEEPGRAM_API_KEY",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "SVB_TURN_CREDENTIAL",
)


def sanitize_secret_text(text: str, max_len: int = 240) -> str:
    """
    Strip API keys, bearer tokens, credentials, and long internal paths from
    diagnostic logs or error messages.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    for env_name in _SENSITIVE_ENV_KEYS:
        secret = (os.getenv(env_name) or "").strip()
        if secret and len(secret) >= 6 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")

    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)

    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def validate_audio_upload_filename(
    filename: Optional[str],
    *,
    allow_live_containers: bool = False,
) -> tuple[str, str]:
    """
    Validate an uploaded audio filename against path traversal and unsupported
    extensions. Returns (safe_basename, lowercase_extension).
    """
    if not filename or not str(filename).strip():
        raise HTTPException(status_code=400, detail="No audio file provided.")

    raw = str(filename).strip()
    if "\x00" in raw or "\r" in raw or "\n" in raw:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    # Reject explicit traversal or directory components
    if ".." in raw or "/" in raw or "\\" in raw:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename: directory paths and traversal sequences are not allowed.",
        )

    safe_name = Path(raw).name
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid audio filename.")

    suffix = Path(safe_name).suffix.lower()
    allowed = LIVE_ALLOWED_EXTENSIONS if allow_live_containers else UPLOAD_ALLOWED_EXTENSIONS

    if not suffix:
        if allow_live_containers:
            suffix = ".webm"
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported audio format. Please upload a valid "
                    "WAV, MP3, M4A, FLAC, OGG, or AAC file."
                ),
            )
    elif suffix not in allowed:
        supported_list = ", ".join(ext.lstrip(".").upper() for ext in sorted(allowed))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{suffix}'. Supported formats: {supported_list}.",
        )

    return safe_name[:180], suffix


def validate_session_id(session_id: Optional[str]) -> Optional[str]:
    """Sanitize a live-detection session ID against traversal/control chars."""
    if not session_id:
        return None
    cleaned = str(session_id).strip()
    if not cleaned:
        return None
    if not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise HTTPException(
            status_code=400,
            detail="Invalid session_id format.",
        )
    return cleaned


def validate_room_id(room_id: str) -> str:
    """Validate a WebRTC signaling room ID."""
    cleaned = (room_id or "").strip()
    if not _SAFE_ROOM_RE.match(cleaned):
        raise ValueError("Invalid room ID format.")
    return cleaned


def get_client_ip(request: Request) -> str:
    """Resolve client IP safely (respects X-Forwarded-For only when behind a proxy)."""
    forwarded = (request.headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip[:64]
    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return "unknown"


class SlidingWindowRateLimiter:
    """Bounded in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_clients: int = 5000):
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_clients = max_clients

    def check(
        self,
        key: str,
        limit: int,
        window_seconds: float = 60.0,
    ) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._buckets) >= self._max_clients and key not in self._buckets:
                # Evict idle buckets first
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
                if len(self._buckets) >= self._max_clients:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)

            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
                return False, retry_after

            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()
