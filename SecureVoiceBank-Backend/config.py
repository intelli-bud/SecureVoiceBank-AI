"""
Centralized environment configuration, validation, and runtime service discovery
for SecureVoiceBank Backend.

Design guarantees:
- All paths use pathlib.Path (no OS- or machine-specific hardcoded paths).
- Required vs optional external services are explicit and surfaced in /api/health
  without ever leaking API keys or credentials.
- Invalid configuration values fail fast at startup with clear error messages.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
ENV_PATH = BACKEND_DIR / ".env"

# Load backend .env if present (never overrides explicitly exported process env vars)
load_dotenv(ENV_PATH, override=False)

DEFAULT_DEV_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5175",
    "http://127.0.0.1:5175",
]

DEFAULT_STUN_URLS = ["stun:stun.l.google.com:19302"]
VALID_AI_PROVIDERS = {"groq", "gemini"}
VALID_DEVICES = {"auto", "cpu", "cuda"}
VALID_DTYPES = {"auto", "fp16", "fp32"}


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r} (expected true/false).")


def _parse_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid number for {name}: {raw!r}.") from exc
    if not (min_val <= val <= max_val):
        raise ValueError(
            f"{name}={val} out of allowed range [{min_val}, {max_val}]."
        )
    return val


def _parse_int(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}.") from exc
    if not (min_val <= val <= max_val):
        raise ValueError(
            f"{name}={val} out of allowed range [{min_val}, {max_val}]."
        )
    return val


def get_cors_origins() -> list[str]:
    """
    Parse allowed CORS origins from SVB_CORS_ORIGINS (comma-separated).
    Falls back to safe localhost dev origins when unset.
    """
    raw = (os.getenv("SVB_CORS_ORIGINS") or "").strip()
    if not raw:
        return list(DEFAULT_DEV_CORS_ORIGINS)

    origins: list[str] = []
    for item in raw.split(","):
        origin = item.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*":
            raise ValueError(
                "SVB_CORS_ORIGINS cannot contain '*' when credentials are enabled; "
                "specify explicit origin URLs (e.g. https://voicebank.example.com)."
            )
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"Invalid origin in SVB_CORS_ORIGINS: {origin!r} "
                "(must be http:// or https:// with a host)."
            )
        origins.append(origin)

    if not origins:
        raise ValueError("SVB_CORS_ORIGINS was set but contained no valid origin URLs.")
    return origins


def get_webrtc_ice_servers() -> list[dict[str, Any]]:
    """
    Build WebRTC RTCPeerConnection iceServers from environment configuration:
      1. SVB_ICE_SERVERS_JSON (optional full JSON array of RTCIceServer objects)
      2. Otherwise SVB_STUN_URLS (comma-separated, defaults to Google STUN)
         plus optional SVB_TURN_URL / SVB_TURN_USERNAME / SVB_TURN_CREDENTIAL.
    """
    raw_json = (os.getenv("SVB_ICE_SERVERS_JSON") or "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"SVB_ICE_SERVERS_JSON is not valid JSON: {exc}") from exc
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("SVB_ICE_SERVERS_JSON must be a non-empty JSON array.")
        validated: list[dict[str, Any]] = []
        for idx, entry in enumerate(parsed):
            if not isinstance(entry, dict) or not entry.get("urls"):
                raise ValueError(
                    f"SVB_ICE_SERVERS_JSON[{idx}] must be an object with a 'urls' field."
                )
            validated.append(entry)
        return validated

    raw_stuns = (os.getenv("SVB_STUN_URLS") or "").strip()
    stun_urls = (
        [u.strip() for u in raw_stuns.split(",") if u.strip()]
        if raw_stuns
        else list(DEFAULT_STUN_URLS)
    )
    servers: list[dict[str, Any]] = []
    for url in stun_urls:
        if not (url.startswith("stun:") or url.startswith("stuns:")):
            raise ValueError(
                f"Invalid STUN URL in SVB_STUN_URLS: {url!r} (expected stun: or stuns:)."
            )
        servers.append({"urls": url})

    turn_raw = (os.getenv("SVB_TURN_URL") or "").strip()
    if turn_raw:
        turn_urls = [u.strip() for u in turn_raw.split(",") if u.strip()]
        for url in turn_urls:
            if not (url.startswith("turn:") or url.startswith("turns:")):
                raise ValueError(
                    f"Invalid TURN URL in SVB_TURN_URL: {url!r} (expected turn: or turns:)."
                )
        turn_entry: dict[str, Any] = {
            "urls": turn_urls[0] if len(turn_urls) == 1 else turn_urls
        }
        username = (os.getenv("SVB_TURN_USERNAME") or "").strip()
        credential = (os.getenv("SVB_TURN_CREDENTIAL") or "").strip()
        if username:
            turn_entry["username"] = username
        if credential:
            turn_entry["credential"] = credential
        servers.append(turn_entry)

    return servers


def get_upload_limits() -> dict[str, Any]:
    max_mb = _parse_float("SVB_MAX_UPLOAD_MB", 20.0, 1.0, 100.0)
    max_duration_s = _parse_float("SVB_MAX_UPLOAD_DURATION_SECONDS", 600.0, 5.0, 3600.0)
    max_live_chunk_s = _parse_float("SVB_MAX_LIVE_CHUNK_DURATION_SECONDS", 60.0, 4.0, 300.0)
    return {
        "max_upload_mb": max_mb,
        "max_upload_bytes": int(max_mb * 1024 * 1024),
        "max_upload_duration_seconds": max_duration_s,
        "max_live_chunk_duration_seconds": max_live_chunk_s,
    }


def get_rate_limit_config() -> dict[str, Any]:
    return {
        "enabled": _parse_bool("SVB_RATE_LIMIT_ENABLED", True),
        "detect_per_minute": _parse_int("SVB_RATE_LIMIT_DETECT_PER_MIN", 30, 1, 10000),
        "live_per_minute": _parse_int("SVB_RATE_LIMIT_LIVE_PER_MIN", 240, 10, 20000),
        "window_seconds": 60.0,
    }


def get_ai_retry_config() -> dict[str, Any]:
    return {
        "max_retries": _parse_int("SVB_AI_MAX_RETRIES", 2, 0, 5),
        "base_delay_s": _parse_float("SVB_AI_RETRY_BASE_DELAY_S", 0.5, 0.05, 10.0),
    }


def get_device_config() -> dict[str, str]:
    device = (os.getenv("SVB_DEVICE") or "auto").strip().lower()
    if device not in VALID_DEVICES:
        raise ValueError(
            f"Invalid SVB_DEVICE={device!r}; must be one of {sorted(VALID_DEVICES)}."
        )
    dtype = (os.getenv("SVB_MODEL_DTYPE") or "auto").strip().lower()
    if dtype not in VALID_DTYPES:
        raise ValueError(
            f"Invalid SVB_MODEL_DTYPE={dtype!r}; must be one of {sorted(VALID_DTYPES)}."
        )
    return {"device": device, "dtype": dtype}


def _find_vosk_model_dir() -> Path | None:
    env_path = (os.getenv("VOSK_MODEL_PATH") or "").strip()
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
    for candidate in (
        PROJECT_ROOT / "models_cache" / "vosk-model-small-en-us-0.15",
        Path.home() / ".cache" / "vosk" / "vosk-model-small-en-us-0.15",
    ):
        if candidate.exists():
            return candidate
    return None


def get_service_status() -> dict[str, Any]:
    """
    Report required vs optional service availability (booleans/names only,
    NEVER exposes keys, tokens, or secrets).
    """
    provider = (
        os.getenv("SCAM_AI_PROVIDER")
        or ("groq" if (os.getenv("GROQ_API_KEY") or "").strip() else "gemini")
    ).strip().lower()

    deepgram_configured = bool((os.getenv("DEEPGRAM_API_KEY") or "").strip())
    groq_configured = bool((os.getenv("GROQ_API_KEY") or "").strip())
    gemini_configured = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    vosk_available = _find_vosk_model_dir() is not None
    turn_configured = bool(
        (os.getenv("SVB_TURN_URL") or "").strip()
        or (os.getenv("SVB_ICE_SERVERS_JSON") or "").strip()
    )

    return {
        "voice_authenticity": {
            "required": True,
            "model": "DF-Arena 1B",
            "local": True,
        },
        "callshield_stt": {
            "required": False,
            "primary": "deepgram" if deepgram_configured else "unconfigured",
            "deepgram_configured": deepgram_configured,
            "local_fallback": "vosk" if vosk_available else "unavailable",
            "vosk_available": vosk_available,
        },
        "callshield_llm": {
            "required": False,
            "configured_provider": provider if provider in VALID_AI_PROVIDERS else "invalid",
            "groq_configured": groq_configured,
            "gemini_configured": gemini_configured,
            "local_fallback": "local-rules",
            "local_fallback_available": True,
        },
        "webrtc": {
            "turn_configured": turn_configured,
            "ice_server_count": len(get_webrtc_ice_servers()),
        },
    }


def validate_startup_config() -> dict[str, Any]:
    """
    Validate all backend environment settings at startup. Raises ValueError with
    clear guidance if any setting is malformed.
    """
    load_dotenv(ENV_PATH, override=False)

    cors_origins = get_cors_origins()
    ice_servers = get_webrtc_ice_servers()
    upload_limits = get_upload_limits()
    rate_limits = get_rate_limit_config()
    ai_retry = get_ai_retry_config()
    device_cfg = get_device_config()

    raw_provider = (os.getenv("SCAM_AI_PROVIDER") or "").strip().lower()
    if raw_provider and raw_provider not in VALID_AI_PROVIDERS:
        raise ValueError(
            f"Invalid SCAM_AI_PROVIDER={raw_provider!r}. "
            f"Supported providers: {sorted(VALID_AI_PROVIDERS)}."
        )

    # Validate boolean flags so typos are surfaced cleanly at startup
    _parse_bool("LOG_TRANSCRIPTS", False)
    _parse_bool("ENABLE_DEBUG_HOOKS", False)
    _parse_bool("SVB_DEBUG_DUMP_WINDOWS", False)

    # Validate strict mode if operator explicitly requires cloud keys in production
    require_cloud = _parse_bool("SVB_REQUIRE_CLOUD_KEYS", False)
    if require_cloud:
        missing: list[str] = []
        if not (os.getenv("DEEPGRAM_API_KEY") or "").strip():
            missing.append("DEEPGRAM_API_KEY")
        active_provider = raw_provider or ("groq" if (os.getenv("GROQ_API_KEY") or "").strip() else "gemini")
        if active_provider == "groq" and not (os.getenv("GROQ_API_KEY") or "").strip():
            missing.append("GROQ_API_KEY")
        elif active_provider == "gemini" and not (os.getenv("GEMINI_API_KEY") or "").strip():
            missing.append("GEMINI_API_KEY")
        if missing:
            raise ValueError(
                "SVB_REQUIRE_CLOUD_KEYS=true but required cloud API key(s) are missing: "
                + ", ".join(missing)
            )

    return {
        "cors_origins": cors_origins,
        "ice_servers_count": len(ice_servers),
        "upload_limits": upload_limits,
        "rate_limits": rate_limits,
        "ai_retry": ai_retry,
        "device_config": device_cfg,
        "services": get_service_status(),
    }
