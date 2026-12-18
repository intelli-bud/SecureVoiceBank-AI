import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.callshield import router as callshield_router
from api.detection import router as detection_router
from api.live_detection import router as live_detection_router
from api.signaling import router as signaling_router
from config import (
    get_cors_origins,
    get_service_status,
    get_webrtc_ice_servers,
    validate_startup_config,
)
from models.shared import detector
from utils.logging_utils import log_diagnostic

# Fail fast on malformed environment variables before accepting requests
_startup_config = validate_startup_config()
log_diagnostic(
    "startup_config_validated",
    cors_origins=_startup_config["cors_origins"],
    ice_servers_count=_startup_config["ice_servers_count"],
    device_config=_startup_config["device_config"],
    rate_limit_enabled=_startup_config["rate_limits"]["enabled"],
    services=_startup_config["services"],
)

app = FastAPI(
    title="SecureVoiceBank",
    description="SecureVoiceBank AI-Powered Voice Cloning Detection System",
    version="0.2.0",
)

# ============================================================
# CORS (configured via SVB_CORS_ORIGINS env allowlist)
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log_diagnostic(
        "unhandled_server_error",
        level=logging.ERROR,
        path=str(request.url.path),
        method=request.method,
        error_type=type(exc).__name__,
        error=str(exc),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred."},
    )


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "service": "SecureVoiceBank backend",
        "model": detector.get_runtime_info(),
        "services": get_service_status(),
    }


@app.get("/api/webrtc/ice-servers")
async def webrtc_ice_servers():
    """Return configured STUN/TURN ICE servers for VoIP WebRTC sessions."""
    return {
        "iceServers": get_webrtc_ice_servers(),
    }


@app.get("/")
def root():
    return {
        "project": "SecureVoiceBank",
        "status": "running",
        "message": "Voice detection backend is online",
    }


app.include_router(detection_router, prefix="/api")
app.include_router(callshield_router)
app.include_router(signaling_router)
app.include_router(live_detection_router, prefix="/api")
