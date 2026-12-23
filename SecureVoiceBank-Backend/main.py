"""Wire the HTTP and WebSocket routes to the process-wide inference service.

Importing models.shared initializes the service once per Python process.
Each Uvicorn worker therefore has its own service, model state and live
session count. Health checks describe the worker handling the request.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.callshield import router as callshield_router
from api.detection import router as detection_router
from api.live_detection import get_active_live_session_count, router as live_detection_router
from api.signaling import router as signaling_router
from api.ws_detection import router as ws_detection_router
from models.shared import inference_service

app = FastAPI(
    title="SecureVoiceBank",
    description="SecureVoiceBank AI-Powered Voice Cloning Detection System",
    version="0.2.0",
)


@app.get("/api/health")
async def health_check():
    health = inference_service.get_health()
    return {
        "status": "ok" if health["model_status"] != "UNAVAILABLE" else "unavailable",
        "service": "SecureVoiceBank backend",
        "active_live_sessions": get_active_live_session_count(),
        **health,
    }


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    health = inference_service.get_health()
    return {
        "project": "SecureVoiceBank",
        "status": "running",
        "model_status": health["model_status"],
        "message": "Voice detection backend is online",
    }


# Register specific WS routes (/ws/detect, /ws/callshield) BEFORE wildcard /ws/{room_id}
app.include_router(detection_router, prefix="/api")
app.include_router(ws_detection_router)
app.include_router(callshield_router)
app.include_router(signaling_router)
app.include_router(live_detection_router, prefix="/api")
