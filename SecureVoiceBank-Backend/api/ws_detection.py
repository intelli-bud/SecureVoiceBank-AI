"""
Dedicated per-(session, source) WebSocket endpoint for Live Mic (F2) and VoIP (F3).

Protocol (`WS /ws/detect`):
  - Client -> Server JSON control messages:
      {"type": "config", "session_id": "...", "source": "mic"|"voip",
       "sample_rate": 48000, "track_settings": {...}, "browser_processing": false}
      {"type": "stats", "codec": "audio/opus", "bitrate_kbps": 124.5,
       "jitter_ms": 2.1, "packets_lost": 0, "concealed_samples": 0,
       "total_samples_received": 480000, "audio_level": 0.08}
      {"type": "reset", "reason": "track_muted" | "track_replaced" | "reconnect"}
      {"type": "end"}
      {"type": "ping"}
  - Client -> Server Binary audio frames:
      12-byte little-endian header: <III (seq: uint32, sample_rate: uint32, flags: uint32)
      followed by N * 4 bytes of little-endian IEEE-754 float32 mono PCM samples.
  - Server -> Client JSON updates:
      {"type": "ready" | "update" | "reset_ack" | "stats_ack" | "final" | "error" | "pong", ...}
      Every "update" contains explicit `ui_state` (one of the 7 target states),
      separate `window_score`, `smoothed_score`, `calibrated_probability` (only if verified),
      `session_verdict`, `speech_duration_s`, `audio_quality`, `latency_ms`,
      `valid_window_count`, `model_status`, and `diagnostics`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import struct
from typing import Any, Optional
import uuid

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.live_detection import (
    LiveSessionState,
    _build_unavailable_payload,
    _resolve_source_mode,
    _stage_commit_inferred_windows,
    _stage_ingest_and_extract_windows,
    finalize_and_cleanup_live_session,
    get_or_create_live_session,
    get_verdict_config,
)
from models.inference_service import InferenceQueueFullError, ModelUnavailableError
from models.shared import inference_service
from models.temporal import UI_STATE_LABELS
from utils.logging_utils import log_diagnostic


router = APIRouter()

HEADER_STRUCT = struct.Struct("<III")  # seq, sample_rate, flags
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
MAX_FRAME_SECONDS = 12


@router.websocket("/ws/detect")
async def websocket_voice_detect(websocket: WebSocket):
    await websocket.accept()
    send_lock = asyncio.Lock()

    q_sid = (websocket.query_params.get("session_id") or "").strip()[:128]
    q_source = (websocket.query_params.get("source") or "").strip()

    session_id: str = q_sid or f"ws-{uuid.uuid4().hex[:12]}"
    source_mode: str = _resolve_source_mode(q_source, session_id)
    cfg = get_verdict_config(source_mode)
    session: Optional[LiveSessionState] = None
    active_infer_task: Optional[asyncio.Task] = None
    finalized = False

    async def safe_send(payload: dict[str, Any]) -> bool:
        try:
            async with send_lock:
                await websocket.send_json(payload)
            return True
        except Exception:
            return False

    def ensure_session(sid: str, src: str, reset_if_existing: bool = False) -> LiveSessionState:
        nonlocal session, session_id, source_mode, cfg
        resolved = _resolve_source_mode(src, sid)
        if session is not None and (session.session_id != sid or session.source_mode != resolved):
            finalize_and_cleanup_live_session(session.session_id, source_mode=session.source_mode)
            session = None
        session_id = sid
        source_mode = resolved
        cfg = get_verdict_config(source_mode)
        if session is None:
            session = get_or_create_live_session(
                session_id,
                source_mode,
                mode_cfg=cfg["mode_cfg"],
                ttl_seconds=cfg["session_ttl_seconds"],
            )
            if reset_if_existing:
                with session.lock:
                    session.reset_audio_buffers(reason="ws_session_start")
        return session

    async def run_inference_and_reply(
        sess: LiveSessionState,
        ready_windows: list[dict[str, Any]],
        sess_cfg: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        mode_cfg = sess_cfg["mode_cfg"]
        seq = ctx.get("seq")
        try:
            inferred_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for item in ready_windows:
                infer = await inference_service.submit_async(
                    item["win_audio"],
                    temperature=mode_cfg.temperature,
                    platt_a=mode_cfg.platt_a,
                    platt_b=mode_cfg.platt_b,
                )
                inferred_pairs.append((item, infer))
            payload = await asyncio.to_thread(
                _stage_commit_inferred_windows,
                sess,
                inferred_pairs,
                sess_cfg,
                ctx,
            )
            payload["type"] = "update"
            await safe_send(payload)
        except (ModelUnavailableError, InferenceQueueFullError) as unavail_err:
            log_diagnostic(
                "ws_detect_model_unavailable",
                level=logging.ERROR,
                session_id=sess.session_id,
                source_mode=sess.source_mode,
                error=str(unavail_err),
            )
            err_payload = _build_unavailable_payload(sess, str(unavail_err), sess.source_mode, seq=seq)
            err_payload["type"] = "update"
            await safe_send(err_payload)
        except Exception as err:
            log_diagnostic(
                "ws_detect_inference_error",
                level=logging.ERROR,
                session_id=sess.session_id,
                source_mode=sess.source_mode,
                error=str(err),
            )
            err_payload = _build_unavailable_payload(sess, str(err), sess.source_mode, seq=seq)
            err_payload["type"] = "update"
            await safe_send(err_payload)
        finally:
            with sess.lock:
                sess.infer_in_flight = False

    try:
        # If query params already specified session_id, pre-initialize cleanly
        if q_sid:
            ensure_session(session_id, source_mode, reset_if_existing=True)

        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            # =================================================================
            # JSON CONTROL MESSAGES
            # =================================================================
            if message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except Exception:
                    await safe_send({"type": "error", "message": "Malformed JSON control message."})
                    continue

                ctrl = str(data.get("type") or "").strip().lower()

                if ctrl == "ping":
                    await safe_send({"type": "pong", "model_status": inference_service.status})
                    continue

                if ctrl == "config":
                    req_sid = str(data.get("session_id") or session_id).strip()[:128] or session_id
                    req_src = str(data.get("source") or source_mode).strip()
                    sess = ensure_session(req_sid, req_src, reset_if_existing=True)
                    with sess.lock:
                        sess.update_client_config(
                            track_settings=data.get("track_settings"),
                            browser_processing=data.get("browser_processing"),
                        )
                        if data.get("sample_rate"):
                            try:
                                sr = int(data["sample_rate"])
                                if MIN_SAMPLE_RATE <= sr <= MAX_SAMPLE_RATE:
                                    sess.native_sr = sr
                            except Exception:
                                pass
                        diag = sess.build_diagnostics()
                    health = inference_service.get_health()
                    is_unavail = health["model_status"] == "UNAVAILABLE"
                    await safe_send(
                        {
                            "type": "ready",
                            "success": not is_unavail,
                            "session_id": sess.session_id,
                            "source_mode": sess.source_mode,
                            "ui_state": (
                                UI_STATE_LABELS["UNAVAILABLE"]
                                if is_unavail
                                else UI_STATE_LABELS["COLLECTING"]
                            ),
                            "model_status": health["model_status"],
                            "model_health": health,
                            "calibration_verified": cfg["mode_cfg"].calibration_verified,
                            "diagnostics": diag,
                        }
                    )
                    log_diagnostic(
                        "ws_detect_configured",
                        session_id=sess.session_id,
                        source_mode=sess.source_mode,
                        native_sr=sess.native_sr,
                        browser_processing_active=sess.browser_processing_active,
                        track_settings=sess.track_settings,
                        model_status=health["model_status"],
                    )
                    continue

                if ctrl == "stats":
                    sess = ensure_session(session_id, source_mode)
                    with sess.lock:
                        updated = sess.update_webrtc_stats(data)
                    await safe_send({"type": "stats_ack", "webrtc_stats": updated})
                    continue

                if ctrl == "reset":
                    sess = ensure_session(session_id, source_mode)
                    reason = str(data.get("reason") or "client_reset")[:64]
                    if active_infer_task and not active_infer_task.done():
                        try:
                            await active_infer_task
                        except Exception:
                            pass
                    with sess.lock:
                        sess.reset_audio_buffers(reason=reason)
                        diag = sess.build_diagnostics()
                    await safe_send(
                        {
                            "type": "reset_ack",
                            "reason": reason,
                            "ui_state": UI_STATE_LABELS["COLLECTING"],
                            "diagnostics": diag,
                        }
                    )
                    continue

                if ctrl == "end":
                    if active_infer_task and not active_infer_task.done():
                        try:
                            await active_infer_task
                        except Exception:
                            pass
                    cleaned, summary = finalize_and_cleanup_live_session(
                        session_id, source_mode=source_mode
                    )
                    finalized = True
                    session = None
                    await safe_send(
                        {
                            "type": "final",
                            "success": True,
                            "cleaned": cleaned,
                            "session_id": session_id,
                            "source_mode": source_mode,
                            "session_summary": summary,
                        }
                    )
                    break

                await safe_send({"type": "error", "message": f"Unknown control message type: {ctrl}"})
                continue

            # =================================================================
            # BINARY FLOAT32 PCM FRAMES: <III (seq, sr, flags) + float32[]
            # =================================================================
            raw_bytes = message.get("bytes")
            if raw_bytes is None:
                continue

            if len(raw_bytes) < HEADER_STRUCT.size:
                await safe_send({"type": "error", "message": "Binary audio frame shorter than 12-byte header."})
                continue

            seq, sample_rate, flags = HEADER_STRUCT.unpack_from(raw_bytes, 0)
            pcm_bytes = memoryview(raw_bytes)[HEADER_STRUCT.size :]
            if len(pcm_bytes) == 0 or (len(pcm_bytes) % 4) != 0:
                await safe_send({"type": "error", "message": "Invalid Float32 PCM byte length."})
                continue
            if sample_rate < MIN_SAMPLE_RATE or sample_rate > MAX_SAMPLE_RATE:
                await safe_send({"type": "error", "message": f"Unsupported sample_rate: {sample_rate}"})
                continue

            num_samples = len(pcm_bytes) // 4
            if num_samples > sample_rate * MAX_FRAME_SECONDS:
                await safe_send({"type": "error", "message": "Audio frame exceeds maximum allowed duration."})
                continue

            # Copy out of memoryview into a clean contiguous little-endian float32 array
            native_audio = np.frombuffer(pcm_bytes, dtype="<f4").astype(np.float32, copy=True)

            sess = ensure_session(session_id, source_mode)
            audio_meta = {
                "orig_sample_rate": int(sample_rate),
                "sample_rate": int(sample_rate),
                "orig_channels": 1,
                "channels": 1,
                "flags": int(flags),
                "prepared_duration_s": round(num_samples / float(sample_rate), 4),
                "decode_backend": "ws-pcm-f32",
            }

            early, ready_windows, ctx = await asyncio.to_thread(
                _stage_ingest_and_extract_windows,
                native_audio,
                int(sample_rate),
                sess,
                cfg,
                audio_meta,
                int(seq),
            )
            if early is not None:
                early["type"] = "update"
                await safe_send(early)
                continue

            if ready_windows:
                # Single inference in flight per session (guaranteed by sess.infer_in_flight)
                active_infer_task = asyncio.create_task(
                    run_inference_and_reply(sess, ready_windows, cfg, ctx)
                )

    except WebSocketDisconnect:
        pass
    except Exception as err:
        log_diagnostic(
            "ws_detect_connection_error",
            level=logging.WARNING,
            session_id=session_id,
            source_mode=source_mode,
            error=str(err),
        )
    finally:
        if active_infer_task and not active_infer_task.done():
            try:
                await asyncio.wait_for(active_infer_task, timeout=5.0)
            except Exception:
                active_infer_task.cancel()
        if not finalized and session is not None:
            finalize_and_cleanup_live_session(session.session_id, source_mode=session.source_mode)
