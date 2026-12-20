import asyncio
import logging
from pathlib import Path
import tempfile

import torch
from fastapi import APIRouter, UploadFile, File, HTTPException

from audio.core import preprocess as shared_preprocess, quality_gate as shared_quality_gate
from audio.vad import detect_speech
from models.inference_service import InferenceQueueFullError, ModelUnavailableError
from models.shared import detector, inference_service
from models.temporal import UI_STATE_LABELS, get_mode_config
from utils.audio_utils import (
    condition_waveform,
    decode_and_prepare_audio_with_metadata,
    extract_natural_speech,
)
from utils.logging_utils import log_diagnostic


router = APIRouter()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _process_upload_detection(input_path: str, input_suffix: str, filename: str):
    if inference_service.status == "UNAVAILABLE" or detector is None:
        raise ModelUnavailableError(
            inference_service.init_error or "DF-Arena 1B voice detection model is unavailable."
        )

    try:
        audio, sample_rate, audio_meta = decode_and_prepare_audio_with_metadata(
            input_path,
            input_suffix,
            remove_dc=True,
            normalize_level=False,
        )
    except Exception as decode_error:
        log_diagnostic(
            "upload_decode_error",
            level=logging.WARNING,
            filename=filename,
            suffix=input_suffix,
            error=str(decode_error),
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not decode audio file. Please upload a valid, "
                "uncorrupted WAV, MP3, M4A, FLAC, OGG, or AAC recording."
            ),
        ) from decode_error

    if len(audio) == 0:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty.",
        )

    # Run pause-preserving Silero VAD on a level-normalized copy so quiet recordings
    # still trigger VAD accurately, while keeping the raw acoustic waveform un-boosted
    # for DF-Arena 1B (avoiding quantization/noise-floor amplification).
    vad_audio = condition_waveform(
        audio,
        remove_dc=True,
        normalize_level=True,
        normalize_mode="deadband",
    )
    speech_segments = detect_speech(
        torch.from_numpy(vad_audio),
        sampling_rate=sample_rate,
        min_speech_duration_ms=250,
        min_silence_duration_ms=350,
        speech_pad_ms=120,
    )

    if not speech_segments:
        log_diagnostic(
            "upload_no_speech",
            filename=filename,
            duration_s=audio_meta.get("prepared_duration_s"),
            orig_sample_rate=audio_meta.get("orig_sample_rate"),
            orig_channels=audio_meta.get("orig_channels"),
        )
        return {
            "success": True,
            "filename": filename,
            "duration": round(len(audio) / float(sample_rate), 2),
            "sample_rate": sample_rate,
            "speech_detected": False,
            "ui_state": UI_STATE_LABELS["NO_SPEECH"],
            "model_status": inference_service.status,
            "message": "No speech detected.",
        }

    # detect_speech already applied speech_pad_ms=120; use pad_ms=0.0 here so
    # speech boundaries are not double-padded, preserving natural pauses <= 800 ms.
    speech_audio, vad_meta = extract_natural_speech(
        audio,
        speech_segments,
        sample_rate=sample_rate,
        pad_ms=0.0,
        max_preserved_pause_ms=800.0,
    )

    if len(speech_audio) == 0:
        return {
            "success": True,
            "filename": filename,
            "duration": round(len(audio) / float(sample_rate), 2),
            "sample_rate": sample_rate,
            "speech_detected": False,
            "ui_state": UI_STATE_LABELS["NO_SPEECH"],
            "model_status": inference_service.status,
            "message": "No usable speech detected.",
        }

    # Require at least 1 second of speech
    if len(speech_audio) < sample_rate:
        return {
            "success": True,
            "filename": filename,
            "duration": round(len(audio) / float(sample_rate), 2),
            "sample_rate": sample_rate,
            "speech_detected": False,
            "ui_state": UI_STATE_LABELS["NO_SPEECH"],
            "model_status": inference_service.status,
            "message": "Speech segment too short for reliable analysis.",
        }

    mode_cfg = get_mode_config("upload")
    speech_audio = shared_preprocess(speech_audio, sample_rate, remove_dc=True, clip_ceiling=0.98)
    quality = shared_quality_gate(
        speech_audio,
        sample_rate,
        mode="upload",
        min_speech_ratio=mode_cfg.min_speech_ratio,
        min_rms_dbfs=mode_cfg.min_rms_dbfs,
        min_snr_db=mode_cfg.min_snr_db,
    )
    quality["speech_ratio"] = max(float(quality.get("speech_ratio", 0.0)), float(vad_meta["speech_ratio"]))

    log_diagnostic(
        "upload_prepared",
        filename=filename,
        orig_sample_rate=audio_meta.get("orig_sample_rate"),
        orig_channels=audio_meta.get("orig_channels"),
        sample_rate=sample_rate,
        decode_backend=audio_meta.get("decode_backend"),
        duration_s=round(len(audio) / float(sample_rate), 2),
        speech_duration_s=round(len(speech_audio) / float(sample_rate), 2),
        rms_dbfs=quality["rms_dbfs"],
        estimated_snr_db=quality["estimated_snr_db"],
        quality_status=quality["status"],
    )

    # Run DF-Arena through the singleton bounded inference service queue
    detection = detector.detect(
        speech_audio,
        source_mode="upload",
        audio_quality=quality,
        debug_tag=filename,
        window_infer_fn=inference_service.submit_sync,
    )
    speech_duration = len(speech_audio) / float(sample_rate)

    return {
        "success": True,
        "filename": filename,
        "duration": round(len(audio) / float(sample_rate), 2),
        "speech_duration": round(speech_duration, 2),
        "sample_rate": sample_rate,
        "speech_detected": True,
        "ui_state": detection["ui_state"],
        "model_status": inference_service.status,
        "audio_quality": quality,
        "detection": detection,
    }


@router.post("/detect")
async def detect_voice(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio file provided.")

    input_suffix = Path(file.filename).suffix or ".webm"

    temp_input = tempfile.NamedTemporaryFile(
        suffix=input_suffix,
        delete=False,
    )

    input_path = temp_input.name

    try:
        total_bytes = 0
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                temp_input.close()
                raise HTTPException(
                    status_code=413,
                    detail="Audio file is too large. Maximum supported file size is 20 MB.",
                )
            temp_input.write(chunk)

        temp_input.close()
        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio file is empty.",
            )

        return await asyncio.to_thread(
            _process_upload_detection,
            input_path,
            input_suffix,
            file.filename,
        )

    except HTTPException:
        raise

    except (ModelUnavailableError, InferenceQueueFullError) as unavail_err:
        log_diagnostic(
            "upload_model_unavailable",
            level=logging.ERROR,
            filename=file.filename,
            error=str(unavail_err),
        )
        raise HTTPException(
            status_code=503,
            detail={
                "ui_state": UI_STATE_LABELS["UNAVAILABLE"],
                "model_status": inference_service.status,
                "message": str(unavail_err),
            },
        )

    except Exception as error:
        log_diagnostic(
            "upload_detection_internal_error",
            level=logging.ERROR,
            filename=file.filename,
            error=str(error),
        )
        raise HTTPException(
            status_code=500,
            detail="Voice analysis failed due to an internal processing error.",
        )

    finally:
        if not temp_input.closed:
            temp_input.close()
        Path(input_path).unlink(missing_ok=True)
