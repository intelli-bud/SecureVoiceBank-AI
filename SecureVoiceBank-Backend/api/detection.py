import asyncio
import logging
from pathlib import Path
import tempfile

import torch
from fastapi import APIRouter, UploadFile, File, HTTPException, Request

from audio.vad import detect_speech
from config import get_rate_limit_config, get_upload_limits
from models.detector import GPUMemoryError
from models.shared import detector
from utils.audio_utils import (
    analyze_audio_quality,
    condition_waveform,
    decode_and_prepare_audio_with_metadata,
    extract_natural_speech,
)
from utils.logging_utils import log_diagnostic
from utils.security import (
    get_client_ip,
    rate_limiter,
    validate_audio_upload_filename,
)


router = APIRouter()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _process_upload_detection(input_path: str, input_suffix: str, filename: str):
    try:
        audio, sample_rate, audio_meta = decode_and_prepare_audio_with_metadata(
            input_path,
            input_suffix,
            remove_dc=True,
            normalize_level=True,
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

    duration_s = len(audio) / float(sample_rate)
    max_duration_s = get_upload_limits()["max_upload_duration_seconds"]
    if duration_s > max_duration_s:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Audio duration ({duration_s:.1f}s) exceeds maximum allowed "
                f"limit of {int(max_duration_s)} seconds."
            ),
        )

    # Detect speech regions using pause-preserving Silero VAD
    speech_segments = detect_speech(
        torch.from_numpy(audio),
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
            "message": "No speech detected.",
        }

    speech_audio, vad_meta = extract_natural_speech(
        audio,
        speech_segments,
        sample_rate=sample_rate,
        pad_ms=120.0,
        max_preserved_pause_ms=450.0,
    )

    if len(speech_audio) == 0:
        return {
            "success": True,
            "filename": filename,
            "duration": round(len(audio) / float(sample_rate), 2),
            "sample_rate": sample_rate,
            "speech_detected": False,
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
            "message": "Speech segment too short for reliable analysis.",
        }

    speech_audio = condition_waveform(speech_audio, remove_dc=True, normalize_level=True, normalize_mode="deadband")
    quality = analyze_audio_quality(speech_audio, sample_rate)
    quality["speech_ratio"] = vad_meta["speech_ratio"]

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
    )

    # Run DF-Arena on natural speech audio in upload mode
    detection = detector.detect(speech_audio, source_mode="upload", audio_quality=quality)
    speech_duration = len(speech_audio) / float(sample_rate)

    return {
        "success": True,
        "filename": filename,
        "duration": round(len(audio) / float(sample_rate), 2),
        "speech_duration": round(speech_duration, 2),
        "sample_rate": sample_rate,
        "speech_detected": True,
        "detection": detection,
    }


@router.post("/detect")
async def detect_voice(request: Request, file: UploadFile = File(...)):
    rl_cfg = get_rate_limit_config()
    if rl_cfg["enabled"]:
        client_key = f"detect:{get_client_ip(request)}"
        allowed, retry_after = rate_limiter.check(
            client_key,
            limit=rl_cfg["detect_per_minute"],
            window_seconds=rl_cfg["window_seconds"],
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded for audio analysis. Please wait before retrying.",
                headers={"Retry-After": str(retry_after)},
            )

    safe_filename, input_suffix = validate_audio_upload_filename(
        file.filename,
        allow_live_containers=False,
    )
    limits = get_upload_limits()
    max_bytes = limits["max_upload_bytes"]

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
            if total_bytes > max_bytes:
                temp_input.close()
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Audio file is too large. Maximum supported file size is "
                        f"{limits['max_upload_mb']:.0f} MB."
                    ),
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
            safe_filename,
        )

    except HTTPException:
        raise

    except GPUMemoryError as oom_error:
        raise HTTPException(
            status_code=503,
            detail=str(oom_error),
        ) from oom_error

    except Exception as error:
        log_diagnostic(
            "upload_detection_internal_error",
            level=logging.ERROR,
            filename=safe_filename,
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
