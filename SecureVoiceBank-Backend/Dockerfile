# ==============================================================================
# SecureVoiceBank Backend — CPU Dockerfile (Default)
# RAM requirement: >= 8 GB RAM recommended (DF-Arena 1B float32 ~4.5 GB + overhead)
# Model cache is mounted at /models/hf_cache (downloaded once on first start).
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf_cache \
    VOSK_MODEL_PATH=/models/vosk/vosk-model-small-en-us-0.15 \
    SVB_DEVICE=cpu \
    SVB_MODEL_DTYPE=fp32

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 svbuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin svbuser

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# Install lightweight Linux CPU-only PyTorch wheels first, then remaining pinned deps
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0+cpu torchaudio==2.11.1+cpu \
    && grep -vE '^(torch|torchaudio)==' /app/requirements.txt > /tmp/requirements-notorch.txt \
    && pip install --no-cache-dir -r /tmp/requirements-notorch.txt \
    && rm -f /tmp/requirements-notorch.txt

# Copy only application source (never .env or secrets — also excluded by .dockerignore)
COPY main.py config.py /app/
COPY api/ /app/api/
COPY ai/ /app/ai/
COPY audio/ /app/audio/
COPY callshield/ /app/callshield/
COPY models/ /app/models/
COPY utils/ /app/utils/

RUN mkdir -p /models/hf_cache /models/vosk \
    && chown -R svbuser:svbuser /app /models

USER svbuser

EXPOSE 8000

# Allow generous start-period for first-time DF-Arena 1B download/load
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "1048576"]
