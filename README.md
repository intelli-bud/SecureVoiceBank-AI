# SecureVoiceBank

Real-time AI-cloned / synthetic voice detection and live VoIP social-engineering defense platform powered by **DF-Arena 1B** (`Speech-Arena-2025/DF_Arena_1B_V_1`), **Silero VAD**, WebRTC, and **CallShield**.

---

## 1. Overview & Features

- **Feature 1 — Analyze Audio (`POST /api/detect`)**: Upload WAV, MP3, M4A, FLAC, OGG, or AAC recordings (up to 20 MB / 10 min by default). Runs Silero VAD + DF-Arena 1B in 50%-overlapping 4.04 s windows, returning 3-state verdicts (`GENUINE HUMAN`, `AI / SPOOF`, `UNCERTAIN`), calibrated probabilities (`genuine + AI = 100%`), per-window timeline, and local History/Analytics.
- **Feature 2 — Live Voice (`POST /api/live-detect`, `POST /api/live-detect/end`)**: Real-time microphone monitoring via browser `AudioWorklet` PCM capture and a rolling pause-preserving speech accumulator (`64,600` samples = 4.04 s full windows, zero padding disabled).
- **Feature 3 — VoIP Monitor + CallShield (`WS /ws/{room_id}`, `WS /ws/callshield`)**:
  - Two-way peer-to-peer WebRTC calls with Create Room, Copy Invite, Join Room, ICE restart recovery, and configurable STUN/TURN servers.
  - Explicit **Privacy & Consent Notice** before incoming audio or transcripts leave the device.
  - **Voice Authenticity (local, always independent):** Monitors only the remote WebRTC audio track with a dedicated VoIP calibration profile (`SVB_VOIP_*`), rolling-median smoothing (`N = 5`), low-SNR protection (`< 8 dB` → `UNCERTAIN`), and multi-window confirmation (`smoothed AI >= 85%`, `>= 60%` recent AI windows, `>= 3` consecutive AI windows).
  - **CallShield Social-Engineering Risk (optional, completely independent of voice authenticity):** Streams incoming speech to Deepgram Nova-3 (offline Vosk fallback) and analyzes transcripts via Groq or Gemini with exponential backoff on HTTP 429/5xx (deterministic local security rules fallback). A genuine human requesting an OTP still triggers a `CRITICAL` CallShield alert without altering the `GENUINE HUMAN` voice verdict.

---

## 2. Architecture & External Services

| Component | Stack / Model | Required? | Fallback / Notes |
|---|---|---|---|
| **Backend API** | Python 3.11+, FastAPI, Uvicorn | Required | Runs locally; inference offloaded via `asyncio.to_thread` |
| **Voice Authenticity** | `Speech-Arena-2025/DF_Arena_1B_V_1` + Silero VAD | Required | Auto-detects CUDA GPU; safely falls back to CPU |
| **Audio Decoding** | PyAV (`av`, bundled FFmpeg libs) + `soundfile` | Required | System `ffmpeg` optional; PyAV handles MP3/M4A/Opus/WebM in-process |
| **Frontend UI** | React 19, Vite 7, WaveSurfer 7 | Required | Proxies `/api` and `/ws` in dev (Vite) and prod (Nginx) |
| **CallShield STT** | Deepgram Nova-3 (`DEEPGRAM_API_KEY`) | Optional | Auto-reconnects with backoff → local **Vosk** fallback |
| **CallShield LLM** | Groq (`GROQ_API_KEY`) or Gemini (`GEMINI_API_KEY`) | Optional | Retries HTTP 429/5xx with backoff → local **Security Rules** fallback |
| **WebRTC Relay** | STUN (`SVB_STUN_URLS`) + TURN (`SVB_TURN_URL`) | STUN default / TURN optional | TURN required for calls across strict corporate firewalls / symmetric NAT |

### API Endpoints
- `GET /api/health` — Readiness check returning model device/dtype and required vs. optional service status (no secrets).
- `GET /api/webrtc/ice-servers` — Returns configured STUN/TURN ICE servers for VoIP WebRTC clients.
- `POST /api/detect` — Batch audio upload authenticity analysis.
- `POST /api/live-detect` — Streaming PCM/WAV chunk analysis (`source=voip` or `source=live`).
- `POST /api/live-detect/end` — Finalizes session and returns authoritative Call Security Summary.
- `WS /ws/callshield` — Real-time CallShield transcription & social-engineering risk stream.
- `WS /ws/{room_id}` — Two-participant WebRTC SDP/ICE signaling room.

---

## 3. Hardware Requirements (CPU vs. GPU)

| Mode | System RAM | GPU VRAM | Typical Latency (per 4.04 s window) | Notes |
|---|---|---|---|---|
| **CPU (default)** | `>= 8 GB` (16 GB recommended) | None | ~1.5–4.5 s depending on CPU cores | Set `SVB_DEVICE=cpu`; DF-Arena 1B uses ~4.5 GB RAM in float32 |
| **NVIDIA GPU (fp16)** | `>= 8 GB` | `>= 6 GB` (~2.4 GB used) | ~80–150 ms | Auto-selected when CUDA GPU has `< 8.5 GB` VRAM (`SVB_MODEL_DTYPE=auto`) |
| **NVIDIA GPU (fp32)** | `>= 8 GB` | `>= 8.5 GB` (~4.6 GB used) | ~65–90 ms | Auto-selected on `>= 8.5 GB` VRAM GPUs |

> **Disk space:** Reserve ~5 GB for Python/PyTorch packages and ~4 GB for the Hugging Face cache (`DF_Arena_1B_V_1`, downloaded automatically on first run).

---

## 4. Local Setup (Copy-Paste)

### Prerequisites
- **Python 3.11+** (`python --version`)
- **Node.js 20+ / 22+** and **npm** (`node --version`)
- **Git**

### Windows (PowerShell)

```powershell
git clone <your-repo-url> SecureVoiceBank-AI
cd SecureVoiceBank-AI

# 1. Create and activate an isolated Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2a. Install CPU dependencies (default)
pip install -r SecureVoiceBank-Backend\requirements.txt

# 2b. OR install NVIDIA GPU dependencies (CUDA 12.8+) instead of 2a:
# pip install -r SecureVoiceBank-Backend\requirements-gpu.txt

# 3. Create backend .env from template (optional keys; local detection works with defaults)
Copy-Item SecureVoiceBank-Backend\.env.example SecureVoiceBank-Backend\.env

# 4. Install frontend dependencies from lockfile and verify build
Push-Location SecureVoiceBank-Demo
npm ci
npm run build
Pop-Location
```

Run in two terminals (PowerShell):
```powershell
# Terminal 1 — Backend (http://127.0.0.1:8000)
.\.venv\Scripts\Activate.ps1
Set-Location SecureVoiceBank-Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576

# Terminal 2 — Frontend (http://127.0.0.1:5173)
Set-Location SecureVoiceBank-Demo
npm run dev
```

### Linux & macOS (Bash / Zsh)

```bash
git clone <your-repo-url> SecureVoiceBank-AI
cd SecureVoiceBank-AI

# 1. Create and activate an isolated Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2a. Install CPU dependencies (default; on Linux CPU servers you can install smaller CPU-only torch wheels first):
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchaudio==2.11.1+cpu
pip install -r SecureVoiceBank-Backend/requirements.txt

# 2b. OR install NVIDIA GPU dependencies (Linux + CUDA 12.8+):
# pip install -r SecureVoiceBank-Backend/requirements-gpu.txt

# 3. Create backend .env from template
cp SecureVoiceBank-Backend/.env.example SecureVoiceBank-Backend/.env

# 4. Install frontend dependencies from lockfile and verify build
(cd SecureVoiceBank-Demo && npm ci && npm run build)
```

Run in two terminals (Linux / macOS):
```bash
# Terminal 1 — Backend
source .venv/bin/activate
cd SecureVoiceBank-Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576

# Terminal 2 — Frontend
cd SecureVoiceBank-Demo
npm run dev
```

Open **http://localhost:5173** (or **http://127.0.0.1:5173**).  
Linux users can also manage both services with `./start_securevoicebank.sh {start|stop|restart|status}`.

### Optional Offline Vosk STT Model (CallShield Fallback)
If you want offline speech-to-text when `DEEPGRAM_API_KEY` is unset or Deepgram is unreachable:
```bash
mkdir -p models_cache
curl -L -o models_cache/vosk-model-small-en-us-0.15.zip \
  https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip models_cache/vosk-model-small-en-us-0.15.zip -d models_cache/
```

---

## 5. Environment Variable Reference

### Backend (`SecureVoiceBank-Backend/.env` — template: `.env.example`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `SVB_CORS_ORIGINS` | Prod: Yes | `http://localhost:5173,...` | Comma-separated allowed frontend origins (no `*` with credentials) |
| `SVB_DEVICE` | No | `auto` | Compute device: `auto` (CUDA if available else CPU), `cpu`, or `cuda` |
| `SVB_MODEL_DTYPE` | No | `auto` | CUDA precision: `auto` (`fp16` on `< 8.5 GB` VRAM), `fp16`, or `fp32` |
| `SVB_LOG_LEVEL` | No | `INFO` | Structured diagnostic log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `SVB_MAX_UPLOAD_MB` | No | `20` | Max upload / live chunk size in MB (returns HTTP `413` above limit) |
| `SVB_MAX_UPLOAD_DURATION_SECONDS` | No | `600` | Max audio upload duration in seconds (returns HTTP `400` above limit) |
| `SVB_MAX_LIVE_CHUNK_DURATION_SECONDS` | No | `60` | Max live audio chunk duration in seconds |
| `SVB_RATE_LIMIT_ENABLED` | No | `true` | Enable per-IP sliding-window rate limiting (`429` + `Retry-After`) |
| `SVB_RATE_LIMIT_DETECT_PER_MIN` | No | `30` | Max `/api/detect` requests per minute per client IP |
| `SVB_RATE_LIMIT_LIVE_PER_MIN` | No | `240` | Max `/api/live-detect` requests per minute per client IP |
| `SVB_REQUIRE_CLOUD_KEYS` | No | `false` | If `true`, fail startup when Deepgram or configured LLM key is missing |
| `DEEPGRAM_API_KEY` | Optional | *(empty)* | Deepgram Nova-3 live STT key (falls back to local Vosk when unset/failing) |
| `SCAM_AI_PROVIDER` | Optional | `groq` | Cloud CallShield LLM provider: `groq` or `gemini` |
| `GROQ_API_KEY` / `GROQ_MODEL` | Optional | `openai/gpt-oss-20b` | Groq API key and model ID (falls back to local rules on error/429) |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | Optional | `gemini-2.5-flash-lite` | Gemini API key and model ID (falls back to local rules on error/429) |
| `SVB_AI_MAX_RETRIES` | No | `2` | Exponential backoff retry count on transient HTTP 429/5xx/timeouts |
| `SVB_AI_RETRY_BASE_DELAY_S` | No | `0.5` | Initial retry backoff delay in seconds |
| `VOSK_MODEL_PATH` | Optional | `models_cache/vosk-model-small-en-us-0.15` | Directory path to local Vosk English model |
| `LOG_TRANSCRIPTS` | No | `false` | Keep `false` in production so spoken OTPs/transcripts are never logged |
| `ENABLE_DEBUG_HOOKS` | No | `false` | Keep `false` in production (enables automated fault-injection hooks only) |
| `SVB_STUN_URLS` | No | `stun:stun.l.google.com:19302` | Comma-separated STUN server URLs served via `/api/webrtc/ice-servers` |
| `SVB_TURN_URL` | Optional | *(empty)* | TURN/TURNS relay URL(s) for cross-network WebRTC NAT traversal |
| `SVB_TURN_USERNAME` / `SVB_TURN_CREDENTIAL` | Optional | *(empty)* | TURN authentication credentials (redacted from logs) |
| `SVB_ICE_SERVERS_JSON` | Optional | *(empty)* | Optional full JSON array override of `RTCIceServer` objects |
| `SVB_VOIP_AI_THRESHOLD` / `SVB_VOIP_WINDOW_AI_THRESHOLD` / `SVB_VOIP_GENUINE_MAX` | No | `85.0` / `80.0` / `50.0` | Calibrated VoIP smoothed AI, per-window AI, and genuine thresholds |
| `SVB_VOIP_SMOOTHING_N` / `SVB_VOIP_MIN_CONSECUTIVE_AI` / `SVB_VOIP_AI_MAJORITY_RATIO` | No | `5` / `3` / `0.60` | Multi-window VoIP temporal confirmation gates |
| `SVB_VOIP_TEMPERATURE` / `SVB_VOIP_MIN_SPEECH_RATIO` / `SVB_VOIP_MIN_SNR_DB` | No | `1.0` / `0.45` / `8.0` | VoIP logit temperature, minimum VAD speech ratio, and low-SNR guard |
| `SVB_LIVE_*` / `SVB_UPLOAD_*` | No | See `.env.example` | Separate calibration profiles for Live Voice and File Upload modes |

### Frontend (`SecureVoiceBank-Demo/.env` — template: `.env.example`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `VITE_API_BASE_URL` | No | *(empty = same-origin)* | Explicit backend HTTP URL if not using same-origin reverse proxy |
| `VITE_WS_BASE_URL` | No | *(derived from API URL or same-origin)* | Explicit WebSocket URL (`wss://...` in HTTPS production) |
| `VITE_BACKEND_URL` | Dev only | `http://127.0.0.1:8000` | Target backend URL for Vite dev proxy |
| `VITE_PORT` | Dev only | `5173` | Vite dev server port |
| `VITE_STUN_URL` | No | `stun:stun.l.google.com:19302` | Fallback STUN URL if `/api/webrtc/ice-servers` is temporarily unreachable |

---

## 6. Docker & Docker Compose

Both backend and frontend images run as **non-root users**, exclude `.env`/secrets via `.dockerignore`, include `HEALTHCHECK` probes, and persist downloaded model weights in named Docker volumes (`securevoicebank_hf_cache` and `securevoicebank_vosk_cache`).

### CPU Deployment (Default)
```bash
cp SecureVoiceBank-Backend/.env.example SecureVoiceBank-Backend/.env
docker compose up --build -d
```
- Frontend + reverse proxy: `http://localhost:8080`
- Backend health: `http://localhost:8000/api/health`
- First startup downloads `DF_Arena_1B_V_1` (~4 GB) into the `securevoicebank_hf_cache` volume; subsequent restarts reuse the cache.

### NVIDIA GPU Deployment (CUDA 12.8)
Requires NVIDIA drivers and the **NVIDIA Container Toolkit** on the host:
```bash
cp SecureVoiceBank-Backend/.env.example SecureVoiceBank-Backend/.env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

---

## 7. Production Deployment Steps (HTTPS + TURN)

1. **TLS / HTTPS (Mandatory for VoIP & Live Mic outside localhost):**
   Browsers block `navigator.mediaDevices.getUserMedia()` and `AudioWorklet` on plain HTTP origins other than `localhost`/`127.0.0.1`. Place a TLS reverse proxy (Caddy, Nginx + Certbot, Cloudflare Tunnel, or AWS ALB) in front of the frontend container (`:8080`) with WebSocket forwarding enabled for `/ws/`.
   - Example minimal **Caddyfile**:
     ```caddy
     voicebank.example.com {
         reverse_proxy frontend:8080
     }
     ```
2. **Production CORS:** Set `SVB_CORS_ORIGINS=https://voicebank.example.com` in `SecureVoiceBank-Backend/.env`.
3. **Cross-Network WebRTC TURN Server:** Configure a `coturn` instance or managed TURN provider (e.g. Metered / Twilio) and set `SVB_TURN_URL`, `SVB_TURN_USERNAME`, and `SVB_TURN_CREDENTIAL`. The frontend automatically fetches `/api/webrtc/ice-servers` before starting every call.
4. **Hardening Checklist:**
   - Keep `LOG_TRANSCRIPTS=false`, `ENABLE_DEBUG_HOOKS=false`, `SVB_DEBUG_DUMP_WINDOWS=false`, and `SVB_RATE_LIMIT_ENABLED=true`.
   - Never commit `.env` files or bake credentials into Docker images.
   - Monitor `/api/health` from your orchestrator / load balancer.

---

## 8. Running Automated Tests

Install test dependencies (`pip install -r SecureVoiceBank-Backend/requirements-dev.txt`), then run:
```bash
# Deployment readiness, config validation, security, audio edge cases, OOM, backoff, signaling & real inference
pytest -v tests/test_deployment_readiness.py

# Full 48 kHz WebRTC Opus VoIP authenticity regression & calibration suite
pytest -s -v tests/test_voip_authenticity_regression.py

# Frontend lockfile install and production bundle check
(cd SecureVoiceBank-Demo && npm ci && npm run build)
```

---

## 9. Troubleshooting

- **Windows `EACCES` / `[WinError 10013]` on port `5173` or `8000`:** Windows Hyper-V / WinNAT reserves ephemeral TCP port blocks. Pick non-excluded ports via `VITE_PORT=5176 VITE_BACKEND_URL=http://127.0.0.1:8889 npm run dev` and `uvicorn main:app --port 8889` (and add `http://127.0.0.1:5176` to `SVB_CORS_ORIGINS`).
- **HTTP `503` GPU Out of Memory:** Set `SVB_MODEL_DTYPE=fp16` (for 6–8 GB VRAM GPUs) or `SVB_DEVICE=cpu` to run reliably on system RAM.
- **Microphone blocked in browser on Live Voice / VoIP:** Ensure you are accessing via `https://...` or `http://localhost:...` (never a plain `http://<LAN-IP>`).
- **VoIP call stuck on "Establishing WebRTC connection..." across different networks:** Direct STUN peer-to-peer is blocked by symmetric NAT/firewall; configure `SVB_TURN_URL`, `SVB_TURN_USERNAME`, and `SVB_TURN_CREDENTIAL`.
- **CallShield shows `LOCAL RULES FALLBACK` or `VOSK FALLBACK`:** Expected resilient behavior when Groq/Gemini returns HTTP 429/timeout or Deepgram is unavailable/unconfigured. Verify API keys in `SecureVoiceBank-Backend/.env` and restart the backend.

---

## 10. Known Limitations

- **DF-Arena 1B Model Footprint:** The 1B-parameter model requires ~4 GB disk cache and either `>= 6 GB` GPU VRAM (fp16) or `>= 8 GB` CPU RAM; CPU inference takes ~1.5–4.5 s per 4.04 s window (slower than real time on low-core CPUs).
- **Ultra-Low-SNR (`< 8 dB`) & Short Clones:** Heavy background noise intentionally holds borderline VoIP windows in `UNCERTAIN` to prevent false spoof alerts on genuine callers. Very short AI injections (`< 8 s`, fewer than 3 consecutive overlapping windows) remain `UNCERTAIN` rather than raising `AI / SPOOF`.
- **Hardest Modern Neural Clones:** Certain commercial voice-cloning samples score near or below 50% natively in DF-Arena 1B; detection accuracy is bounded by the underlying DF-Arena 1B weights.
- **Browser Local Auth & Storage:** Login/Signup accounts and History/Analytics are stored locally in browser `localStorage`/`sessionStorage` (no multi-tenant backend auth database).
- **Hardware Acoustic Bleed:** Testing two peers on open speakers in the same room causes acoustic echo/double-talk; use headphones in separate rooms for accurate VoIP testing.
