# SecureVoiceBank-AI

Real-time synthetic/cloned voice detection and live VoIP social-engineering defense platform.

## Developer guides

- [Local development](docs/local-development.md) covers startup from a custom checkout, proxy settings and upload fixtures.
- [HTTP detection API](docs/http-api.md) covers recording uploads, error responses and live sessions.
- [Live detection socket](docs/detection-socket.md) describes binary audio frames and stream control messages.
- [Voice rooms and CallShield](docs/calls.md) covers peer signaling, transcription and risk updates.

## Repository map

| Path | Responsibility |
| --- | --- |
| `SecureVoiceBank-Backend/main.py` | FastAPI entry point, health checks and route registration |
| `SecureVoiceBank-Backend/api/` | HTTP uploads, live sessions, streaming detection, signaling and CallShield sockets |
| `SecureVoiceBank-Backend/audio/` and `models/` | Audio preparation and shared model inference |
| `SecureVoiceBank-Backend/callshield/` and `ai/` | Speech transcription, conversation analysis and local fallback rules |
| `SecureVoiceBank-Demo/src/` | React pages, monitoring components and browser utilities |
| `tests/` and `tools/` | Regression tests, browser scenarios and evaluation scripts |

## Verified Features
- **F1 — Audio File Upload Analysis (`POST /api/detect`)**: Supports WAV, MP3, M4A, FLAC, OGG, and AAC (up to 20 MB). Runs Silero VAD + DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`) in non-overlapping 4.04s windows, returning mean & peak AI probability, per-window timeline, and auto-saved browser History & Analytics.
- **F2 — Live Microphone Analysis (`POST /api/live-detect`, `POST /api/live-detect/end`)**: Captures raw PCM audio via `AudioWorklet` in 4-second chunks (`echoCancellation`/`noiseSuppression`/`autoGainControl` requested `false`, with a visible warning banner if browser audio processing falls back on). Uses the same shared `decode_and_prepare_audio()` pipeline as upload. By default (`SVB_LIVE_WINDOW_MODE=accumulate`), the backend maintains a bounded per-session rolling PCM buffer (`~16 s`), runs Silero VAD over the rolling buffer to avoid chunk-edge cuts, and scores full contiguous 64,600-sample (4.04 s) speech windows with **zero** zero-padding. Displays `"Collecting speech... X.X / 4.0 s"` until a full window is gathered, smooths displayed verdicts with a rolling median (`N=3`), renders an `"UNCERTAIN"` state (`35%–55%`), and saves one session History entry on stop.
- **F3 — Browser WebRTC VoIP Monitoring + CallShield (`WS /ws/{room_id}`, `WS /ws/callshield`)**:
  - Two-way peer-to-peer WebRTC voice rooms with **Create Call**, **Copy Invite**, **Join Call**, and rejoin support.
  - Explicit **Privacy & Consent Notice** before any audio or transcript leaves the device.
  - Both participants monitor incoming remote audio with DF-Arena 1B (using the same accumulating speech-window pipeline and smoothed/uncertain verdicts) plus CallShield live transcription + scam-risk scoring, with an honest post-call breakdown (e.g., `"3 AI, 2 genuine, 2 uncertain windows"`).
  - Dev-only diagnostics panel (`import.meta.env.DEV`) displaying ICE/signaling states, remote track count, AudioContext state/sample rate, worklet non-silent RMS, produced/sent/answered/skipped windows, browser audio-processing fallback status, live window mode, STT engine/reconnects, and AI provider latency/errors.

## Verified Architecture & Ports
- **Backend (FastAPI + Uvicorn):** `http://127.0.0.1:8000`
  - `GET /api/health`
  - `POST /api/detect`
  - `POST /api/live-detect`
  - `WS /ws/callshield` *(registered before `/ws/{room_id}`)*
  - `WS /ws/{room_id}`
- **Frontend (React 19 + Vite):** `http://127.0.0.1:5173`
  - Vite proxies `/api` → `http://127.0.0.1:8000` and `/ws` → `ws://127.0.0.1:8000` (configured in `SecureVoiceBank-Demo/vite.config.js`).

## Local setup

Use Python 3.11 for the backend. The locked Vite release requires Node.js `^20.19.0 || >=22.12.0` with npm. Install FFmpeg on the backend host and check that the same shell you use to start the server can find it.

```sh
python3.11 --version
node --version
npm --version
ffmpeg -version
```

The setup examples use a POSIX shell and start at the repository root.

### Backend environment

Choose one requirements file before installing. Both pin the same Python package versions apart from the PyTorch build identifiers.

- `requirements-linux.txt` pins `torch` and `torchaudio` to `2.11.0`. The package index and platform determine the available builds.
- `requirements.txt` explicitly requests `2.11.0+cu128` for both packages. Use this file with an index that supplies those CUDA 12.8 wheels. If pip cannot find them, check the selected index and Python version.

To inspect the installed build, run `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`.

Create a virtual environment at the repository root. These commands use the Linux requirements file.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r SecureVoiceBank-Backend/requirements-linux.txt
python -m pip check
```

Reactivate the environment with `. .venv/bin/activate` in each new backend shell. Follow the configuration section below before starting the service. On Windows, use `py -3.11 -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1` in PowerShell.

### Frontend dependencies

Install from the committed npm lockfile and verify the production build.

```sh
cd SecureVoiceBank-Demo
npm ci
npm run build
```

The build writes to `SecureVoiceBank-Demo/dist/`. Run `npm run dev` in the same directory for development. Vite serves the UI at `http://127.0.0.1:5173` and forwards backend requests while you edit.

## Verified Environment (`miphi-AITPC-1`)
- **OS:** Ubuntu 22.04 LTS (`Linux 6.8.0-138-generic x86_64`)
- **GPU:** 2 × NVIDIA RTX 4000 Ada Generation (19.55 GB VRAM each); DF-Arena 1B runs on `cuda:0` (`torch 2.11.0+cu128`, CUDA `12.8`, ~4.54 GB peak VRAM).
- **Python / Node / FFmpeg:** Python `3.11.18`, Node `v22.23.5`, npm `10.9.9`, FFmpeg `9.1` (from conda env `/home/user3/miniconda3/envs/securevoicebank-gpu/bin`).
- **DF-Arena 1B Measured Latency (`cuda:0`):**
  - Warmup (cold first GPU pass): `395.69 ms` (executed automatically during server startup)
  - Steady-state per 4.04s window: `66.57 ms` mean (`63.81–67.47 ms`, RTF `0.0165×`)
  - 3-minute two-way VoIP call (180s): `44/44` windows answered per peer, `0` windows skipped.

## Configuration (`SecureVoiceBank-Backend/.env`)
Copy `SecureVoiceBank-Backend/.env.example` to `SecureVoiceBank-Backend/.env` and configure:
- `DEEPGRAM_API_KEY` — Deepgram Nova-3 live STT API key
- `SCAM_AI_PROVIDER` — `groq` (recommended) or `gemini`
- `GROQ_API_KEY` — Groq API key
- `GROQ_MODEL` — Served Groq model ID (e.g. `openai/gpt-oss-20b`)
- `GEMINI_API_KEY` / `GEMINI_MODEL` — Optional Gemini provider config
- `VOSK_MODEL_PATH` — Optional path to local Vosk model directory (defaults to `models_cache/vosk-model-small-en-us-0.15`)
- `LOG_TRANSCRIPTS` — `false` (default) logs only STT engine and character count; `true` logs verbatim call transcripts
- `ENABLE_DEBUG_HOOKS` — `false` (default); set `true` only during automated fault-injection tests

### Live Detection & Verdict Environment Flags
- `SVB_LIVE_WINDOW_MODE` — `accumulate` (default) or `legacy` (exact single-chunk zero-padded rollback behavior)
- `SVB_LIVE_BUFFER_SECONDS` — Rolling raw PCM buffer length per session in seconds (default `16.0`, range `8.0–30.0`)
- `SVB_VERDICT_SMOOTHING_N` — Rolling median window count for displayed live verdicts (default `3`)
- `SVB_UNCERTAIN_LOW` / `SVB_UNCERTAIN_HIGH` — Percentage bounds for the displayed `"UNCERTAIN"` band (defaults `35.0` / `55.0`; session verdict threshold remains `45.0%`)
- `SVB_MIN_SPEECH_FRACTION` — Minimum window speech fraction below which a window is marked low-confidence and excluded from the verdict (default `0.25`)
- `SVB_DEBUG_DUMP_WINDOWS` — `false` (default); if `true`, writes exact 16 kHz model-input windows to git-ignored `demo_output/debug_windows/` for debugging (delete after use — contains voice audio)

### Latency Trade-Off (`accumulate` vs. `legacy`)
- Because `accumulate` waits for `64,600` contiguous real-speech samples (`4.04 s`) rather than zero-padding partial chunks, the UI displays **`"Collecting speech... X.X / 4.0 s"`** (with an optional low-confidence repeat-padded preview excluded from the verdict) before the first scored window appears.
- Measured time-to-first-scored-window on the fake-mic pipeline: **`~10.3 s`** on continuous speech (`+3.9 s` vs. legacy `~6.4 s`) and **`~13.6 s`** on 50%-silence speech (`+8.0 s` vs. legacy `~5.6 s`). Subsequent continuous speech updates every `~4.0 s` with `0` skipped windows.

*Never commit `.env` (git-ignored in `.gitignore`).*

## Fallback Order
1. **Speech-to-Text (STT):** Deepgram Nova-3 (`wss`, keepalive + automatic mid-call reconnect) → Local offline **Vosk** (`vosk-model-small-en-us-0.15`) with a visible degraded-mode banner in the UI.
2. **Scam-Risk Analysis:** Configured cloud LLM (`GROQ` or `GEMINI`, prompt-injection hardened) → Deterministic negation-aware **Local Security Rules** (`ai/local_rules.py`) with a visible provider-warning banner on key error, timeout, HTTP 429, or malformed JSON.

## Frontend connections

With the default dev server, leave both browser base URLs unset. The browser sends HTTP requests to the current origin and opens WebSockets on the same host and port, using `wss` on HTTPS pages.

| Variable | Where to set it | Effect |
| --- | --- | --- |
| `VITE_BACKEND_URL` | Shell running Vite | Changes the dev proxy target for both `/api` and `/ws`. Supply an HTTP(S) origin. |
| `VITE_PORT` | Shell running Vite | Changes the dev server port from 5173. |
| `VITE_API_BASE_URL` | Frontend build or dev environment | Sets the browser HTTP base, e.g. `https://api.example.org`. |
| `VITE_WS_BASE_URL` | Frontend build or dev environment | Sets the browser socket base, e.g. `wss://api.example.org`. |

The two browser overrides are independent. Omit the route prefixes because callers already supply them. Restart Vite or rebuild after changes. Keep secrets out of all `VITE_` values.

## Running Locally / Over SSH

### Start from any checkout

In one terminal at the repository root, activate the backend environment and start Uvicorn from the backend directory so the local Python imports resolve.

```sh
. .venv/bin/activate
cd SecureVoiceBank-Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal at the repository root, run `npm --prefix SecureVoiceBank-Demo run dev`. Stop each process with Ctrl+C.

### Managed Linux host

The helper below hardcodes the checkout and Conda paths on the verified host. Use the manual commands above on other machines.

```bash
# Start both backend (127.0.0.1:8000) and frontend (127.0.0.1:5173)
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh start

# Check status / health
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh status

# Restart or stop cleanly
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh restart
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh stop
```

For remote development, run this on your local machine with your SSH username and host. Keep the tunnel open while using the UI.

```bash
ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 your-user@your-host
```
Then open `http://localhost:5173`.

## Check the HTTP API

With the backend running, inspect its health and submit a synthetic sample. Replace the sample path with a file you have permission to use.

```sh
curl -sS http://127.0.0.1:8000/api/health
curl -i -F "file=@/path/to/synthetic.wav" http://127.0.0.1:8000/api/detect
```

Check `model_status` in the health JSON even when HTTP returns 200. It distinguishes `READY`, `DEGRADED` and `UNAVAILABLE`. Uploads use the multipart field `file`. An empty upload returns 400, an upload over 20 MB returns 413, and a full inference queue or unavailable model can return 503.

## Running Automated Verification Suites

From the repository root, activate the backend environment. The test modules also import pytest, PyAV (`av`), HTTPX and Playwright. Check the environment before running the suite.

```sh
python -c "import pytest, av, httpx, playwright, soundfile, soxr"
python -m pytest -q tests
```

The browser scenarios below are standalone scripts. Install the Chromium runtime with `python -m playwright install chromium`, start both services and check the fixture paths first. Several scripts assume `/home/user3/SecureVoiceBank-AI/tests/audio/` and a specific launcher path. The ignored fixtures must be supplied separately. Use synthetic audio for these checks.

### Commands on the verified Linux host

```bash
# Production build check
cd /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Demo && npm run build

# F1 (Upload API + Playwright UI), F2 (Live Mic Playwright), F3 (VoIP + CallShield Playwright)
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f1_upload.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f2_live.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f3_voip_core.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f3_fallbacks_drills.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f3_3min_call.py
```

## Troubleshooting local runs

| Symptom | First check |
| --- | --- |
| Uvicorn cannot import `api` or `models` | Start in `SecureVoiceBank-Backend/` and check the active interpreter with `python -c "import sys; print(sys.executable)"`. |
| Vite exits because port 5173 is busy | Stop the conflicting server or run `VITE_PORT=5175 npm run dev` in the frontend directory. Browser scripts assume 5173. |
| The UI opens but API calls fail | Compare `/api/health` on ports 8000 and 5173. If only the latter fails, check the Vite proxy target. |
| Live features fail behind a reverse proxy | Check that the proxy forwards WebSocket upgrades for `/ws/`, including `/ws/detect`. |
| npm reports `ENOSPC` | Check free space on the drives holding the checkout and npm cache (`npm config get cache`) before retrying. |

## Evaluating on Your Own Real Recordings (`run_eval.sh`)
Place at least 5 labeled recordings each in:
- `demo_samples/custom/real_human/` (genuine human speech — include continuous and natural-pause clips)
- `demo_samples/custom/ai_clone/` (real modern voice clones / neural TTS)

Then run one command (outputs CSV and Markdown tables to git-ignored `demo_output/eval/`):
```bash
# Full evaluation (upload, legacy, accumulate, proc on/off, Opus 24k, 8 kHz, noise 20/10 dB, level -30/-20/-10 dBFS)
/home/user3/SecureVoiceBank-AI/run_eval.sh

# Include optional read-only ROC-style threshold sweep (does not change app config)
/home/user3/SecureVoiceBank-AI/run_eval.sh --threshold-sweep

# Smoke-test the harness on existing synthetic fixtures
/home/user3/SecureVoiceBank-AI/run_eval.sh --synthetic-smoke --threshold-sweep
```
Outputs: `demo_output/eval/eval_results.csv` and `demo_output/eval/eval_report.md` (includes per-file inventory, signed `upload − live_accumulate` shifts, TTFV by pause profile, and per-class counts with a small-sample caveat when `n < 30`).

## Live Detection Tips
- **Use headphones on VoIP calls:** Sender echo cancellation is disabled to avoid DSP artifacts; open speakers feed your own voice back into the remote mic and create overlapping/echo-heavy windows.
- **Test in separate rooms:** Avoid acoustic bleed between two laptops sitting next to each other.
- **One speaker at a time:** Overlapping double-talk degrades both Silero VAD boundaries and DF-Arena spoofing scores.
- **Keep browser audio processing off when supported:** If your mic rejects raw constraints and falls back to browser processing, the UI shows *"Browser audio processing is on; accuracy may drop"*.

## Known Limitations
- **Real-Voice Accuracy Unmeasured Until Labeled Data Is Supplied:** All automated verification runs used synthetic Piper TTS fixtures (which prove invariance, zero-padding removal, and pipeline stability only). True false-positive rate on real human voices and miss rate on real commercial clones remain unverified until you run `./run_eval.sh` on real labeled recordings.
- **VoIP Opus & NetEQ Effects:** Incoming WebRTC audio is already Opus-encoded by the sender's browser and processed by Chrome's NetEQ jitter buffer / packet-loss concealment; codec artifacts cannot be disabled from the receiver side and may shift DF-Arena scores on real calls.
- **Two People in One Room / Hardware Mic Acoustics:** Automated tests use Chromium's fake audio device and cannot measure real room reverb, laptop mic noise floor, speaker-to-mic acoustic echo, or double-talk.
- **Cross-network WebRTC / Symmetric NAT:** Currently configured with Google STUN (`stun:stun.l.google.com:19302`) only; cross-network calls behind strict corporate firewalls or symmetric NAT require adding a TURN server to `RTCPeerConnection` `iceServers`.
- **Vosk Offline Vocabulary:** The compact 40 MB English Vosk model (`vosk-model-small-en-us-0.15`) occasionally renders rare acronyms like `"OTP"` phonetically (`"ot"` / `"ot p"`); `ai/local_rules.py` accounts for common phonetic spellings, and Deepgram Nova-3 remains primary when online.
- **Groq On-Demand Rate Limits:** Very long continuous speech calls may encounter Groq TPM rate limits; CallShield throttles repeated LLM calls (4s interval + 20-turn sliding window) and seamlessly falls back to local rules with a visible warning if 429 occurs.
- **Browser Local Storage:** Account demo credentials and History/Analytics are stored locally in the browser's `localStorage` (not a multi-user backend database).
