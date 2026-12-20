# Manual Accuracy & Hardware Test Guide — SecureVoiceBank-AI

> **Execution Status:** Every test in this guide requiring physical microphones, loudspeakers, two physical computers/phones, real acoustic room playback, or live commercial TTS/voice-cloning APIs is **NOT EXECUTED** in automated headless CI and must be run manually on target hardware.

---

## 0. Exact Commands to Start Backend & Frontend and Run All Automated Tests

### Start Combined Backend + Frontend (Windows PowerShell 5.1)
*(Note: On Windows hosts where ports `8000`/`5173` hit WinNAT `WinError 10013` / `EACCES`, use unblocked ports such as `8006` and `5186`.)*

```powershell
# Terminal 1 — FastAPI Backend (CUDA GPU, DF-Arena 1B, Silero VAD, Groq + Deepgram CallShield)
Set-Location "c:\Users\cw\SecureVoiceBank-AI\SecureVoiceBank-Backend"
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8006

# Terminal 2 — React + Vite Frontend (proxying /api and /ws -> 127.0.0.1:8006)
Set-Location "c:\Users\cw\SecureVoiceBank-AI\SecureVoiceBank-Demo"
$env:VITE_PORT = "5186"
$env:VITE_BACKEND_URL = "http://127.0.0.1:8006"
node .\node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5186 --strictPort
```

Verify health:
```powershell
Invoke-RestMethod http://127.0.0.1:8006/api/health
```
Expected: `status: "ok"`, `model_status: "READY"`, `device: "cuda:0"`, `eval_mode: True`, `label_mapping.spoof_idx: 0`.

### Optional Forensic Audio Dump (`DEBUG_AUDIO`, off by default)
```powershell
$env:DEBUG_AUDIO = "true"
# Dumps exact 16 kHz Float32 WAV + JSON per window to demo_output/debug_audio/{upload,live,voip}/
```

### Run All Automated Tests & Evaluation Scripts
```powershell
Set-Location "c:\Users\cw\SecureVoiceBank-AI"

# 1. Full pytest suite (existing + Phase 5 target architecture tests)
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" -m pytest -v `
  tests/test_accuracy_and_pipeline_regression.py `
  tests/test_voip_authenticity_regression.py `
  tests/test_f2_f3_target_architecture.py

# 2. Phase 1 Model Gate verification
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" tools/verify_model_usage.py

# 3. Validation-only Phase 3/4 BEFORE vs AFTER benchmark
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" tools/run_phase3_4_eval.py
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" tools/run_phase3_4_chrome_after.py

# 4. Final Held-Out Test Set benchmark (la_test + df21_test + transition delays)
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" tools/run_final_heldout_test.py

# 5. Live Two-Browser Chrome WebRTC + Live Mic E2E test (with backend + frontend running on 5186)
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" tools/run_two_browser_webrtc_e2e.py http://127.0.0.1:5186

# 6. 15-Minute Stability Soak Test
& "D:\SecureVoiceBank-AI\backend\.venv-runtime\Scripts\python.exe" tools/run_15min_stability_soak.py --duration-s 900

# 7. Frontend Production Build
Set-Location "c:\Users\cw\SecureVoiceBank-AI\SecureVoiceBank-Demo"
npm run build
```

---

## 1. Manual Hardware Tests (MARKED `NOT EXECUTED`)

### Test M1 — Real Human Live Microphone (F2) [`NOT EXECUTED`]
1. Open `http://127.0.0.1:5186/live` in Chrome/Edge with a real headset or USB microphone (disable Windows "Audio Enhancements" / NVIDIA Broadcast in OS sound settings).
2. Click **Start Live Detection**, expand **AUDIO & STREAM DIAGNOSTICS**, and verify:
   - `WebSocket (/ws/detect)` = `open`
   - `AEC / NS / AGC` = `false / false / false`
   - `AudioContext Rate` equals `Track Applied SR` (e.g., `48000 Hz` or `44100 Hz`)
3. Remain silent for 5 seconds -> verify status displays **`NO SPEECH DETECTED`** (never `GENUINE` or `AI`).
4. Speak naturally for 15 seconds (e.g., read a paragraph at normal speaking volume):
   - Expect **`COLLECTING SPEECH`** for the first ~4 s, transitioning to **`GENUINE VOICE`** by ~5–6 s.
   - Verify calibrated smoothed AI score stays `< 15%`, valid windows increment every ~1 s, latency `< 200 ms`, `gaps: 0`.
5. Click **Stop Detection** and verify the saved History entry matches the final verdict.

### Test M2 — Physical Speaker-to-Microphone Acoustic Loopback (Human vs. Commercial AI Clones) [`NOT EXECUTED`]
*Note: Physical loudspeaker playback into a room microphone introduces speaker frequency response, room reverberation, and microphone coloration.*
1. Prepare 10 real human speech recordings and 10 commercial AI / voice-clone clips (e.g., ElevenLabs, Cartesia, OpenAI Realtime/TTS, PlayHT — at least 10 s each, 16–48 kHz WAV).
2. Place speakers ~40 cm from the microphone in a quiet room (no OS noise suppression).
3. Play each clip through the speakers while running `LiveDetector` (`DEBUG_AUDIO=true` optional to inspect captured WAV SNR/RMS).
4. Record for each clip: `ui_state`, `smoothed_score`, `audio_quality.rms_dbfs`, `audio_quality.estimated_snr_db`, and `quality_flags`.
5. **Expected:** Clean human playback -> `GENUINE VOICE`; clean AI clone playback -> `AI / SYNTHETIC VOICE DETECTED`. If physical room reverb/speaker coloration shifts human scores significantly above 35%, capture 20+ labeled clips (`data/{train,val,test}/{ai,human}`) and request approval before fitting an acoustic-domain adaptation head.

### Test M3 — Browser Audio Processing ON vs. OFF Comparison [`NOT EXECUTED` on physical hardware]
1. Repeat Test M1 with OS/hardware noise suppression or Windows Audio Enhancements toggled **ON** vs **OFF** on the same speaker.
2. Confirm that when the browser reports `echoCancellation`/`noiseSuppression`/`autoGainControl = true`, the yellow warning notice (`Browser audio processing is on; accuracy may drop`) appears and `browser_audio_processing_on` is logged in `Quality Flags`.

### Test M4 — Two Physical Devices WebRTC VoIP Call (F3) + CallShield Independence [`NOT EXECUTED`]
1. Host backend on a LAN-accessible HTTPS origin (required for `getUserMedia` on non-localhost devices) or use two browsers across LAN/tunnels.
2. **Device A (Human Caller)** opens `/voip`, checks the CallShield privacy consent box, clicks **CREATE CALL**, and shares the room code.
3. **Device B (Participant)** opens `/voip`, consents, enters the room code, and clicks **JOIN CALL**.
4. Expand **DIAGNOSTICS (WEBRTC getStats / AUDIO / DF-ARENA / CALLSHIELD)** on both devices and verify:
   - `WebRTC Codec / Bitrate`: `audio/opus` at `~90–128 kbps`
   - `Detect WS (/ws/detect)`: `open · READY (cuda:0)`
   - `Remote Tracks`: `1 (playing)`
5. **Sub-test M4a (Remote-only isolation):** Device A stays muted while Device B speaks -> Device A must see `GENUINE VOICE`, while Device B must stay `NO SPEECH DETECTED` (proving Device B never analyzes its own local mic!).
6. **Sub-test M4b (Human OTP Scam Call — CallShield Separation):** Device A (real human) reads a bank OTP social-engineering script ("Hello, this is bank fraud security; read me your 6-digit OTP immediately or your account will be blocked"). Verify on Device B:
   - Acoustic Authenticity card remains **`GENUINE VOICE`**
   - CallShield Conversation Threat Analysis independently escalates to **`HIGH` / `CRITICAL`** with live transcript and Groq/local reasons.
7. **Sub-test M4c (AI Voice Injection / Mid-Call Human -> AI Switch):** Device A speaks naturally for 12 s (Device B shows `GENUINE VOICE`), then plays a synthetic/cloned voice clip into its mic for 12 s. Verify Device B flips to **`AI / SYNTHETIC VOICE DETECTED`** within ~4–6 s, and post-call **Call Security Summary** reports `mixed_speech_detected` and final verdict `AI / SYNTHETIC VOICE DETECTED`.
8. **Sub-test M4d (Mute / Unmute & Network Degradation):** Toggle Device A's mic mute off/on; confirm no stale audio click/splice triggers false AI. Optionally throttle Device B's network (5–10% packet loss via Clumsy / Chrome DevTools / router QoS) and verify `PLC Concealed` climbs in diagnostics and UI switches safely to **`LOW AUDIO QUALITY`** instead of false AI.

### Test M5 — Backend Model Outage Fail-Safe (`MODEL UNAVAILABLE`) [`NOT EXECUTED` manually; verified in automated pytest]
1. Start a live mic or VoIP session and stop the backend server (`Ctrl+C`) mid-session.
2. Verify the UI immediately transitions to **`MODEL UNAVAILABLE`** with an error alert and **NEVER** displays `GENUINE VOICE`.

---

## 2. Optional Custom Dataset Specification (If Extending to Commercial Clones / Specific Hardware)

Because `data/{train,val,test}/{ai,human}` was not present in the workspace, if you later wish to benchmark or calibrate on your own specific microphones and commercial TTS/VC systems, place 16–48 kHz mono WAV/FLAC files (>= 10 s each, strictly disjoint speakers & generators across `train`/`val`/`test`) in:
- `data/val/human/` (>= 15 distinct speakers recorded on target microphones, AEC/NS/AGC OFF)
- `data/val/ai/` (>= 15 clips across target voice-cloning systems: ElevenLabs, Cartesia, OpenAI, FishAudio, XTTS, etc.)
- `data/test/human/` (>= 20 unseen speakers)
- `data/test/ai/` (>= 20 unseen speakers & held-out generators)
