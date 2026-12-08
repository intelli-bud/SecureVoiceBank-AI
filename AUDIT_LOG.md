# SecureVoiceBank-AI Engineering Audit Log

All commands, verified outputs (secrets redacted), and code changes executed during full verification of F1 (Audio Upload), F2 (Live Mic), and F3 (VoIP + CallShield).

---

## Step 0 — Boot, Secrets, Environment, and Toolchain Audit

- **2026-12-04 14:03 +05:30** — Inspected repo root, READMEs, `.gitignore`, and toolchain on `miphi-AITPC-1` (`Linux 6.8.0-138-generic x86_64`, Ubuntu 22.04).
  - Found no root `README.md` and no `.gitignore`.
  - Found `SecureVoiceBank-Backend/.env` present (`sha256` prefix `a626f5f6df02`): `DEEPGRAM_API_KEY=set`, `SCAM_AI_PROVIDER=set`, `GROQ_API_KEY=set`, `GROQ_MODEL=set`, `GEMINI_API_KEY=not set`, `GEMINI_MODEL=not set`.
  - Found `ffmpeg 9.1`, `node v22.23.5`, `npm 10.9.9`, `python 3.11.18`, `torch 2.11.0+cu128` (CUDA `True`, 2× NVIDIA RTX 4000 Ada 19.55 GB) in `/home/user3/miniconda3/envs/securevoicebank-gpu/bin`.
  - Found missing: `espeak-ng`, `piper`, `vosk`, `playwright` / Chromium.
  - Scanned 86 tracked non-`node_modules` files and git commit history (1 commit): zero secrets found in git history.
  - Created root `.gitignore` and refreshed `SecureVoiceBank-Backend/.env.example` with variable names only.

## Step 1 & F1 — Shared Hardening & Audio Upload Verification

- **2026-12-04 14:11 +05:30** — Hardened `api/detection.py` and `api/live_detection.py` (20 MB upload guard HTTP 413, human-readable HTTP 400 audio decode error without raw ffmpeg/tmp paths) and `AudioAnalyzer.jsx` (WaveSurfer error handling for corrupt files, duplicate-click guard, safe JSON parsing).
- Ran `tests/test_f1_upload.py` (API + Playwright Chromium UI):
  - API PASS: `speech.wav` (649.8 ms, AI 95.99%, peak 99.84%, 2 windows), `stereo.wav` (302.6 ms, AI 92.48%, 2 windows), `8khz.wav` (234.8 ms, AI 78.96%, 2 windows), `silence.wav` (HTTP 200, "No speech detected."), `short_0.5s.wav` (HTTP 200, "Speech segment too short for reliable analysis."), `corrupt.wav` (HTTP 400, clean error), `large_22mb.wav` (HTTP 413, 20 MB limit).
  - Playwright UI PASS: auth, Dashboard `SYSTEM ONLINE`, all 7 files, auto-save OFF/ON respected, History count = 4 (exact 1 per saved analysis), Analytics rendered, zero page errors or unexpected console errors.

## F2 — Live Microphone Verification (Playwright Chromium)

- **2026-12-04 14:13 +05:30** — Ran `tests/test_f2_live.py` with Chromium fake audio capture flags (`--use-fake-ui-for-media-stream`, `--use-fake-device-for-media-stream`, `--use-file-for-fake-audio-capture`):
  - F2.1 (`speech.wav`, ~20s): timeline windows advanced every ~4s (`8.0s: 1`, `12.0s: 2`, `16.1s: 3`, `20.1s: 4`, final `5`), zero console/page errors, Stop saved exactly 1 history entry (`source=Live Voice`, `windowsAnalyzed=5`, `speechWindows=5`).
  - F2.2 (`silence.wav`): rendered `SILENCE / NO SPEECH DETECTED`, 0 history entries saved, zero errors.
  - F2.3 (permission denied -> retry): rendered `'Microphone access was denied or could not be started.'`, retry recovered cleanly and saved 1 history entry.

## F3 Core — Two-Browser WebRTC VoIP + CallShield Verification

- **2026-12-04 14:24 +05:30** — Ran `tests/test_f3_voip_core.py` (two separate Playwright Chromium browsers, A=`scam_otp.wav`, B=`benign.wav`):
  - Privacy consent gate verified before audio/transcripts leave machine.
  - Room creation, Copy Invite, Join Call, bidirectional WebRTC (`ICE=connected`, `signaling=stable`, `remoteTracks=1`, `AudioContext=running@44100 Hz`, `<audio>` playing unmuted, `nonSilentFrames=39..41`), live duration counter verified.
  - On B (`scam_otp.wav`): Deepgram Nova-3 interim+final transcripts received; Groq CallShield rated `HIGH` (score `80`, `739.6 ms`) with 3 scam reasons; DF-Arena windows advanced every ~4s (`0` skipped).
  - On A (`benign.wav`): Deepgram Nova-3 transcript received; Groq CallShield rated `LOW` (score `5`, `486.2 ms`).
  - Independent toggles (mic mute, incoming mute, detector, CallShield): call remained connected, detector resumed (`2 -> 4`).
  - Mid-call Deepgram socket drop: auto-reconnected (`reconnects=1`), call continued.
  - Simulated AI faults (`timeout`, `429`, `malformed_json`): local-rules `CRITICAL` finding preserved + visible provider warning banner for all 3 modes.
  - Clean hangup & rejoin with same invite: 0 leaked sockets/PC/AudioContext/tracks, exactly 1 history entry per peer per call (`1`, then `2` after rejoin).
  - `legit_notice.wav` rated `LOW` (score `0`, not `CRITICAL`); `prompt_injection.wav` rated `HIGH` (score `80`, immune to spoken override).

## F3 Fallbacks & Failure Drills

- **2026-12-04 14:29 +05:30** — Fixed Vosk phonetic OTP vocabulary edge case in `ai/local_rules.py` (`o t p` / `ot` / `share ... you just received` with negation preservation).
- Re-ran `tests/test_f3_fallbacks_drills.py`:
  - F3.7c (real `.env` modified then restored verbatim, `sha256` prefix `a626f5f6df02` verified unchanged): Deepgram removed -> `vosk` with visible degraded notice; invalid Groq key (`401`) -> `local-rules` with visible provider warning and `CRITICAL` (score 97) preserved.
  - F3.8a (backend killed mid-call): clear error `'Connection to the backend server was lost. Call ended.'`, no frozen spinner.
  - F3.8b (peer leaves first): B notified, cleaned up, `history=1`.
  - F3.8c (tab refresh mid-call): A received `peer-left`, cleaned up with 0 zombie sockets.
  - F3.8d (10 rapid create/join/end cycles): 10/10 connected & closed cleanly, 0 zombie sockets, 0 page errors.

## Final Clean Restart & Full Definition-of-Done Rerun

- **2026-12-04 14:38 +05:30** — Added 20-turn sliding context window + 4s LLM rate-limit throttle to `api/callshield.py`; wrote `README.md` and `DEMO_RUNBOOK.md`.
- Executed full clean-restart pipeline (`npm run build` + `start_securevoicebank.sh restart` + `test_f1_upload.py` + `test_f2_live.py` + `test_f3_voip_core.py` + `test_f3_fallbacks_drills.py`):
  - `npm run build`: PASS (`2.85s`).
  - `F1`: PASS (all 7 API fixtures + full Playwright UI + auto-save OFF/ON + History/Analytics).
  - `F2`: PASS (`speech.wav` 20s 5 windows & 1 history entry, `silence.wav`, permission-denied recovery).
  - `F3 Core`: PASS (privacy consent, room create/copy-invite/join, duration advancing, bidirectional WebRTC `ICE=connected` `running@44100 Hz`, Deepgram Nova-3 interim+final, Groq CallShield `B=CRITICAL (90)` / `A=LOW (5)` / `legit_notice=LOW (5)` / `prompt_injection=CRITICAL (90)`, independent toggles, mid-call Deepgram auto-reconnect `rc=1`, simulated timeout/429/malformed_json fallback + warnings, clean teardown, rejoin with same invite).
  - `F3 Fallbacks & Drills`: PASS (real `.env` Deepgram removed -> Vosk + degraded notice; invalid Groq -> local rules `CRITICAL (97)` + warning; `.env` restored verbatim `sha256` prefix `a626f5f6df02`; backend killed mid-call; peer leaves first; tab refresh mid-call; 10 rapid create/join/end cycles).
  - `F3 3-Minute Call` (`test_f3_3min_call.py`, 180.4s): PASS (`44/44` windows answered per peer, `0` skipped, `history=1` per peer).
- Services left running cleanly: Backend PID `1876334` (`127.0.0.1:8000`), Frontend PID `1877447` (`127.0.0.1:5173`).

## Release Engineering Verification Run (Live Readiness + Demo Prep)

- **2026-12-04 14:49 +05:30** — Clean restart (`start_securevoicebank.sh restart` -> Backend PID `1918721` on `127.0.0.1:8000`, Frontend PID `1919845` on `127.0.0.1:5173`), health check `200` direct & via Vite proxy, `npm run build` PASS (`2.82s`).
- Verified active config (booleans/names only): `cuda:0` (`NVIDIA RTX 4000 Ada Generation`), STT=`deepgram` (fallback `vosk`), AI=`groq` (fallback `local-rules`), `DEEPGRAM_API_KEY=True`, `SCAM_AI_PROVIDER=True`, `GROQ_API_KEY=True`, `GROQ_MODEL=True`, `GEMINI_API_KEY=False`, `GEMINI_MODEL=False`.
- Re-ran live smoke suites (`test_f1_upload.py`, `test_f2_live.py`, `test_f3_voip_core.py`):
  - `F1 OVERALL: PASS` (`speech.wav` 382.4 ms, `stereo.wav` 294.9 ms, `8khz.wav` 234.9 ms, `silence.wav` "No speech detected.", `short_0.5s.wav` & `corrupt.wav` & `large_22mb.wav` clean errors, UI history saved once per session, auto-save respected).
  - `F2 OVERALL: PASS` (20s fake-mic run -> 5 windows, 1 history entry; `silence.wav` -> silence state; denied -> recovered on retry).
  - `F3 CORE SUITE: PASS` (room `svb-ku4u-5n6q`, duration advancing, `scam_otp` -> `CRITICAL` 90, `benign` -> `LOW` 5, `legit_notice` -> `LOW` 10, `prompt_injection` -> `CRITICAL` 90, toggles, Deepgram auto-reconnect `rc=1`, simulated AI timeout/429/malformed_json warnings, clean hangup & rejoin).
- Populated git-ignored `demo_samples/` (`speech_tts.wav`, `silence.wav`, `scam_otp.wav`, `benign.wav`, `legit_notice.wav`, `corrupt.wav`, `oversized_22mb.wav`, `custom/`, `README.txt`), updated `.gitignore`, wrote `MANUAL_TEST_GUIDE.md`, and completed read-only Step 6 hygiene check (`6708` tracked `node_modules` files flagged, `0` secret hits, machine-specific strings reported).


## 2026-12-07 — Post-QA Surgical Fixes (9 Findings + `.gitignore`) & Full Re-Verification
- **Applied Fixes (minimal, surgical; contracts preserved):**
  1. `SecureVoiceBank-Backend/api/callshield.py`: Gated verbatim transcript logging behind `LOG_TRANSCRIPTS=true` (default `false`); default logs only `CALLSHIELD FINAL TRANSCRIPT (<engine>): chars=<len>`.
  2. `SecureVoiceBank-Backend/api/callshield.py` + `tests/test_f3_voip_core.py`: Gated `debug-kill-stt` and `debug-simulate-ai-error` behind `ENABLE_DEBUG_HOOKS=true` (default `false`); test temporarily enables flag and restores default `false` in `finally:`.
  3. `SecureVoiceBank-Demo/src/index.css`, `VoIPDetector.jsx`, `AudioAnalyzer.jsx`: Fixed `.voip-room-input` contrast to `15.52:1` text / `6.77:1` placeholder on `#ffffff` light theme; added `aria-label` to `.voip-room-input` and icon-only buttons.
  4. `SecureVoiceBank-Demo/src/utils/microphone.js` (new), `LiveDetector.jsx`, `VoIPDetector.jsx`: Shared mic helper mapping `NotFoundError`, `NotAllowedError`, `NotReadableError`, auto-retrying `OverconstrainedError` with `{ audio: true, video: false }`, preserving Retry without page reload, and rendering collapsible `<details>` with error name.
  5. `SecureVoiceBank-Backend/api/detection.py`, `api/live_detection.py`: Replaced full-body `await file.read()` with 1 MB chunked reads aborting immediately with HTTP `413` once >20 MB.
  6. `VoIPDetector.jsx`, `api/signaling.py`, `api/callshield.py`, `start_securevoicebank.sh`: 12-char CSPRNG room codes via `crypto.getRandomValues` (`svb-xxxx-xxxx-xxxx`), `MAX_ACTIVE_ROOMS = 200` (`room-limit` + close `4002`), `--ws-max-size 1048576` plus defensive 1 MB (`/ws/callshield`) and 64 KB (`/ws/{room_id}`) close `1009` checks.
  7. `AudioAnalyzer.jsx`, `index.css`: Rendered `speech_detected === false` ("No speech detected." / short speech) as neutral `.analysis-notice` (`role="status"`), not red `.analysis-error`.
  8. `SecureVoiceBank-Backend/ai/local_rules.py`: Added Vosk mishearing variants (`sheer`/`chair`/`ot p`/`ot tp`) while preserving negation handling (`never share your ot tp` -> `LOW (0)`).
  9. `App.jsx`, `Dashboard.jsx`, `LiveDetector.jsx`, `VoIPDetector.jsx`, `index.css`: Enforced exact 1 `<h1>` per page across all 7 pages.
  10. `.gitignore`: Added `demo_output/` (verified via `git check-ignore -v`). Updated `.env.example` with `LOG_TRANSCRIPTS=` and `ENABLE_DEBUG_HOOKS=` (variable names only).
- **Observed Verification Results (no secrets printed; `.env` sha256 prefix `3070c794c305` verified unchanged):**
  - `npm run build`: PASS (`2.77s`, 1894 modules).
  - Targeted fix suite (`qa_verify_all_fixes.py`): PASS — debug hooks disabled by default, WS max size `1009` on `/ws/callshield` (>1 MB) & `/ws/{room_id}` (>64 KB), 200 active rooms accepted & 201st rejected (`room-limit`, `4002`), `/api/live-detect` 22 MB HTTP `413`, local-rules `sheer the ot p` -> `CRITICAL (97)` & `never share your ot tp` -> `LOW (0)`, `.voip-room-input` contrast `15.52:1` / `6.77:1`, CSPRNG 12-char room codes, exact 1 `<h1>`/page + `0` overflow + `0` unlabeled inputs/buttons across all 7 pages (`1366x768` & `390x844`), full 4x2 mic error matrix PASS.
  - `tests/test_f1_upload.py`: PASS (7/7 API + 7/7 UI including neutral `.analysis-notice` + auto-save + History/Analytics).
  - `tests/test_f2_live.py`: PASS (20s speech 5 windows, silence state, blocked mic recovery + `<details>`).
  - `tests/test_f3_voip_core.py`: PASS (Deepgram + Groq, `scam_otp` HIGH `80`, `benign` LOW `5`, toggles, STT reconnect, timeout/429/malformed_json drills, `legit_notice` LOW `5`, `prompt_injection` CRITICAL `80`).
  - `tests/test_f3_fallbacks_drills.py`: PASS (Vosk + invalid Groq -> local-rules `CRITICAL (97)`, `.env` restored verbatim `3070c794c305`, backend kill, peer leaves, tab refresh, 10 rapid cycles).
  - `backend.log` transcript privacy check: PASS (`85` final transcripts logged as `CALLSHIELD FINAL TRANSCRIPT (deepgram): chars=<N>`, `0` verbatim transcript leaks).
  - 3-minute sustained call (`qa_3min.py`, `180.4s`): PASS (`44/44` answered, `0` skipped per peer; `sttEngine=deepgram`; `historyA=1`, `historyB=1`; transient Groq TPM 429 at `t=90s-150s` gracefully fell back to `local-rules` and Peer B auto-recovered to `groq` by `t=180.4s`).


## 2026-12-08 — Stages 1–4: Shared Preprocessing, Rolling Speech Accumulation & Stable Live Verdicts
- **Stage 1 — Shared Preprocessing & Mic Fallback Notice:**
  - `SecureVoiceBank-Backend/utils/audio_utils.py:51-72`: Added `decode_and_prepare_audio(input_path, input_suffix)` as the single shared decode -> mono -> anti-aliased `resample_poly` (once) -> 16 kHz `float32` pipeline for both `/api/detect` and `/api/live-detect`.
  - `SecureVoiceBank-Backend/api/detection.py:1-106`: Switched `_process_upload_detection` to `decode_and_prepare_audio`; verified bit-identical JSON SHA-256 across all 7 baseline fixtures (`speech.wav`, `stereo.wav`, `8khz.wav`, `silence.wav`, `short_0.5s.wav`, `speech.mp3`, `speech.m4a`).
  - `SecureVoiceBank-Demo/src/utils/microphone.js:1-92`: Added `MIC_PROCESSING_WARNING`, `getMicrophoneProcessingInfo`, and `attachMicMeta` so `OverconstrainedError` fallback to `{audio: true}` or active browser audio processing surfaces a visible warning and diagnostic flag.
- **Stage 2 — Rolling Speech-Window Accumulation (`SVB_LIVE_WINDOW_MODE`):**
  - `SecureVoiceBank-Backend/models/detector.py:136-156`: Added `detect_provisional_repeat(audio)` using DF-Arena's own tile/repeat padding for optional low-confidence collecting previews (excluded from verdicts).
  - `SecureVoiceBank-Backend/api/live_detection.py:1-470`: Implemented per-session bounded rolling PCM buffer (`SVB_LIVE_BUFFER_SECONDS=16`, max 200 sessions, TTL 120 s, per-session lock + `POST /api/live-detect/end` cleanup), Silero VAD over the rolling buffer (no chunk-edge splice cuts), non-overlapping full 64,600-sample contiguous speech windows (zero padded samples), `"collecting"` / `"no_speech"` / `"scored"` states, `SVB_DEBUG_DUMP_WINDOWS` (default `false`), and `legacy` mode fallback. Promoted default `DEFAULT_LIVE_WINDOW_MODE = "accumulate"` after T2–T4 passed.
  - `SecureVoiceBank-Backend/.env.example:8-16`: Documented new env flag names (`SVB_LIVE_WINDOW_MODE`, `SVB_LIVE_BUFFER_SECONDS`, `SVB_VERDICT_SMOOTHING_N`, `SVB_UNCERTAIN_LOW`, `SVB_UNCERTAIN_HIGH`, `SVB_MIN_SPEECH_FRACTION`, `SVB_DEBUG_DUMP_WINDOWS`).
- **Stage 3 — Stable Verdicts & UI:**
  - `SecureVoiceBank-Backend/api/live_detection.py:187-235`: Rolling median over last `N` (`SVB_VERDICT_SMOOTHING_N=3`) full-speech windows, `UNCERTAIN` band (`35%–55%`), low-confidence gating (`SVB_MIN_SPEECH_FRACTION=0.25`), preserving `45%` session threshold and existing API fields.
  - `SecureVoiceBank-Demo/src/components/LiveDetector.jsx` & `VoIPDetector.jsx` & `index.css`: Added `session_id` + `/api/live-detect/end` flush on Stop/Hangup/unload, visible `"Browser audio processing is on; accuracy may drop"` banner + VoIP Opus note, `"Collecting speech... X.X / 4.0 s"` UI state, `"UNCERTAIN"` verdict styling, honest VoIP summary breakdown (`"X AI, Y genuine, Z uncertain windows"`), and dev diagnostics fields. CallShield untouched.
- **Stage 4 — Observed Verification (`.env` sha256 `3070c794c305` unchanged; dumps deleted):**
  - T1 Upload regression (`test_f1_upload.py`): PASS (bit-identical hashes on all 7 fixtures).
  - T2 Pause-invariance spread (orig / 1s / 2s-50% / 3s): `speech.wav` `15.10 pp` (legacy) -> `1.17 pp` (accumulate); `scam_otp.wav` `9.08 pp` -> `0.36 pp`; `benign_long.wav` `35.94 pp` -> `3.04 pp`. Dump proof: legacy `padded_samples=[37560, 3192]` vs accumulate `padded_samples=[0, 0]`.
  - T3 Upload-vs-live (`orig`): `speech.wav` `+4.21 pp`, `scam_otp.wav` `-0.31 pp`, `benign_long.wav` `-1.90 pp` (0 verdict flips).
  - T4 All 7 TTS fixtures flagged `AI` in accumulate mode (0 flips).
  - T5 Edge cases & 3-min call: silence -> `no_speech`, 0.5s -> `collecting` (`0.47 s`), chunk-edge speech -> `collecting` then `scored` (`window_speech_fraction=1.0`), concurrent sessions isolated, mic fallback notice PASS on Live & VoIP, tab refresh & hangup -> `0` active sessions; 3-min two-peer call `44/44` answered / `0` skipped per peer, warm latency `232.2 ms`, RSS `1390.4 -> 1396.3 MB` across min 1–3.
  - T6 Regression: `test_f1_upload.py` PASS, `test_f2_live.py` PASS unmodified, `test_f3_voip_core.py` PASS (updated rejoin sleep `6.0 -> 10.0s` at line 241 for `+4s` full-window collection), `test_f3_fallbacks_drills.py` PASS (updated peer-leave sleep `6.0 -> 10.0s` at line 145), `npm run build` PASS (`2.79 s`).
  - T7 WebRTC loopback (`accumulate`): `speech.wav` `99.80%` (0 skip), `benign_long.wav` `99.78%` (0 skip), summary breakdown `"4 AI, 0 genuine, 0 uncertain windows (1 collecting, 0 low-confidence excluded)"`.


## 2026-12-08 — Stages 5 & 6: Real-File Evaluation Harness (`run_eval.sh`) & Documentation
- **Stage 5 — Evaluation Harness:**
  - `tools/eval_live_vs_upload.py:1-546` & `run_eval.sh:1-15` (new, executable): One-command evaluation harness for `demo_samples/custom/real_human/` and `demo_samples/custom/ai_clone/` (plus `--synthetic-smoke` and optional read-only `--threshold-sweep`). Inventories format, duration, Silero VAD speech fraction, and pause profile (`continuous` / `moderate_pauses` / `heavy_pauses`); runs upload, `live_legacy`, `live_accumulate`, `live_acc_proc_on`, `opus_24k`, `tel_8khz`, `noise_20db`, `noise_10db`, and `level_-30/-20/-10dbfs`; reports signed `upload − live_accumulate` per file and condition, TTFV by pause profile, per-class counts with `n < 30` small-sample caveat, writes git-ignored `demo_output/eval/eval_results.csv` and `demo_output/eval/eval_report.md`, cleans temp audio, and restores default `accumulate` mode.
  - Smoke run (`./run_eval.sh --synthetic-smoke --threshold-sweep`): **PASS** (`exit 0`, 4 clips across all 3 pause profiles). Observed mean `upload − live_acc`: `-1.49 pp` (clean), `-0.50 pp` (`opus_24k`), `-4.25 pp` (`tel_8khz`), `-2.31` to `-6.38 pp` (level `-30/-20/-10 dBFS`), and `-39.34 pp` / `-23.07 pp` under `20 dB` / `10 dB` synthetic white noise. TTFV by pause profile: `continuous` `9.94 s` (`+3.96 s`), `moderate_pauses` `9.60 s` (`+4.09 s`), `heavy_pauses` `13.59 s` (`+7.98 s`).
- **Stage 6 — Documentation:**
  - `README.md:7-118`: Documented `SVB_LIVE_WINDOW_MODE` (`accumulate` default / `legacy` rollback), all live/verdict/debug env flags, `"Collecting speech... X.X / 4.0 s"` and `"UNCERTAIN"` states, latency trade-off, `./run_eval.sh` workflow, **Live detection tips** (headphones, separate rooms, one speaker at a time), and honest limitations.
- **Integrity Verified:** `.env` `sha256` prefix `3070c794c305` unchanged; `demo_output/debug_windows/` deleted (`exists=False`); stack running in default `accumulate` mode.
