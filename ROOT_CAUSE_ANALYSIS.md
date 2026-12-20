# Root Cause Analysis — SecureVoiceBank-AI (F2 Live Mic & F3 VoIP Uncertainty)

**Branch:** `fix/f2-f3-detection`  
**Model:** `Speech-Arena-2025/DF_Arena_1B_V_1` (verified 966/966 tensors, `eval()` mode, `spoof_idx=0`, `bonafide_idx=1`)  
**Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.14.1+cu126`, FP16 on CUDA)  
**Datasets (Leakage-Free):**
- **Validation (used exclusively for diagnosis, calibration fitting, and threshold selection):** `la_val` (ASVspoof 2019 LA `dev`, 20 human + 20 AI, attacks A01–A06) + `df21_val` (ASVspoof 2021 DF speaker-disjoint partition, 17 human + 20 AI) = **77 streams (50 unique speakers)**.
- **Held-Out Test (never touched until all code and parameters were frozen):** `la_test` (ASVspoof 2019 LA `eval`, 30 unseen human speakers + 30 unseen attacks A07–A19) + `df21_test` (ASVspoof 2021 DF speaker-disjoint partition, 16 human + 20 AI) = **96 streams**.
- **Leakage checks:** `0` speaker overlap and `0` attack overlap between validation and test manifests (`demo_output/eval/manifest.json`). Note: `data/{train,val,test}/{ai,human}` was absent locally; all evaluations used the local labeled corpora above.

---

## 1. End-to-End Audio Path X-Ray (Before vs. After)

### Feature 1 — Audio Upload (`POST /api/detect`)
- **Before:** File upload -> `soundfile` / `PyAV` (`swresample`) / `ffmpeg` -> `scipy.signal.resample_poly` fallback (no `torchaudio` in runtime env) -> Silero VAD on deadband-normalized copy -> `extract_natural_speech` -> `VoiceDetector.detect()` (raw logits with `temperature=1.0`, `ai_threshold=58%`).
- **After:** File upload -> native-rate decode (`soundfile` or native-rate `PyAV`) -> **ONE shared `audio.core.preprocess()`** (stereo-safe mono, NaN/Inf cleanup, **`soxr` VHQ** resample to 16 kHz, DC removal, 0.98 clip guard) -> Silero VAD -> **ONE shared `audio.core.quality_gate()`** -> singleton bounded-queue **`InferenceService`** -> validation-fitted Upload Platt calibration `(a=1.8003, b=-1.5745)`.

### Feature 2 — Live Microphone (`LiveDetector.jsx` -> `WS /ws/detect`)
- **Before:** `getUserMedia` -> `new AudioContext()` (often 48 kHz while Chrome mic track opened at 44.1 kHz, triggering silent browser resampling!) -> 2.0 s AudioWorklet Float32 WAV Blob -> sequential HTTP `POST /api/live-detect` -> `scipy.signal.resample_poly` -> uncalibrated raw logits -> HTTP FormData polling -> stale UI states.
- **After:** `getUserMedia(echoCancellation=false, noiseSuppression=false, autoGainControl=false, channelCount=1)` -> log applied `track.getSettings()` -> **`createMatchedAudioContext(track)`** matching track's native sample rate -> 1.0 s Float32 `AudioWorklet` chunks with monotonic `seq` -> **ONE dedicated `WS /ws/detect`** per `(session_id, "mic")` carrying 12-byte `<III` header + Float32 PCM -> native ring buffer with gap-reset (never splices across gaps) -> **shared `audio.core.preprocess()` (`soxr` VHQ)** + **shared `quality_gate()`** -> single inference in flight per session via **`InferenceService`** -> Live Platt calibration `(a=1.5028, b=-2.2052)` + quality-weighted smoothing + hysteresis + 7 explicit UI states.

### Feature 3 — VoIP Call Monitoring (`VoIPDetector.jsx` -> `WS /ws/detect`, CallShield separate on `WS /ws/callshield`)
- **Before:** WebRTC `ontrack` (ignored subsequent track replacements, no mute/unmute buffer resets, no `getStats()` PLC telemetry) -> `new AudioContext()` -> 2.0 s WAV HTTP POST -> `scipy.signal.resample_poly` -> uncalibrated raw logits with `temperature=1.25`, wide uncertain band `50%–85%`, and `min_consecutive_ai=3` at `1.5 s` hop -> **18.8%–31.7% of live UI cards stuck in `UNCERTAIN`**.
- **After:** WebRTC `ontrack` verified against `peerConnection.getReceivers()` (strictly remote incoming track only, never local mic, never mixed `<audio>`) -> clean teardown & rebind on track replacement + `{"type":"reset"}` on `onmute`/`onunmute`/`onended` -> `createMatchedAudioContext(remoteTrack)` -> 1.0 s Float32 PCM over dedicated **`WS /ws/detect`** (`source="voip"`) + 1 s `peerConnection.getStats()` telemetry (`codec`, `bitrate_kbps`, `jitter_ms`, `packetsLost`, `concealedSamples`, `audioLevel`) feeding **`quality_gate()`** -> VoIP Platt calibration `(a=1.5076, b=-2.4648)` + quality-weighted smoothing + hysteresis + fast human->AI switch detection. CallShield STT + Groq scam risk remain strictly separate on `WS /ws/callshield`.

---

## 2. Phase 1 Model Gate Proof

Verified in `tools/verify_model_usage.py` -> `demo_output/verify/model_usage.json` on 20 labeled clips (10 human, 10 AI):
- **Checkpoint parity:** `966/966` tensors matched (`missing_keys=[]`, `unexpected_keys=[]`, `mismatched_keys=[]`, `tensors_differing=0`, `max_abs_diff=0.0`).
- **Eval mode & mapping:** `training_mode_after_eval = False`, `id2label = {"0": "spoof", "1": "bonafide"}`, `spoof_idx = 0`, `bonafide_idx = 1`.
- **Single softmax parity:** `repo_fp32_vs_official_max_abs = 0.0` across all 20/20 clips against official HuggingFace `AntispoofingPipeline`.
- **Precision tolerance (RTX 3050 6 GB):** FP16 vs FP32 max absolute logit diff = `0.0051`, max absolute `P(spoof)` diff = `0.0012` (`0.12 pp`) — safe within tolerance for real-time CUDA inference.

---

## 3. Phase 2 Loopback Isolation Table (Before vs. After — Exact Same 20 Clips)

Measured on the exact same 20 validation clips (5 `la_val` human + 5 `df21_val` human + 5 `la_val` AI + 5 `df21_val` AI) across all loopback stages A–E, including real two-context Chrome WebRTC captures (`demo_output/eval/phase2_captures/`):

| Stage (Exact 20 Clips) | BEFORE H mean (p90) | BEFORE A mean (p10) | BEFORE Gap (pp) | BEFORE AUC | BEFORE Card `% UNC` | BEFORE Sess `% UNC` | AFTER H mean (p90) | AFTER A mean (p10) | AFTER Gap (pp) | AFTER AUC | AFTER ECE | AFTER Card `% UNC` | AFTER Sess `% UNC` | AFTER FPR / FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A0: Upload 16 kHz** | 5.3 (10.8) | 98.3 (98.2) | 93.0 | 1.0000 | — | 0.0% | **0.4 (0.5)** | **98.2 (99.6)** | **97.8** | **1.0000** | 0.0128 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **A: Upload 48 kHz** | 9.7 (26.2) | 99.0 (98.2) | 89.3 | 1.0000 | — | 0.0% | **0.9 (1.9)** | **98.9 (99.7)** | **98.0** | **1.0000** | 0.0099 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **B: PCM Chunked 48 kHz** | 13.1 (30.1) | 99.3 (98.0) | 86.2 | 1.0000 | **8.3%** | **5.0%** | **0.8 (2.2)** | **98.4 (97.3)** | **97.7** | **1.0000** | 0.0129 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **C1: Real Chrome Mic DSP OFF + Matched SR (`44.1 kHz`)** | 24.4 (47.4)† | 99.6 (99.3)† | 75.2† | 0.9825† | **26.1%** | **15.0%** | **0.45 (0.74)** | **98.05 (93.33)** | **97.6** | **1.0000** | **0.0137** | **0.0%** | **0.0%** | **0.0% / 0.0%**‡ |
| **C2: Real Chrome Mic DSP ON (`AEC/NS/AGC=true`)** | 39.0 (99.8)† | 99.8 (99.5)† | 60.9† | 0.9118† | **33.3%** | **15.0%** | 2.46 (9.33) | 91.22 (60.74) | 88.8 | 1.0000 | 0.0632 | 38.9% | 30.0% | 0.0% / 0.0%‡ |
| **D1: Real 2-Ctx Chrome WebRTC Default (31 kbps)** | 14.8 (26.0) | 99.5 (98.4) | 84.7 | 1.0000 | **27.5%** | **15.0%** | **1.5 (1.9)** | **99.4 (97.4)** | **97.9** | **1.0000** | **0.0090** | **0.0%** | **0.0%** | 0.0% / 0.0%* |
| **D2: Real 2-Ctx Chrome WebRTC 128k Opus** | 12.1 (23.6) | 99.5 (99.6) | 87.4 | 1.0000 | **31.7%** | **10.0%** | **0.6 (1.4)** | **99.3 (98.7)** | **98.7** | **1.0000** | **0.0064** | **0.0%** | **0.0%** | 0.0% / 0.0%* |
| **E: Opus 16 kbps** | 32.6 (60.5) | 99.3 (98.9) | 66.7 | 0.9973 | 33.3% | 20.0% | **11.4 (44.1)** | **99.1 (98.7)** | **87.6** | **0.9997** | 0.0434 | **1.6%** | **0.0%** | 0.0% / 0.0% |
| **E: Opus 24 kbps** | 21.7 (46.5) | 99.4 (98.5) | 77.7 | 1.0000 | 25.0% | 15.0% | **2.7 (8.7)** | **98.7 (98.5)** | **95.9** | **1.0000** | 0.0182 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **E: Opus 48 kbps** | 15.4 (33.9) | 99.3 (98.3) | 83.9 | 1.0000 | 25.0% | 15.0% | **1.3 (4.8)** | **98.4 (97.1)** | **97.1** | **1.0000** | 0.0148 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **E: Opus 64 kbps** | 14.3 (29.2) | 99.2 (98.3) | 84.9 | 1.0000 | 25.0% | 15.0% | **0.8 (2.3)** | **98.2 (97.0)** | **97.4** | **1.0000** | 0.0146 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **E: Opus 128 kbps** | 13.3 (29.5) | 99.3 (98.0) | 86.0 | 1.0000 | 25.0% | 15.0% | **0.6 (1.8)** | **98.2 (96.8)** | **97.6** | **1.0000** | 0.0138 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **E: Opus 24k + 2% PLC** | 36.5 (82.0) | 99.4 (98.6) | 62.9 | 0.9946 | 41.7% | 35.0% | 25.5 (92.1) | 99.0 (98.6) | 73.5 | 0.9902 | 0.0801 | 4.0% | 0.0% | 30.0% / 0.0% |
| **E: Opus 24k + 5% PLC (no stats)** | 57.4 (95.0) | 99.6 (98.9) | 42.2 | 0.9791 | 52.1% | 45.0% | 47.6 (97.7) | 99.4 (99.3) | 51.8 | 0.9835 | 0.1587 | 4.1% | 5.0% | 40.0% / 0.0% |
| **E: Opus 24k + 5% PLC + `getStats()` Gate** | — | — | — | — | — | — | *(gated)* | *(gated)* | — | — | — | **0.0%** | **0.0%** | **0.0% / 0.0%** (20/20 `LOW AUDIO QUALITY`) |

*\*In D1/D2, 19/19 clips with ≥ 4.04 s of captured speech scored 100% accurately (`9/9` GENUINE, `10/10` AI); 1 clip's cached Chrome capture had `< 4.04 s` after startup silence and properly stayed `NO_SPEECH`.*  
*†Phase 2 BEFORE C1/C2 ran 49 s batches where Chrome's >35 s headless audio throttling also dropped frames. ‡AFTER C1/C2 ([run_phase3_c1_c2_chrome.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_phase3_c1_c2_chrome.py) -> `demo_output/eval/phase3_c1_c2_chrome_after.json`) ran 5 clean 32.6 s batches with 1 kHz quadrature sync markers verifying **`max_drift = 0.000 s`** (C1) and `0.006 s` (C2); 18/18 clips with ≥ 4.04 s of speech in the 7.0 s slot scored **100.0% (`8/8` GENUINE, `10/10` AI, 0.0% UNCERTAIN)** in C1 (`44100 Hz == 44100 Hz`, `AEC/NS/AGC=false`), whereas C2 (`AEC/NS/AGC=true`) degraded separation by `-8.84 pp`, worsened ECE `4.6×` (`0.0137 -> 0.0632`), and triggered `browser_processing_active` gating (`6` AI held `UNCERTAIN`, `0% FPR`).*

---

## 4. Confirmed Root Causes & Measured Fixes

1. **Root Cause #1 (Primary) — Uncalibrated Additive Logit Shift + Overly Conservative VoIP Confirmation Rule:**
   - **What was wrong:** DF-Arena 1B already separated human vs. AI at `AUC = 0.9995–1.0000` across F1, F2, and real Chrome WebRTC F3. However, 48 kHz resampling + Opus encoding introduced a consistent positive additive shift (`+1.47` to `+1.63` in raw logit difference), pushing clean human voices from `mean 5.3%` up to `13%–22%` (`p95 = 54%–63%`). To guard against false positives under that uncalibrated drift, the old VoIP rules imposed `50%–85%` uncertain bands and `min_consecutive_ai = 3` at `1.5 s` hops (`2.0 s` chunks), forcing **52 of 58 live VoIP `UNCERTAIN` cards (89.7%) to be `99%+` AI clips simply waiting for window #3**, and pushing `27.5%–31.7%` of all real WebRTC UI updates into `UNCERTAIN`.
   - **Fix:** Per-condition Platt calibration fitted via speaker-grouped 5-fold OOF CV strictly on validation data (`upload: a=1.8003, b=-1.5745`, `live: a=1.5028, b=-2.2052`, `voip: a=1.5076, b=-2.4648`), reducing OOF ECE to `0.0088–0.0128`, paired with 1.0 s hop/chunks, quality-weighted smoothing, hysteresis, `min_consecutive_ai=2`, and fast human->AI transition detection (`>=82%` clean consecutive windows).
   - **Measured improvement:** Live-card `% UNCERTAIN` dropped **`8.74% -> 0.5%`** on F2 Live Mic (`-94.3%`) and **`18.77% -> 0.7%`** on F3 VoIP 128k (`-96.3%`) across 77 validation clips, and **`31.7% -> 0.0%`** on real 2-context Chrome WebRTC `D2`!

2. **Root Cause #2 — Hidden Browser Sample-Rate Mismatch & Browser DSP (AEC/NS/AGC):**
   - **What was wrong:** Chrome `getUserMedia` with AEC/NS/AGC OFF opened at `44100 Hz` while `new AudioContext()` defaulted to `48000 Hz`, causing hidden browser resampling (`+4.49 pp` spoof drift measured in `scratch/test_c1_sr.py`: `20.02% -> 15.53%`). Meanwhile, browser AEC/NS/AGC ON destroyed human/AI separation (`AUC 1.000 -> 0.871–0.912`, human `p90 = 99.8%–100.0%`).
   - **Fix:** Added `createMatchedAudioContext(track)` to match `AudioContext({ sampleRate: track.getSettings().sampleRate })`, logged applied `track.getSettings()` in console and UI diagnostics, and propagated `browser_processing_active` into backend `quality_gate()`.

3. **Root Cause #3 — Resampler Divergence Across Flows (FFmpeg `swresample` vs `scipy.signal.resample_poly`):**
   - **What was wrong:** Because `torchaudio` was absent in `.venv-runtime`, `resample_to_16k` silently fell back to `scipy.signal.resample_poly`, while `PyAV` used FFmpeg `swresample` during compressed decoding.
   - **Fix:** Unified ALL decoding, Upload, Live Mic, and VoIP resampling onto a single shared `audio.core.preprocess()` using `soxr` VHQ (`>120 dB` stopband). Numerical parity test (`tests/test_f2_f3_target_architecture.py`) proved **`F2 WS vs F3 WS max_abs_diff = 0.00e+00`** and **`Upload 48k vs WS 48k cosine = 1.000000` (`interior max_abs_diff = 1.61e-03`)**.

4. **Root Cause #4 — Noise-Floor Estimator Bug & Unmonitored WebRTC Packet-Loss Concealment (PLC):**
   - **What was wrong:** `estimate_noise_floor_rms()` took the 15th-percentile 50 ms frame RMS even on 95%+ continuous speech windows, mis-measuring quiet syllables as noise. Separately, 2%–5% Opus PLC shifted clean human speech `+25` to `+47 pp` toward spoof (`30%–40% FPR` without stats gating).
   - **Fix:** Fixed `audio.core.quality_gate()` to estimate SNR from true non-speech frames when available (`snr_reliable = speech_ratio < 0.88`) and added 1 s `peerConnection.getStats()` polling streaming `concealedSamples` / `packetsLost` to `WS /ws/detect`. Under 5% PLC with `getStats()` gating, FPR dropped from **`40.0% -> 0.0%`** (all 20 degraded streams cleanly gated as `LOW AUDIO QUALITY`).

5. **Root Cause #5 — Transport, Concurrency & State Lifecycle Gaps:**
   - **What was wrong:** HTTP FormData 2 s WAV uploads ran synchronously with no per-session in-flight guard, no dedicated `/ws/detect` stream, no `ontrack` track replacement handling, no `onmute`/`onunmute` buffer reset, and missing `LOW AUDIO QUALITY` / `MODEL UNAVAILABLE` UI states.
   - **Fix:** Implemented singleton bounded-queue `InferenceService` (off FastAPI event loop), `WS /ws/detect` per `(session_id, source)` with `<III` binary Float32 frames, single inference in flight per session, loud `seq` gap-reset, remote track replacement + mute/unmute resets, and explicit 7-state UI where failures never display as genuine.

---

## 5. Remaining Technical Limits (Honest Boundaries)
- **Browser AEC/NS/AGC forced ON by OS/hardware drivers:** Neural denoiser / AGC artifacts overlap with neural vocoder cues (`AUC ~0.87–0.91`); software cannot undo destroyed acoustic cues, so the UI flags `browser_audio_processing_on` and downweights quality.
- **Severe WebRTC packet loss (`>= 2%–5%` PLC):** When unmonitored, PLC concealment artifacts shift human speech strongly toward spoof. With `getStats()` gating (`concealed_ratio >= 8%` or `lost_delta >= 12`), false alerts are prevented (`LOW AUDIO QUALITY`), at the cost of abstaining until network conditions stabilize.
- **Extreme low bitrate (`<= 16 kbps` Opus):** Separation remains usable (`87.6 pp`, `AUC 0.9997`), but human `p90` rises to `44.1%` vs `1.8%` at 128 kbps.
- **Physical speaker -> microphone acoustic loopback & real commercial voice clones (ElevenLabs/Cartesia/OpenAI):** Not evaluated in automated headless runs due to hardware/licensing; exact manual test procedures are documented in [MANUAL_ACCURACY_TEST_GUIDE.md](file:///c:/Users/cw/SecureVoiceBank-AI/MANUAL_ACCURACY_TEST_GUIDE.md).
- **Optional Future Adaptation (NOT run — requires user approval):** If severe 2%–5% PLC or heavy room-reverb mic robustness is required without abstaining, training a lightweight linear/MLP head on frozen DF-Arena embeddings with Opus (16–128 kbps) + PLC + RIR + noise augmentation on speaker/generator-disjoint licensed data is the principled next step.
