# Accuracy & Architecture Changelog — SecureVoiceBank-AI (`fix/f2-f3-detection`)

Every change below documents: **what was wrong**, **why it caused uncertainty or accuracy loss**, **what changed**, **how it was tested**, **measured improvement**, and **remaining limitations**.

---

## 1. Unified Shared Audio Core (`audio/core.py`, `audio/preprocessing.py`, `utils/audio_utils.py`)
- **What was wrong:** `utils/audio_utils.py` silently fell back to `scipy.signal.resample_poly` (because `torchaudio` was absent in `.venv-runtime`), while `audio/preprocessing.py` and in-memory PyAV used FFmpeg `swresample` during compressed audio decoding. Additionally, `estimate_noise_floor_rms()` used the 15th-percentile 50 ms frame RMS even on 95%+ continuous VAD speech windows, mis-measuring quiet syllables as background noise.
- **Why it caused uncertainty:** Different resamplers altered spectral rolloff near 7.6–8.0 kHz inconsistently across Upload vs. Live vs. VoIP, and mis-estimated SNR could falsely flag clean continuous speech as noisy/degraded.
- **What changed:**
  - Created [core.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/audio/core.py) with ONE `preprocess()` (phase-coherent mono mix, NaN/Inf cleanup, `soxr` VHQ resampling to 16 kHz, DC offset removal, 0.98 clip guard — no denoising, compression, or extra normalization) and ONE `quality_gate()` (RMS dBFS, peak, clipping %, zero-dropout fraction, Silero VAD speech ratio, non-speech-aware SNR, echo/double-talk detection, browser processing flag, and WebRTC PLC `concealedSamples` / `packetsLost` gating returning explicit `OK | COLLECTING_SPEECH | NO_SPEECH | LOW_AUDIO_QUALITY`).
  - Updated [preprocessing.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/audio/preprocessing.py) and [audio_utils.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/utils/audio_utils.py) so PyAV decodes at native rate and routes ALL resampling through `audio.core.preprocess()`.
  - Updated [detector.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/models/detector.py) to apply identical per-window `shared_preprocess()` and `shared_quality_gate()`.
- **How it was tested:** `test_shared_preprocessing_numerical_parity_all_three_flows` ([test_f2_f3_target_architecture.py](file:///c:/Users/cw/SecureVoiceBank-AI/tests/test_f2_f3_target_architecture.py)), `test_step0_upload_vs_live_tensor_parity_zero_lag`, `test_step2_resampler_preserves_full_passband_and_rejects_aliasing`.
- **Measured improvement:** Exact numerical parity **`F2 WS vs F3 WS max_abs_diff = 0.00e+00`**; **`Upload 48 kHz vs F2/F3 WS cosine = 1.000000`** (`interior max_abs_diff = 1.61e-03`); 7.5 kHz passband droop `< 1.0 dB` and 12→4 kHz alias rejection `> 60 dB`.
- **Remaining limitations:** Tiny `~1.6e-3` sample difference on the final ~2 ms of a streaming ring buffer compared to a full uploaded file due to causal FIR filter boundary termination (zero impact on verdicts; `raw_spoof` diff `< 0.01`).

---

## 2. Singleton Off-Event-Loop Bounded-Queue Inference Service (`models/inference_service.py`, `models/shared.py`, `main.py`, `api/detection.py`)
- **What was wrong:** Model forward passes ran directly via synchronous `detector` calls without a bounded queue, without explicit `READY | DEGRADED | UNAVAILABLE` status reporting, and without structured `503 MODEL UNAVAILABLE` propagation on failures.
- **Why it caused uncertainty / risk:** Concurrent traffic could queue unbounded latency, CPU fallback was not explicitly surfaced as `DEGRADED`, and inference failures risked leaving stale or ambiguous UI status.
- **What changed:**
  - Created [inference_service.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/models/inference_service.py) running DF-Arena 1B on a dedicated worker thread off the FastAPI event loop with bounded queue (`SVB_INFERENCE_QUEUE_MAX`, default 32), CUDA auto-detect + explicit `DEGRADED` CPU fallback, latency telemetry, and `ModelUnavailableError` / `InferenceQueueFullError`.
  - Updated [detection.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/api/detection.py) to route Upload through `inference_service.submit_sync()` and return HTTP `503` with `ui_state: "MODEL UNAVAILABLE"` on outage.
  - Upgraded `GET /api/health` in [main.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/main.py) to expose full `inference_service.get_health()` (`model_status`, `degraded`, `device`, `dtype`, `eval_mode`, `label_mapping`, `queue_depth`, latency).
- **How it was tested:** `test_model_health_eval_label_mapping_and_reference_parity`, `test_silence_insufficient_speech_low_quality_and_model_unavailable` (mocking `ModelUnavailableError` on both Upload and WS).
- **Measured improvement:** Verified HTTP `503` + `MODEL UNAVAILABLE` on Upload and `state="model_unavailable"` / `ui_state="MODEL UNAVAILABLE"` on WS (never `GENUINE VOICE`); mean CUDA window latency `78.97–84.44 ms` (`p95 < 88 ms` on live/VoIP).
- **Remaining limitations:** Single GPU worker serializes multi-session bursts; bounded queue (`32`) protects against OOM/runaway lag by shedding excess load as `MODEL UNAVAILABLE` / `busy_buffered`.

---

## 3. Validation-Fitted Per-Condition Platt Calibration & Temporal Decision Engine (`models/temporal.py`)
- **What was wrong:** Raw DF-Arena 1B logits shifted positively (`+1.47` to `+1.63` logit diff) under 48 kHz resampling and Opus compression, raising raw human scores from `5.3%` up to `13%–22%` (`p95 = 54%–63%`). Compensatory pre-fix VoIP heuristics (`50%–85%` uncertain band, `min_consecutive_ai = 3` at `1.5 s` hop) forced `18.8%–31.7%` of live UI cards (including `89.7%` of true AI clips waiting for window #3) into `UNCERTAIN`.
- **Why it caused uncertainty:** Uncalibrated additive logit bias overlapped human tails with decision thresholds, while a 3-window consecutive gate over 2 s chunks delayed every AI alert into `UNCERTAIN` for 2 full windows.
- **What changed:**
  - Fitted per-condition Platt scaling via speaker-grouped 5-fold OOF CV strictly on `la_val + df21_val` (`tools/fit_calibration_val.py`):
    - Upload: `(a=1.8003, b=-1.5745)`
    - Live Mic: `(a=1.5028, b=-2.2052)`
    - VoIP: `(a=1.5076, b=-2.4648)`
  - Rewrote [temporal.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/models/temporal.py) with separated `window_score`, `smoothed_score` (quality-weighted 70% median / 30% mean), `calibrated_probability` (gated on `calibration_verified`), `session_verdict`, hysteresis (`enter/exit` thresholds), overlap-aware `effective_independent_windows` ($N_{\text{eff}} = 1 + (K-1)\frac{\text{hop}}{W}$), `1.0 s` hop (`16000` samples), `min_consecutive_ai = 2`, fast human→AI switch detection (`>= 80–82%` clean consecutive windows), and 7 exact UI state labels.
  - Fixed `mixed_speech_detected` flag in `TemporalVoiceAggregator.evaluate()` when sustained rolling AI follows genuine windows.
- **How it was tested:** Validation comparison (`tools/run_phase3_4_eval.py`, `tools/run_phase3_4_chrome_after.py`), one-time untouched held-out test (`tools/run_final_heldout_test.py`, `N=96`), and transition tests (`test_mixed_voice_human_to_ai_and_ai_to_human_transitions`).
- **Measured improvement:**
  - OOF ECE dropped: Upload `0.0387 -> 0.0088`, Live `0.0505 -> 0.0128`, VoIP `0.0624 -> 0.0097`.
  - Validation 77-clip live-card `% UNCERTAIN` dropped: **F2 `8.74% -> 0.50%`**, **F3 128k `18.77% -> 0.70%`**, **F3 24k `19.48% -> 1.60%`**.
  - Real 2-ctx Chrome WebRTC (`D2`, 20 clips): gap **`87.4 -> 98.7 pp`**, live-card `% UNCERTAIN` **`31.7% -> 0.0%`**, session `% UNCERTAIN` **`10.0% -> 0.0%`**.
  - Untouched Held-Out Test (`N=96`, 94 streams with `≥ 4.04 s` speech): **100.0% decided balanced accuracy**, **`0.0%` FPR**, **`0.0%` FNR**, **`0.0%` session `UNCERTAIN`**, **`0.59%–0.88%` live-card `UNCERTAIN`**, `ECE 0.0088–0.0097`, Human→AI transition delay **`4.0 s` mean**.
- **Remaining limitations:** Calibration was fitted on ASVspoof 2019 LA + ASVspoof 2021 DF; new unseen acoustic environments (extreme room reverb or low-cost laptop speakers) should be re-verified via the manual guide.

---

## 4. Dedicated Per-`(session, source)` WebSocket Streaming & Session Layer (`api/ws_detection.py`, `api/live_detection.py`)
- **What was wrong:** Live and VoIP used sequential HTTP FormData WAV uploads keyed only by `session_id`, lacked a per-session single-inference-in-flight guard, returned `collecting`/`no_speech` instead of `LOW AUDIO QUALITY` on degraded windows, and lacked explicit `reset` or WebRTC `getStats()` ingestion.
- **Why it caused uncertainty / bugs:** HTTP overhead and 2 s chunking delayed first verdicts and updates; lack of `(session, source)` keying risked collisions if reused; unmonitored WebRTC PLC shifted human speech `+25 to +47 pp` toward spoof (`40% FPR` at 5% PLC).
- **What changed:**
  - Created [ws_detection.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/api/ws_detection.py) (`WS /ws/detect`) supporting JSON `config`/`stats`/`reset`/`end`/`ping` and 12-byte `<III` binary Float32 PCM frames.
  - Upgraded [live_detection.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/api/live_detection.py) to key sessions by `(session_id, source_mode)`, enforce `infer_in_flight` (buffering PCM continuously while avoiding concurrent per-session GPU runs), reset rolling buffers on `seq` gaps (loudly tracking `gap_count`/`dropped_chunks`/`out_of_order_chunks`), ingest WebRTC `getStats()` PLC metrics into `quality_gate()`, emit explicit `LOW AUDIO QUALITY` and `MODEL UNAVAILABLE` states, and clean up automatically on disconnect/reconnect.
  - Updated [debug_audio.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/utils/debug_audio.py) to record `platt_a`, `platt_b`, `calibration_verified`, and `quality_gate` status/flags (remains off by default).
- **How it was tested:** `test_ws_buffer_continuity_gap_reset_and_client_reset`, `test_concurrent_sessions_and_reconnect_no_stale_contamination`, `test_js_pack_pcm_ws_frame_matches_python_binary_protocol`, Phase 2 PLC stats-gate experiment.
- **Measured improvement:** Under 5% Opus PLC, `getStats()` gating reduced FPR from **`40.0% -> 0.0%`** (20/20 cleanly gated as `LOW AUDIO QUALITY`); zero cross-session contamination on dual-source shared session IDs and abrupt disconnect/reconnects.
- **Remaining limitations:** During sustained severe network packet loss (`>= 8%` concealed samples), scoring pauses in `LOW AUDIO QUALITY` until loss recovers.

---

## 5. Frontend Capture, Matched AudioContext, WebRTC Remote Isolation & 7-State UI (`pcm-recorder-worklet.js`, `audioEncode.js`, `LiveDetector.jsx`, `VoIPDetector.jsx`, `AudioAnalyzer.jsx`, `Dashboard.jsx`)
- **What was wrong:**
  - `new AudioContext()` opened at 48 kHz even when Chrome `getUserMedia` opened at 44.1 kHz (`+4.49 pp` human spoof drift).
  - Worklet emitted 2.0 s chunks over HTTP WAV FormData instead of 1.0 s binary Float32 frames over WebSocket.
  - `VoIPDetector.jsx` ignored subsequent `ontrack` track replacements, did not reset buffers on remote `onmute`/`onunmute`/`onended`, did not poll `peerConnection.getStats()`, and lacked `LOW AUDIO QUALITY` / `MODEL UNAVAILABLE` UI states and production diagnostics panel.
  - `AudioAnalyzer.jsx` rendered `[object Object]` if HTTP 503 returned a structured `detail` object; `Dashboard.jsx` did not distinguish `DEGRADED` / `UNAVAILABLE` model status from `SYSTEM ONLINE`.
- **What changed:**
  - Updated [pcm-recorder-worklet.js](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/pcm-recorder-worklet.js) to emit 1.0 s Float32 chunks with `seq`, `startSample`, `rms`, `peak`, `clippingPct` (preserving ~200 ms CallShield STT frames).
  - Added `packPcmWsFrame()` and `createMatchedAudioContext(track)` to [audioEncode.js](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/utils/audioEncode.js).
  - Rewrote [LiveDetector.jsx](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/components/LiveDetector.jsx) and upgraded [VoIPDetector.jsx](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/components/VoIPDetector.jsx) for `/ws/detect`, matched `AudioContext`, remote-only `ontrack` replacement + mute/unmute resets, 1 s `getStats()` polling, all 7 UI states, separate window/smoothed/calibrated scores, quality/latency/window metrics, and collapsible diagnostics panels while keeping CallShield completely separate.
  - Updated [AudioAnalyzer.jsx](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/components/AudioAnalyzer.jsx) and [Dashboard.jsx](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/pages/Dashboard.jsx) for structured `503 MODEL UNAVAILABLE` and `DEGRADED (CPU)` health status.
- **How it was tested:** `npm run build` (clean production bundle), Node wire-format parity tests, two-browser Chrome WebRTC E2E test (`tools/run_two_browser_webrtc_e2e.py` — results recorded in [VOIP_ACCURACY_REPORT.md](file:///c:/Users/cw/SecureVoiceBank-AI/VOIP_ACCURACY_REPORT.md)), zero-drop sync-locked real-Chrome `C1` vs `C2` browser-DSP A/B benchmark (`tools/run_phase3_c1_c2_chrome.py`), and live full-stack non-regression E2E (`tools/run_fullstack_nonregression_e2e.py`) covering F1 upload API/UI, F2 silence UI, and simultaneous F3 VoIP + CallShield (`deepgram` STT) with post-call summary & history.
- **Measured improvement:** Eliminated Chrome 44.1→48 kHz resample drift (`-4.49 pp` spoof reduction on isolated test), halved chunk update cadence (`2.0 s -> 1.0 s`), eliminated WAV/FormData serialization overhead, and prevented stale audio contamination across track mute/replacement. In the zero-drop real-Chrome `C1` (DSP OFF + matched `44.1 kHz` `AudioContext`) vs `C2` (DSP ON + `48 kHz`) benchmark (`max_drift = 0.000 s` / `0.006 s`), `C1` achieved **`97.60 pp`** gap, **`AUC = 1.0000`**, **`ECE = 0.0137`**, **`0.0%` card & session `UNCERTAIN`**, and **`100.0%` (`18/18`) decided accuracy**, while `C2` dropped **`-8.84 pp`** (`88.76 pp`), worsened ECE **`4.6×`** (`0.0632`), and pushed **`38.89%`** of cards into `UNCERTAIN` (`0%` FPR due to `browser_processing_active` gating). Simultaneous F3 VoIP + CallShield live E2E verified both WebSockets (`/ws/detect` + `/ws/callshield`) active on both peers (`stt_engines=['deepgram', 'deepgram']`), `0` page errors, and post-call summaries/history saved cleanly.
- **Remaining limitations:** Browsers on some hardware may still enforce OS-level AEC/NS/AGC despite `false` constraints (now detected via `track.getSettings()`, warned in UI, and flagged in `quality_gate`).

---

## 6. Other Issues Found (Bugs, Security, Stability & Performance)

### Fixed In-Scope
1. **[Medium — Bug] `mixed_speech_detected` stayed `False` on sustained mixed human+AI calls:** Fixed in [temporal.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/models/temporal.py) when `rolling_ai_confirmed` triggers after prior genuine windows.
2. **[Medium — Bug] 3%–5% WebRTC PLC could latch a false `AI` session verdict at call end:** In [temporal.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/models/temporal.py), `classify_window_state()` only marked `plc_ratio >= 0.06` as `severe_degradation`, allowing 3%–5% PLC-corrupted windows (which Phase 2 Stage E proved shift genuine humans up to 95%) to stay `UNCERTAIN` live but latch `_sustained_ai_block_detected` and flip `for_final_report=True` to `AI`. **Fixed:** Included `webrtc_concealed_ratio >= 0.03` or `webrtc_packets_lost_delta >= 4` in `severe_degradation`; verified `0` false AI alerts under 16 kbps Opus + 3% PLC (`test_voip_genuine_15db_pink_noise_and_16kbps_plc_zero_false_ai`).
3. **[Medium — Bug] Acoustic echo detector threshold `0.52` exceeded theoretical single-tap autocorrelation ceiling (`0.50`):** In [core.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/audio/core.py), envelope autocorrelation of $y[n] = x[n] + \alpha x[n-d]$ cannot exceed $\frac{\alpha}{1+\alpha^2} \le 0.50$. **Fixed:** Replaced with a band-limited (`150–6500 Hz`) real-cepstrum peak z-score over lags `35–220 ms` (`z > 24.0`), measured on all 77 validation clips at `max clean z = 13.95` (`Opus 24k max z = 15.49`) vs `alpha = 0.35 echo min z = 41.66` (`77/77` detection, `0/77` false triggers); verified on real speech in `test_callshield_independence_and_echo_quality_gate`.
4. **[Low — UI Accessibility] Dark-mode `.voip-diagnostics` CSS inside light-mode theme:** Restyled `.voip-diagnostics` and `.voip-diag-grid` in [index.css](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/index.css) from dark translucent background + violet text to crisp light slate cards (`#f8fafc` / `#ffffff`, `#4338ca` summary, `#0f172a` values); verified visually across all views via headless Chrome screenshots (`0` page errors, clean `vite build`).
5. **[Medium — Bug] `AudioAnalyzer.jsx` crashed/mangled HTTP 503 JSON object details:** Fixed error detail parsing in [AudioAnalyzer.jsx](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Demo/src/components/AudioAnalyzer.jsx).
6. **[Medium — Bug] CORS hardcoded only ports `5173` and `5175`:** Added `allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"` in [main.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/main.py) so alternate Windows dev ports work cleanly.
7. **[Low — Test Portability] `test_accuracy_and_pipeline_regression.py` imported `torchaudio` unconditionally:** Switched `_upsample()` to `soxr.resample(..., quality="VHQ")` to match `.venv-runtime`.
8. **[Low — Bug] `tools/verify_model_usage.py` failed to instantiate custom `AntispoofingPipeline`:** Fixed dynamic loader in [verify_model_usage.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/verify_model_usage.py) to use `transformers.pipeline("antispoofing", trust_remote_code=True)`.

### Additional Verification Completed
- **Live Groq CallShield API (`test_ai_provider.py`):** Confirmed `provider: groq`, `fallback_used: False`, `risk_level: HIGH`, `risk_score: 80`, `latency_ms: 1254.4 ms`.
- **Expanded Permanent Pytest Regression Suite:** **24/24 runnable tests PASSED** (`0` failed; 10 external-corpus skips in legacy `test_voip_authenticity_regression.py` now fully covered on real ASVspoof audio in `test_f2_f3_target_architecture.py` including turn-taking, interrupted bursts, 15 dB pink room noise, 16 kbps Opus + 3% PLC, acoustic echo gating, and CallShield independence).

### Remaining Issues Logged by Severity (Out of Scope / Environment)
1. **[High — Security / Deployment] No authentication or rate limiting on `/api/detect`, `/api/live-detect`, `/ws/detect`, `/ws/callshield`, or `/ws/{room_id}`:** Currently suited for local/trusted networks. Before public deployment, add JWT/API-key auth, per-IP WebSocket connection limits, and TLS/WSS termination.
2. **[High — Security / Secrets] API keys stored in local `.env`:** `SecureVoiceBank-Backend/.env` is git-ignored (verified never committed), but keys should be rotated before any production deployment and managed via a secret manager.
3. **[Medium — Signaling Security] Room codes on `/ws/{room_id}` rely solely on client-generated entropy:** No server-side room token expiration or participant authentication in [signaling.py](file:///c:/Users/cw/SecureVoiceBank-AI/SecureVoiceBank-Backend/api/signaling.py).
4. **[Medium — Host Environment] Windows `WinError 10013` (WinNAT excluded port ranges) & occasional transient `WinError 10053` on outbound Deepgram WSS:** Localhost ports `5173`/`8000` can hit Windows socket permission blocks (`EACCES`; use unblocked ports such as `8006`/`5186`), and host firewall/socket resets can occasionally affect outbound `wss://api.deepgram.com` connections (`DeepgramTranscriber` automatically retries and connected cleanly as `deepgram` on both peers during the simultaneous F3 + CallShield E2E run).
5. **[Low — Compatibility] `torch.jit.load` FutureWarning in Silero VAD (`audio/vad.py`):** PyTorch 2.14 emits a deprecation warning for `torch.jit.load`; future PyTorch releases may require migrating Silero VAD loading to ONNX or `torch.export`.
6. **[Low — Architecture] Single-process in-memory session registry (`_sessions`):** Scaling beyond a single Uvicorn worker requires sticky WebSocket routing or Redis-backed session metadata.
