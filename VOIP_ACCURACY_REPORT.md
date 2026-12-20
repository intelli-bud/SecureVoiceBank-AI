# VoIP Accuracy & WebRTC Diagnostics Report — SecureVoiceBank-AI (Feature 3)

**Architecture:** Peer-to-peer WebRTC (`VoIPDetector.jsx`), remote-only incoming `MediaStreamTrack` tapped directly from `RTCPeerConnection.ontrack` (verified against `getReceivers()`, never local mic, never mixed `<audio>`), matched `AudioContext`, 1.0 s binary Float32 PCM over dedicated `WS /ws/detect` (`source="voip"`), 1.0 s `RTCPeerConnection.getStats()` telemetry, and separate `WS /ws/callshield` for Deepgram STT + Groq scam risk.

---

## 1. Real Two-Browser-Context Chrome WebRTC End-to-End Test (Live Stack)

Executed via [run_two_browser_webrtc_e2e.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_two_browser_webrtc_e2e.py) against live Vite (`http://127.0.0.1:5186`) + FastAPI (`http://127.0.0.1:8006`) -> `demo_output/eval/phase5_two_browser_e2e.json`.

**Setup:** Two isolated Chrome browsers connected via real WebRTC signaling (`/ws/{room_id}`), SDP Opus negotiation (`mungeOpusSdp`, `maxaveragebitrate=128000`, `usedtx=0`, `useinbandfec=1`, `stereo=0`), ICE/DTLS/SRTP:
- **Peer A** spoke real human speech (`la_val_human_00`).
- **Peer B** spoke real AI spoof speech (`la_val_ai_00`).

| Peer | Local Mic Input | Remote Incoming Audio Analyzed | `iceState` | `detectWsState` | `AudioContext` SR | `getStats()` Codec & Bitrate | `packetsLost` | Valid Windows (`N_eff`) | Calibrated Smoothed AI % | Live UI State Displayed | Page Errors |
|---|---|---|---|---:|---:|---|---:|---|---:|---|---:|
| **Peer A** | Human (`la_val_human_00`) | **Peer B (AI)** | `connected` | `1` (OPEN) | `48000 Hz` | `audio/opus` @ **`87.4 kbps`** | `0` | `6` (`2.24`) | **`99.98%`** (win `99.99%`) | **`AI / SYNTHETIC VOICE DETECTED`** | `0` |
| **Peer B** | AI (`la_val_ai_00`) | **Peer A (Human)** | `connected` | `1` (OPEN) | `48000 Hz` | `audio/opus` @ **`122.7 kbps`** | `0` | `3` (`1.50`) | **`0.26%`** (win `0.11%`) | **`GENUINE VOICE`** | `0` |

**Proven:**
1. **Strict Remote-Only Isolation:** Peer A (speaking human) detected Peer B's incoming AI speech (`99.98%` AI), while Peer B (speaking AI) simultaneously detected Peer A's incoming human speech (`0.26%` AI = `99.74%` genuine confidence). Neither peer ever analyzed its own local microphone!
2. **Opus SDP Negotiation:** Real Chrome `getStats()` verified `audio/opus` running at `87.4–122.7 kbps` (vs ~31 kbps default WebRTC SDP) with `0` packets lost.
3. **CallShield Simultaneous Live Verification:** Confirmed via [run_fullstack_nonregression_e2e.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_fullstack_nonregression_e2e.py) -> `demo_output/eval/phase5_fullstack_nonreg.json` with privacy consent enabled on both peers: `WS /ws/detect` (`detect_ws_open=[True, True]`) and `WS /ws/callshield` (`callshield_ws_open=[True, True]`, `stt_engines=['deepgram', 'deepgram']`) ran concurrently with `0` page errors; Peer A displayed `AI / SYNTHETIC VOICE DETECTED` (final summary `FINAL VERDICT: AI / SYNTHETIC VOICE DETECTED`), Peer B displayed `GENUINE VOICE` (final summary `FINAL VERDICT: GENUINE VOICE`), and both saved call history cleanly on hangup.

---

## 2. Controlled Opus Bitrate & Packet-Loss Concealment (PLC) Study (20 Clips, Before vs. After)

Measured across real 2-context Chrome WebRTC (`D1`/`D2`) and controlled Opus 16–128 kbps + PLC simulations (`demo_output/eval/phase2_loopback_baseline.json` vs. `demo_output/eval/phase2_loopback_after_exact20.json`):

| VoIP Condition | BEFORE Gap (pp) | BEFORE Card `% UNC` | BEFORE Sess `% UNC` | AFTER H mean (p90) | AFTER A mean (p10) | AFTER Gap (pp) | AFTER AUC | AFTER ECE | AFTER Card `% UNC` | AFTER Sess `% UNC` | AFTER FPR / FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Chrome WebRTC Default (~31 kbps)** | 84.7 | **27.5%** | **15.0%** | **1.5 (1.9)** | **99.4 (97.4)** | **97.9** | **1.0000** | **0.0090** | **0.0%** | **0.0%** | 0.0% / 0.0% |
| **Real Chrome WebRTC 128k Opus (`D2`)** | 87.4 | **31.7%** | **10.0%** | **0.6 (1.4)** | **99.3 (98.7)** | **98.7** | **1.0000** | **0.0064** | **0.0%** | **0.0%** | 0.0% / 0.0% |
| Opus 128 kbps | 86.0 | 25.0% | 15.0% | 0.6 (1.8) | 98.2 (96.8) | **97.6** | **1.0000** | 0.0138 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| Opus 64 kbps | 84.9 | 25.0% | 15.0% | 0.8 (2.3) | 98.2 (97.0) | **97.4** | **1.0000** | 0.0146 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| Opus 48 kbps | 83.9 | 25.0% | 15.0% | 1.3 (4.8) | 98.4 (97.1) | **97.1** | **1.0000** | 0.0148 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| Opus 24 kbps | 77.7 | 25.0% | 15.0% | 2.7 (8.7) | 98.7 (98.5) | **95.9** | **1.0000** | 0.0182 | **0.0%** | **0.0%** | 0.0% / 0.0% |
| Opus 16 kbps | 66.7 | 33.3% | 20.0% | 11.4 (44.1) | 99.1 (98.7) | **87.6** | **0.9997** | 0.0434 | **1.6%** | **0.0%** | 0.0% / 0.0% |
| Opus 24k + 2% PLC (ungated) | 62.9 | 41.7% | 35.0% | 25.5 (92.1) | 99.0 (98.6) | 73.5 | 0.9902 | 0.0801 | 4.0% | 0.0% | 30.0% / 0.0% |
| Opus 24k + 5% PLC (ungated) | 42.2 | 52.1% | 45.0% | 47.6 (97.7) | 99.4 (99.3) | 51.8 | 0.9835 | 0.1587 | 4.1% | 5.0% | 40.0% / 0.0% |
| **Opus 24k + 5% PLC + `getStats()` Gate** | — | — | — | *(gated)* | *(gated)* | — | — | — | **0.0%** | **0.0%** | **0.0% / 0.0%** (`20/20 LOW AUDIO QUALITY`) |

**Key Engineering Finding:**
- Tuning Opus to `128 kbps`, `stereo=0`, `useinbandfec=1`, `usedtx=0` improved human score tightness (`p90: 8.7% @ 24k -> 1.8% @ 128k`; real Chrome `D2 p90 = 1.4%`, `ECE = 0.0064`).
- Packet-loss concealment (`2%–5%` PLC) injects synthetic-like frame repetition artifacts that shift human speech strongly toward spoof (`30%–40%` ungated FPR). Wiring real `RTCPeerConnection.getStats()` (`concealedSamples / totalSamplesReceived` and `packetsLost` delta) directly into `audio.core.quality_gate()` eliminates false AI alerts (`40.0% -> 0.0% FPR`), cleanly signaling **`LOW AUDIO QUALITY`** until network loss subsides.

---

## 3. Final Held-Out VoIP Test Set Performance (`N = 96`: `la_test` 60 + `df21_test` 36)

| VoIP Held-Out Split | Decided Bal Acc (Coverage) | Strict Bal Acc | FPR (95% CI) | FNR (95% CI) | Sess `% UNC` | Card `% UNC` | Window AUC | Window ECE | Mean Gap | Mean Latency |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| **F3 VoIP 128k Opus (Combined `N=96`)** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** | **0.59%** | **0.9992** | **0.0088** | **95.43 pp** | **79.28 ms** |
| **F3 VoIP 24k Opus (Combined `N=96`)** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** | **2.49%** | **0.9993** | **0.0155** | **93.22 pp** | **79.53 ms** |
| F3 VoIP 128k (`la_test`, `N=60`) | **100.0%** (`60/60`, 100%) | **100.0%** | **0.0%** `[0.0, 11.4]` | **0.0%** `[0.0, 11.4]` | **0.0%** | **0.70%** | **0.9998** | **0.0122** | **97.37 pp** | **79.95 ms** |
| F3 VoIP 128k (`df21_test`, `N=36`) | **100.0%** (`34/34`, 94.4%*) | 93.75%* | **0.0%** `[0.0, 19.4]` | **0.0%** `[0.0, 16.1]` | **0.0%** | **0.40%** | **0.9985** | **0.0202** | **90.81 pp** | **77.98 ms** |

*\*`df21_test_human_06` and `df21_test_human_08` contained `< 4.04 s` of contiguous VAD speech and properly remained `NO_SPEECH` (never padded/looped).*

---

## 4. VoIP Lifecycle Edge-Case Protections Verified

- **Track Replacement:** `ontrack` detects `activeTrack.id !== remoteTrackIdRef.current`, tears down old `AudioWorklet`/source/`AudioContext`, sends `{"type":"reset","reason":"track_replaced"}` over `/ws/detect`, and rebinds cleanly to the new remote track.
- **Mute / Unmute / Track Ended:** Remote `track.onmute`, `onunmute`, and `onended` trigger `{"type":"reset"}` on `/ws/detect` so pre-mute and post-unmute speech are never spliced into a single 4.04 s window.
- **Dropped Chunks / Reorder / Reconnect:** Monotonic `seq` headers detect gaps loudly (`gap_count`, `dropped_chunks`, `gap_detected=true`) and reset the backend ring buffer; WS close cleans up `(session_id, "voip")` immediately so reconnects start with zero stale audio.
- **Echo & Double-Talk:** `audio.core.detect_echo_or_double_talk()` detects delayed envelope autocorrelation (40–220 ms) and dense low-crest overlap, flagging `echo_detected` / `double_talk_suspected` and reducing window smoothing weight instead of misclassifying as AI.
- **Model Failure Safety:** Any `/ws/detect` error, disconnect, or backend `ModelUnavailableError` switches UI explicitly to **`MODEL UNAVAILABLE`** (never `GENUINE VOICE`).
