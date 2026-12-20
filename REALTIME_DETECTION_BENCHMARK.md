# Real-Time Detection Benchmark Report — SecureVoiceBank-AI (F2 Live Mic & Streaming Engine)

**Model:** `Speech-Arena-2025/DF_Arena_1B_V_1` (`cuda:0`, `float16`, `eval()` mode)  
**GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU  
**Streaming Protocol:** `WS /ws/detect` (12-byte `<III` header + Float32 mono PCM, 1.0 s chunks, 4.04 s native window, 1.0 s hop)  
**Shared Core:** `audio.core.preprocess()` (`soxr` VHQ) + `audio.core.quality_gate()` + singleton off-event-loop `InferenceService`

---

## 1. Feature 2 (Live Microphone) Held-Out Test Performance (`N = 96`: `la_test` 60 + `df21_test` 36)

Evaluated once on untouched held-out speakers and unseen attacks (A07–A19 + speaker-disjoint DF21) via [run_final_heldout_test.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_final_heldout_test.py) -> `demo_output/eval/final_heldout_test_results.json`.

| Live Mic Condition | Decided Bal Acc (Coverage) | Strict Bal Acc (`N=96`) | FPR (95% Wilson CI) | FNR (95% Wilson CI) | Sess `% UNC` | Card `% UNC` | Window AUC | Window ECE | Mean Gap |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **F2 Live 48 kHz WS (Combined `N=96`)** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** | **0.88%** | **0.9993** | **0.0096** | **95.38 pp** |
| **F2 Live 44.1 kHz WS (Combined `N=96`)** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** | **0.88%** | **0.9993** | **0.0097** | **95.39 pp** |
| F2 Live 48 kHz (`la_test`, `N=60`) | **100.0%** (`60/60`, 100%) | **100.0%** | **0.0%** `[0.0, 11.4]` | **0.0%** `[0.0, 11.4]` | **0.0%** | **0.90%** | **0.9999** | **0.0118** | **97.59 pp** |
| F2 Live 48 kHz (`df21_test`, `N=36`) | **100.0%** (`34/34`, 94.4%*) | 93.75%* | **0.0%** `[0.0, 19.4]` | **0.0%** `[0.0, 16.1]` | **0.0%** | **0.90%** | **0.9987** | **0.0200** | **90.13 pp** |

*\*Two `df21_test` clips (`df21_test_human_06`, `df21_test_human_08`) contained `< 4.04 s` of contiguous VAD speech and remained `NO_SPEECH` per the strict no-padding / no-looping rule. All 94 streams with `≥ 4.04 s` of speech scored **100.0%** (`44/44` GENUINE, `50/50` AI).*

### Before vs. After Live Mic Validation Comparison (`la_val + df21_val`, `N = 77`)
- **Mean Human–AI Gap:** `84.8 pp -> 95.6 pp` (`+10.8 pp`)
- **Live-Card `% UNCERTAIN`:** **`8.74% -> 0.50%`** (`-94.3%` reduction)
- **FPR (`human -> AI`):** **`2.70% -> 0.00%`**
- **FNR (`AI -> human`):** **`0.00% -> 0.00%`**
- **Numerical Parity (`test_f2_f3_target_architecture.py`):** `F2 WS vs F3 WS max_abs_diff = 0.00e+00`; `Upload 48 kHz vs F2 WS cosine = 1.000000` (`interior max_abs_diff = 1.61e-03`).

---

## 2. Real-Time Latency, Time-to-First-Verdict & Transition Detection Delays

### Per-Window GPU Inference Latency (RTX 3050 6 GB, FP16)
| Path | Mean | p50 (Median) | p95 | p99 | Max | Target (`< 200 ms`) |
|---|---:|---:|---:|---:|---:|---|
| **F1 Upload (`POST /api/detect`)** | 84.44 ms | 78.84 ms | 116.72 ms | 130.86 ms | 136.27 ms | PASS |
| **F2 Live 48 kHz (`WS /ws/detect`)** | **78.97 ms** | **78.49 ms** | **84.06 ms** | **99.47 ms** | 124.15 ms | PASS |
| **F2 Live 44.1 kHz (`WS /ws/detect`)** | **79.81 ms** | **78.82 ms** | **87.92 ms** | **102.53 ms** | 127.30 ms | PASS |
| **F3 VoIP 128k (`WS /ws/detect`)** | **79.28 ms** | **78.77 ms** | **86.98 ms** | **98.99 ms** | 110.05 ms | PASS |
| **F3 VoIP 24k (`WS /ws/detect`)** | **79.53 ms** | **78.93 ms** | **87.15 ms** | **95.21 ms** | 121.40 ms | PASS |

### Time-to-First-Decided-Verdict (Including Leading Silences in Raw Streams)
- **F2 Live 48 kHz WS:** Median **`6.0 s`**, Mean **`6.74 s`**, p90 **`9.7 s`** (updates every **1.0 s** thereafter once 4.04 s of VAD-confirmed speech is gathered).
- **F3 VoIP 128k WS:** Median **`6.0 s`**, Mean **`6.73 s`**, p90 **`9.7 s`**.

### Human <-> AI Mid-Stream Transition Detection Delay (Held-Out `la_test`, 5 Pairs Each)
| Direction & Mode | Flipped | Individual Delays After Splice | Mean Delay | Max Delay |
|---|---:|---|---:|---:|
| **Live Mic (`mic`) Human -> AI** | **5 / 5** | `[3.0, 5.0, 4.0, 4.0, 4.0]` s | **4.00 s** | 5.0 s |
| **VoIP 128k (`voip`) Human -> AI** | **5 / 5** | `[3.0, 5.0, 4.0, 4.0, 4.0]` s | **4.00 s** | 5.0 s |
| **Live Mic (`mic`) AI -> Human** | 4 / 5 (within 10 s) | `[10.0, 7.0, 8.0, 10.0]` s | 8.75 s | 10.0 s |
| **VoIP 128k (`voip`) AI -> Human** | 4 / 5 (within 10 s) | `[10.0, 7.0, 8.0, 10.0]` s | 8.75 s | 10.0 s |

*Note: Fast human -> AI alerts trigger in ~4 s via 2 consecutive clean high-confidence AI windows (`≥ 80–82%`), whereas AI -> human recovery intentionally requires flushing the 5-window quality-weighted rolling median (~8–10 s of genuine speech) so a brief human interjection cannot mask an active synthetic voice attack.*

---

## 3. Live Chrome Browser Live Mic (F2) End-to-End Verification

Measured against live FastAPI (`127.0.0.1:8006`) + Vite (`127.0.0.1:5186`) via [run_two_browser_webrtc_e2e.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_two_browser_webrtc_e2e.py) -> `demo_output/eval/phase5_two_browser_e2e.json`:

| Clip | Applied Track SR | Matched `AudioContext` SR | AEC/NS/AGC | WS `/ws/detect` | Gaps / Drops | UI State | Page Errors |
|---|---:|---:|---|---|---|---:|---:|
| `la_val_human_00` | `44100 Hz` | **`44100 Hz`** (exact match!) | `false/false/false` | `open` | `0 / 0` | **`GENUINE VOICE`** | `0` |
| `la_val_ai_00` | `44100 Hz` | **`44100 Hz`** (exact match!) | `false/false/false` | `open` | `0 / 0` | **`AI / SYNTHETIC VOICE DETECTED`** | `0` |
| `silence_10s.wav` | `44100 Hz` | **`44100 Hz`** (exact match!) | `false/false/false` | `open` | `0 / 0` | **`NO SPEECH DETECTED`** (`0` history saved) | `0` |

### Real-Chrome Browser DSP Controlled Comparison (Exact 20 Phase-2 Clips, Sync-Locked Zero-Drop)
Measured via [run_phase3_c1_c2_chrome.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_phase3_c1_c2_chrome.py) -> `demo_output/eval/phase3_c1_c2_chrome_after.json` (5 × 32.6 s batches with 1 kHz sync markers verifying `max_drift = 0.000 s` on C1 and `0.006 s` on C2):

| Chrome Capture Condition | Track SR / `AudioContext` SR | Human mean (p90) | AI mean (p10) | Gap | AUC | ECE | Card `% UNC` | Sess `% UNC` | Decided Acc (`≥4.04s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1: AEC/NS/AGC OFF + Matched SR** | `44100 Hz` / `44100 Hz` | **0.45% (0.74%)** | **98.05% (93.33%)** | **97.60 pp** | **1.0000** | **0.0137** | **0.0%** | **0.0%** | **100.0%** (`8/8` H, `10/10` A) |
| **C2: AEC/NS/AGC ON** | `48000 Hz` / `48000 Hz` | 2.46% (9.33%) | 91.22% (60.74%) | 88.76 pp | 1.0000 | 0.0632 | 38.89% | 30.0% | 100.0% (`8/8` H, `4/4` A, `6` A held `UNC`) |

---

## 4. 15-Minute (900-Second) Continuous Stability Soak Benchmark

Executed via [run_15min_stability_soak.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_15min_stability_soak.py) -> `demo_output/eval/phase5_soak_15min.json`: two concurrent real-time `WS /ws/detect` streams (`source="mic"` human + `source="voip"` AI 128k Opus) at 1.0 s cadence with full disconnect/reconnect rotations every 180 s.

| Metric | Measured 15-Minute Result |
|---|---|
| Total Duration | **`901.04 s`** (`15.02 min`) |
| Session Rotations / Reconnects | `5` full cycles (`10` WS sessions) |
| Total PCM Chunks Streamed | `1,800` |
| Total Windows Scored | **`1,221`** (`463` Live Mic human + `758` VoIP AI) |
| Errors / Unexplained Skips / Leaked Sessions | **`0` errors · `0` leaked sessions after cleanup** |
| Process RSS Memory | Start `1463.47 MB` -> End `1402.62 MB` (**`-60.85 MB` drift, zero leak**) |
| GPU VRAM Allocated | Start `2228.51 MB` -> Minute 1 `2236.64 MB` -> Minute 15 **`2236.64 MB` (`0.00 MB` drift after warm state!)** |
| Window Inference Latency | Mean **`100.01 ms`** · p50 **`86.77 ms`** · p95 **`154.68 ms`** · p99 `274.99 ms` |
| Human Live Mic Verdict Stability (`463` scored) | **`100.0% GENUINE VOICE`** · **`0.0% False AI`** · **`0.0% UNCERTAIN`** |
| AI VoIP 128k Verdict Stability (`758` scored) | **`100.0% AI / SYNTHETIC VOICE DETECTED`** · **`0.0% False GENUINE`** · **`0.0% UNCERTAIN`** |

### Minute-by-Minute Stability Telemetry
| Elapsed | Scored Wins | RSS (MB) | VRAM (MB) | Recent Mean Lat | Recent p95 Lat | Active Sessions | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 60.5 s | 76 | 1480.0 | 2236.6 | 100.7 ms | 145.9 ms | 2 | 0 |
| 181.3 s | 245 | 1471.0 | 2236.6 | 96.6 ms | 157.2 ms | 2 | 0 |
| 362.6 s | 486 | 1471.1 | 2236.6 | 94.9 ms | 122.6 ms | 2 | 0 |
| 543.7 s | 729 | 1471.1 | 2236.6 | 94.7 ms | 129.1 ms | 2 | 0 |
| 725.2 s | 977 | 1323.4 | 2236.6 | 105.3 ms | 161.1 ms | 2 | 0 |
| 846.3 s | 1145 | 1402.6 | 2236.6 | 102.0 ms | 154.8 ms | 2 | 0 |
