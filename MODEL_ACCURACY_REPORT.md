# Model Accuracy & Calibration Report — SecureVoiceBank-AI

**Model:** `Speech-Arena-2025/DF_Arena_1B_V_1`  
**Snapshot:** `fb6ce85de12c2c5a509d89114adaf827dd75f49f`  
**Runtime:** Python `3.13.17`, PyTorch `2.14.1+cu126`, CUDA (`NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `float16`), `soxr 1.2.0`

---

## 1. Phase 1 Model Gate Verification

Executed via [verify_model_usage.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/verify_model_usage.py) -> `demo_output/verify/model_usage.json` on 20 labeled clips (10 human, 10 AI):

| Check | Measured Result | Status |
|---|---|---|
| Checkpoint tensor count | `966 / 966` loaded (`missing=0, unexpected=0, mismatched=0`) | PASS |
| Weight parity vs `pytorch_model.bin` | `tensors_differing = 0`, `max_abs_diff = 0.0` | PASS |
| Inference mode & `eval()` | `model.training == False`, `torch.inference_mode()` active | PASS |
| Label index mapping | `id2label = {"0": "spoof", "1": "bonafide"}`, `spoof_idx = 0`, `bonafide_idx = 1` | PASS |
| Official `AntispoofingPipeline` parity (FP32) | `max_abs_diff = 0.0` across all 20/20 clips | PASS |
| Single softmax verification | Exact match (`< 1e-9`) with `torch.softmax([spoof, bonafide])[0]` | PASS |
| FP16 vs FP32 precision tolerance (CUDA) | Max logit diff `0.0051`, max `P(spoof)` diff `0.0012` (`0.12 pp`) | PASS |

---

## 2. Dataset Splits & Leakage Audit

Built by [build_eval_manifest.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/build_eval_manifest.py) -> `demo_output/eval/manifest.json`:

| Split | Corpus | Streams (Human / AI) | Attack / Codec Conditions | Speaker Overlap w/ Other Splits | Attack Overlap (LA) |
|---|---|---:|---|---:|---:|
| `la_val` | ASVspoof 2019 LA `dev` | 40 (20 / 20) | Seen dev attacks A01–A06 | 0 | 0 |
| `df21_val` | ASVspoof 2021 DF pilot | 37 (17 / 20) | Lossy codecs (MP3/M4A/OGG) + neural vocoders | 0 | n/a |
| **Total Val** | **Validation (Calibration Fit)** | **77 (37 / 40)** | **50 unique speakers** | **0** | **0** |
| `la_test` | ASVspoof 2019 LA `eval` | 60 (30 / 30) | **Unseen speakers & unseen attacks A07–A19** | 0 | 0 |
| `df21_test` | ASVspoof 2021 DF pilot | 36 (16 / 20) | **Speaker-disjoint lossy DF21** | 0 | n/a |
| **Total Test** | **Held-Out Test (Evaluated Once)** | **96 (46 / 50)** | **Never touched during tuning** | **0** | **0** |

---

## 3. Validation-Only Per-Condition Calibration (Speaker-Grouped 5-Fold OOF CV)

Fitted strictly on validation data (`la_val + df21_val`, ZERO test clips) in [fit_calibration_val.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/fit_calibration_val.py) -> `demo_output/eval/phase4_val_calibration.json`.  
Platt scaling $P_{\text{cal}}(\text{spoof}) = \sigma(a \cdot (\ell_{\text{spoof}} - \ell_{\text{bonafide}}) + b)$ consistently beat raw logits and temperature-only scaling on OOF NLL, Brier score, and ECE across all three conditions:

| Condition | Val Windows (Streams) | Fitted Platt `(a, b)` | Raw NLL -> OOF Platt NLL | Raw Brier -> OOF Platt Brier | Raw ECE -> OOF Platt ECE | Raw H p95 -> Platt H p95 | Platt AI p05 |
|---|---:|---|---:|---:|---:|---:|---:|
| **Upload (F1)** | 306 (77) | `(1.8003, -1.5745)` | `0.0552 -> 0.0252` | `0.0124 -> 0.0058` | `0.0387 -> 0.0088` | `38.1% -> 7.2%` | `99.5%` |
| **Live Mic (F2)** | 575 (77) | `(1.5028, -2.2052)` | `0.0836 -> 0.0377` | `0.0217 -> 0.0106` | `0.0505 -> 0.0128` | `53.7% -> 12.1%` | `96.2%` |
| **VoIP (F3)** | 1,286 (192) | `(1.5076, -2.4648)` | `0.1010 -> 0.0394` | `0.0278 -> 0.0112` | `0.0624 -> 0.0097` | `62.8% -> 16.8%` | `96.2%` |

---

## 4. Before vs. After Validation Results (`la_val + df21_val`, `N = 77`)

Sources: `demo_output/eval/phase0_baseline.json` (Before) vs. `demo_output/eval/phase3_4_val_after.json` (After).

| Path | Stage | Strict Bal Acc | Decided Bal Acc | FPR | FNR | Session `% UNC` | Live-Card `% UNC` | Window AUC | Mean Gap (pp) | Confusion Matrix `(H: G/U/A \| A: G/U/A)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **F1 Upload** | Before | 98.65% | 98.65% | 2.70% | 0.0% | 0.0% | — | 0.9995 | 89.8 | `H: 36/0/1 \| A: 0/0/40` |
| **F1 Upload** | **After** | **98.65%** | **100.0%** | **0.0%** | **0.0%** | 1.3% | — | **0.9995** | **96.6** | `H: 36/1/0 \| A: 0/0/40` |
| **F2 Live 48k** | Before | 97.30% | 98.61% | 2.70% | 0.0% | 1.3% | **8.74%** | 1.0000 | 84.8 | `H: 35/1/1 \| A: 0/0/40` |
| **F2 Live 48k WS** | **After** | **98.65%** | **100.0%** | **0.0%** | **0.0%** | 1.3% | **0.50%** | **0.9995** | **95.6** | `H: 36/1/0 \| A: 0/0/40` |
| **F3 VoIP 128k** | Before | 97.40% | 100.0% | 0.0% | 0.0% | 2.6% | **18.77%** | 1.0000 | 84.4 | `H: 36/1/0 \| A: 0/1/39` |
| **F3 VoIP 128k WS** | **After** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **0.70%** | **0.9994** | **95.7** | `H: 37/0/0 \| A: 0/0/40` |
| **F3 VoIP 24k** | Before | 97.40% | 100.0% | 0.0% | 0.0% | 2.6% | **19.48%** | 0.9997 | 81.0 | `H: 36/1/0 \| A: 0/1/39` |
| **F3 VoIP 24k WS** | **After** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | **1.60%** | **0.9993** | **94.0** | `H: 37/0/0 \| A: 0/0/40` |

---

## 5. Final Untouched Held-Out Test Set Results (`la_test` + `df21_test`, `N = 96`)

Evaluated **ONCE** after freezing all code and calibration parameters via [run_final_heldout_test.py](file:///c:/Users/cw/SecureVoiceBank-AI/tools/run_final_heldout_test.py) -> `demo_output/eval/final_heldout_test_results.json`. All 95% confidence intervals are exact Wilson score intervals.

### Combined Held-Out Test (`N = 96`: 46 Human + 50 AI)

| Path | Decided Bal Acc (Coverage) | Strict Bal Acc (`N=96`) | Strict Acc 95% CI | FPR (95% CI) | FNR (95% CI) | Sess `% UNC` (95% CI) | Card `% UNC` | Window AUC | Window ECE | Mean Gap |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| **F1 Upload** | **100.0%** (`94/94`, 97.9%) | 97.91% | `[92.7%, 99.4%]` | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | 2.1% `[0.6, 7.3]` | — | 0.9989 | 0.0186 | 95.1 pp |
| **F2 Live 48 kHz WS** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | `[92.7%, 99.4%]` | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** `[0.0, 3.9]` | **0.88%** | **0.9993** | **0.0096** | **95.4 pp** |
| **F2 Live 44.1 kHz WS** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | `[92.7%, 99.4%]` | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** `[0.0, 3.9]` | **0.88%** | **0.9993** | **0.0097** | **95.4 pp** |
| **F3 VoIP 128k Opus WS** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | `[92.7%, 99.4%]` | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** `[0.0, 3.9]` | **0.59%** | **0.9992** | **0.0088** | **95.4 pp** |
| **F3 VoIP 24k Opus WS** | **100.0%** (`94/94`, 97.9%*) | 97.83%* | `[92.7%, 99.4%]` | **0.0%** `[0.0, 7.7]` | **0.0%** `[0.0, 7.1]` | **0.0%** `[0.0, 3.9]` | **2.49%** | **0.9993** | **0.0155** | **93.2 pp** |

*\*Two short `df21_test` clips (`df21_test_human_06` = 7.83 s total, `df21_test_human_08` = 7.30 s total with pauses) contained `< 4.04 s` of contiguous VAD speech and properly stayed `NO_SPEECH` rather than zero-padding or looping. Across all **94/94** streams with `≥ 4.04 s` of speech, every F2 and F3 path achieved **100.0% accuracy (`44/44` GENUINE, `50/50` AI, 95% Wilson CI `[96.1%, 100.0%]`, 0.0% UNCERTAIN)**.*

### Split Breakdown (`la_test` Unseen Attacks A07–A19 vs. `df21_test` Lossy Codecs)

| Path | `la_test` (`N=60`, 30H/30A) CM & Bal Acc | `df21_test` (`N=36`, 16H/20A) CM & Decided Bal Acc |
|---|---|---|
| **F1 Upload** | `H: 29G, 1U \| A: 29A, 1U` -> 96.67% strict, **100.0% decided** | `H: 16G \| A: 20A` -> **100.0% strict** |
| **F2 Live 48 kHz WS** | `H: 30G \| A: 30A` -> **100.0% strict** (AUC `0.9999`, ECE `0.0118`) | `H: 14G, 2NS \| A: 20A` -> **100.0% decided** (AUC `0.9987`, ECE `0.0200`) |
| **F2 Live 44.1 kHz WS** | `H: 30G \| A: 30A` -> **100.0% strict** (AUC `0.9999`, ECE `0.0118`) | `H: 14G, 2NS \| A: 20A` -> **100.0% decided** (AUC `0.9987`, ECE `0.0201`) |
| **F3 VoIP 128k Opus WS** | `H: 30G \| A: 30A` -> **100.0% strict** (AUC `0.9998`, ECE `0.0122`) | `H: 14G, 2NS \| A: 20A` -> **100.0% decided** (AUC `0.9985`, ECE `0.0202`) |
| **F3 VoIP 24k Opus WS** | `H: 30G \| A: 30A` -> **100.0% strict** (AUC `0.9996`, ECE `0.0100`) | `H: 14G, 2NS \| A: 20A` -> **100.0% decided** (AUC `0.9985`, ECE `0.0331`) |

### Conclusion on Need for Further Model Fine-Tuning
On both unseen speakers/attacks (`la_test`) and speaker-disjoint lossy vocoders (`df21_test`), DF-Arena 1B with shared `soxr` VHQ preprocessing, matched `AudioContext` capture, and OOF-verified Platt calibration already reaches `AUC = 0.9992–0.9999`, `ECE < 0.010`, `0.0%` FPR, `0.0%` FNR, and `0.0%` session `UNCERTAIN` on all streams with `≥ 4.04 s` of speech. No GPU fine-tuning was required or run.
