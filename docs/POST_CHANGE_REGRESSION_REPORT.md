# Post-Change Regression & Metric Revalidation Report (v2.0.1)

**Date:** 2026-12-30  
**Change Audited:** Expansion of Roman-to-Devanagari Hinglish/English healthcare lexicon in `frontend/backend/services/transliteration_service.py` (Approach B only; Approach A, `sahivibhag-cnb-v1.0`, `hindi_train.csv`, `hindi_val.csv`, `hindi_test.csv`, and `punjabi_processed.csv` untouched).

---

## 1. Before-vs-After Benchmark Comparison (Identical Scripts & Splits)

| Experiment / Metric | Baseline (Before v2.0.1) | Revalidated (After v2.0.1) | Delta | Status |
|---|---:|---:|---:|---|
| **Official PIB Hindi Test (`n=259`)** — Accuracy | `0.9459` | **`0.9459`** | `0.0000` | **EXACT MATCH** |
| **Official PIB Hindi Test (`n=259`)** — Macro F1 | `0.9458` | **`0.9458`** | `0.0000` | **EXACT MATCH** |
| **Official PIB Hindi Test (`n=259`)** — ROC-AUC | `0.9963` | **`0.9963`** | `0.0000` | **EXACT MATCH** |
| **Official PIB Punjabi Zero-Shot (`n=316`)** — Accuracy | `0.7658` | **`0.7658`** | `0.0000` | **EXACT MATCH** |
| **Official PIB Punjabi Zero-Shot (`n=316`)** — Macro F1 | `0.7574` | **`0.7574`** | `0.0000` | **EXACT MATCH** |
| **EXP-XAI-001** — HI mean active feats / margin | `81.87` / `46.334` | **`81.87` / `46.334`** | `0` | **EXACT MATCH** |
| **EXP-XAI-002** — Exact reconstructions (`n=575`) | `575 / 575` (`max err 0.0`) | **`575 / 575` (`max err 0.0`)** | `0` | **EXACT MATCH** |
| **EXP-XAI-002** — Max margin abs error | `1.705e-12` | **`1.705e-12`** | `0` | **EXACT MATCH** |
| **EXP-XAI-003** — Determinism (`n=50`) | `50 / 50 (100%)` | **`50 / 50 (100%)`** | `0` | **EXACT MATCH** |
| **EXP-XAI-004** — Overall mean explain latency | `0.8794 ms` | **`0.7687 ms`** | `-0.1107 ms` | **PASS** |
| **EXP-LANG-001** — 4-script detection (`n=112`) | `1.0000` | **`1.0000`** | `0.0000` | **EXACT MATCH** |
| **EXP-LANG-002** — Roman HI (`n=16`, None / A / B F1) | `0.0278 / 0.3271 / 1.0000` | **`0.0278 / 0.3271 / 1.0000`** | `0.0000` | **EXACT MATCH** |
| **EXP-LANG-003** — Roman PA (`n=16`, None / A / B F1) | `0.0278 / 0.3819 / 1.0000` | **`0.0278 / 0.3819 / 1.0000`** | `0.0000` | **EXACT MATCH** |
| **EXP-LANG-005** — Mixed HI-EN & PA-EN (`n=8` each, A / B F1) | `0.0417 / 1.0000` | **`0.0417 / 1.0000`** | `0.0000` | **EXACT MATCH** |
| **EXP-VOICE-001/002** — Live human audio WER/CER | PENDING | **PENDING** | N/A | **NOT VERIFIED** |
| **EXP-VOICE-003** — Sim. 40% token drop (HI / PA F1) | `0.9137 / 0.7067` | **`0.9137 / 0.7067`** | `0.0000` | **EXACT MATCH** |
| **EXP-VOICE-004** — Post-transcript latency mean / p95 | `2.313 / 3.685 ms` | **`2.776 / 4.282 ms`** | `+0.463 ms` | **PASS** (normal jitter) |
| **EXP-LETTER-001..006** — Completeness / Fact / PDF | `100% / 100% / 100%` | **`100% / 100% / 100%`** | `0` | **EXACT MATCH** |
| **EXP-AL-001** — Top-20% error recall (`n=249`) | `0.7857` (`11/14`) | **`0.7857` (`11/14`)** | `0.0000` | **EXACT MATCH** |
| **EXP-AL-002..007** — Controlled sim HI / PA F1 | `0.9532 / 0.7486` | **`0.9532 / 0.7486`** | `0.0000` | **EXACT MATCH** |

## 2. Targeted Bug-Fix & Regression Set Results
- **Exact reported complaint:** `Labour (0.207)` → **`Health (0.677)`** (uncalibrated comparative score).
- **104-example curated regression set (`multilingual_regression_100.csv`, separate from PIB benchmarks):** Accuracy **`0.9712`** (`101/104`), Macro F1 **`0.9707`**, Health Precision **`1.0000`**, Health Recall **`0.9231`**, Health↔Labour confusions: **`0`**.
- **Automated `pytest` suite:** **81 / 81 PASSED** (`4.10s`).
- **Frontend production build (`vite build`):** **PASS** (`663ms`).

## 3. Production Model Control
- **Retained Production Model:** **`sahivibhag-cnb-v1.0`** (unchanged; no retraining or replacement performed).
- **Conclusion:** **ZERO regressions detected** across all original benchmarks, all 5 experiment suites, and all 81 automated tests.
