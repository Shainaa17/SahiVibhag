# SahiVibhag

**Hindi & Punjabi Government of India Ministry Classification** (UCS551: Conversational AI — Accelerated Data Science Mini-Project).

Classifies short Hindi and Punjabi Press Information Bureau (PIB) press releases (`2023–2026`) into eight ministries: **Agriculture**, **Health**, **Railways**, **Education**, **Finance**, **Road Transport**, **Rural Development**, and **Labour**.

## Technologies
- Python 3.13, NumPy, Pandas, SciPy, scikit-learn
- Requests & BeautifulSoup4 (polite ASP.NET ViewState scraping with `1.5 s` delay, caching, and resume)
- Matplotlib (300 dpi figures), Jupyter (`nbformat` / `nbconvert`)

## Dataset & Methodology
- **Source:** Official PIB press releases (`https://www.pib.gov.in/`), reproduced with attribution per PIB's Copyright Policy. Labels come from the `#MinistryName` heading.
- **Collection:** 1,422 Hindi releases (from 5,778 links) and 318 Punjabi releases (from 877 links), `0` fetch errors.
- **Preprocessing:** Unicode NFC normalization, HTML/dateline/signature/ministry-name masking, custom Indic-safe regex tokenizer, exact/near-duplicate filtering (3-gram Jaccard ≥ 0.85), cross-split linked-translation filtering.
- **Temporal Split:** Hindi — **1,405** clean releases (`897` train: 2023–2025, `249` val: Jan–Jun 2026, `259` test: Jul–Dec 2026). Punjabi — **316** clean releases for zero-shot cross-lingual evaluation.
- **Features & Selection (fit on train only):** Compared BoW, Word TF-IDF, Char TF-IDF, and Word+Char TF-IDF (`BoW` led val Macro F1: `0.9391`), plus Chi-square, Mutual Information, and Truncated SVD.

## Models & Key Results (Independent Test Set)
- **Best ML Model:** `Naive Bayes (ComplementNB)` — Accuracy **`0.9459`**, Macro F1 **`0.9458`**, ROC-AUC **`0.9963`** (`0.328 s`).
- **Other Tuned ML Models (Macro F1):** Logistic Regression `0.9304`, LinearSVC `0.9301`, Random Forest `0.9023`, Decision Tree `0.7982`, KNN `0.6985`.
- **Scratch NumPy DNN (`06_dnn_notebook/`):** Pure NumPy, configurable layers, Random/Xavier/He init, Sigmoid/Tanh/ReLU/Leaky ReLU, Softmax + Categorical Cross-Entropy, manual backprop, L1/L2, inverted dropout, early stopping. Gradient check passed (`max_rel_error = 1.611e-08 < 1e-6`).
- **Controlled 6-Optimizer Comparison (`07_optimization_module/`, Macro F1):** `RMSProp` **`0.8983`**, `Adam` `0.8707`, `Momentum` `0.8439`, `SGD` `0.8283`, `Mini-Batch GD` `0.7922`, `Batch GD` `0.6002`.
- **Regularization:** `Inverted Dropout (0.4)` improved test Macro F1 from `0.8720` → **`0.9142`**; `L2 + Dropout + Early Stopping` cut the train–val gap from `0.1004` → `0.0643`.
- **Extra Experiments:**
  - Masking minister names slightly improved `LinearSVC` (`0.9301` → `0.9338` Macro F1).
  - Zero-shot Hindi→Punjabi jumped from `0.0367` (raw Gurmukhi) → **`0.5862`** Macro F1 (`0.5918` accuracy) with deterministic Gurmukhi→Devanagari transliteration.

## Structure
```
UCS551_SahiVibhag/
  01_raw_dataset/            Raw JSONL releases and link indexes
  02_processed_dataset/      Cleaned Hindi splits and Punjabi zero-shot CSVs
  03_data_collection_code/   PIB ASP.NET scraper and runner
  04_preprocessing_notebook/ Indic tokenizer, cleaning script, EDA notebook
  05_ml_notebook/            ML pipeline, extra experiments, ML notebook
  06_dnn_notebook/           Pure-NumPy DNN, experiments, executed notebook
  07_optimization_module/    Scratch Batch GD, SGD, Mini-Batch, Momentum, RMSProp, Adam
  08_experimental_results/   CSV tables, JSON histories, 13 figures (300 dpi)
  09_project_report/         Final project report
  requirements.txt
```

## Execution
```bash
pip install -r UCS551_SahiVibhag/requirements.txt
python UCS551_SahiVibhag/03_data_collection_code/run_collection.py
python UCS551_SahiVibhag/04_preprocessing_notebook/run_preprocessing.py
python UCS551_SahiVibhag/05_ml_notebook/run_ml_experiments.py
python UCS551_SahiVibhag/06_dnn_notebook/run_dnn_experiments.py
python UCS551_SahiVibhag/08_experimental_results/make_figures.py
python UCS551_SahiVibhag/build_notebooks.py
python UCS551_SahiVibhag/09_project_report/build_report.py
```

## Attribution
Data sourced from the **Press Information Bureau (PIB), Government of India** (`https://www.pib.gov.in/`).

---

## SahiVibhag 2.0 Extensions

### Phase 1 — Explainable AI (XAI)
- **Backend:** Exact additive `ComplementNB` feature-contribution decomposition (`POST /api/explain`) sharing the single `ModelBundle` (`sahivibhag-cnb-v1.0`) with `POST /api/predict`.
- **Frontend:** Interactive `ExplainabilityPanel` integrated into `LiveClassifier` showing supporting/opposing words & bigrams, raw decision score vs uncalibrated comparative score, 8-class breakdown, and expandable technical verification.
- **Experiments:** `experiments/EXP-XAI-001/` through `EXP-XAI-004/` (`575/575` exact reconstructions with max score error `0.0`, `50/50` deterministic checks, `0.7687 ms` overall mean explain latency as of v2.0.1).
- **Docs:** [Baseline Audit](docs/SAHIVIBHAG_BASELINE_AUDIT.md) · [Roadmap](docs/DEVELOPMENT_ROADMAP.md) · [API Docs](docs/API_DOCUMENTATION.md) · [Status](docs/IMPLEMENTATION_STATUS.md) · [Changelog](docs/CHANGELOG.md)

### Run Tests & API (SahiVibhag 2.0)
```bash
.venv\Scripts\python.exe -m pytest frontend\backend\tests -v
.venv\Scripts\python.exe frontend\backend\app.py
npm --prefix frontend run dev
```

### Phase 2 — Hinglish & Roman Punjabi Support
- **4-script detection (`POST /api/detect-language`):** Distinguishes Devanagari (`hi`), Gurmukhi (`pa`), Hinglish (`hi-Latn`), Roman Punjabi (`pa-Latn`), `mixed`, `en`, and `unknown` with uncalibrated heuristic scores and uncertainty labels.
- **Dual normalization (`POST /api/normalize`):** Compares Approach A (phonetic Roman→Devanagari transliteration) vs Approach B (language-aware spelling & domain lexicon normalization with phonetic fallback).
- **UI:** `LanguageSelector` integrated into `LiveClassifier` with Auto-Detect, manual override, Approach A/B toggle, and expandable Original vs Normalized preview linked to `ExplainabilityPanel`.
- **Experiments:** `experiments/EXP-LANG-001/` through `EXP-LANG-005/` (included in **81/81** passing pytest suite; compact curated evaluation, not open-domain accuracy).

### Phase 3 — Voice-Based Complaint Registration
- **Technology:** Browser-native Web Speech API (`VoiceComplaintInput`), zero paid API keys, zero raw audio stored by SahiVibhag.
- **Workflow:** Speak → live interim preview → read-only transcript reference → mandatory editable review → detect/normalize → predict → exact XAI explanation.
- **Experiments:** `EXP-VOICE-001`/`002` honestly marked PENDING (no human audio corpus); `EXP-VOICE-003` simulated token-drop robustness (`0.9137` HI F1 even at 40% token drop); `EXP-VOICE-004` downstream mean latency `2.7755 ms` (v2.0.1 rerun); `EXP-VOICE-005` browser compatibility matrix.

### Phase 4 — Complaint Letter Generator
- **Backend:** Deterministic template generator (`POST /api/generate-letter`, `GET /api/ministries`) + ReportLab Unicode PDF export (`POST /api/generate-letter-pdf`, `Nirmala.ttc`). Zero external LLM dependency, zero invented personal details or contact addresses.
- **UI:** `ComplaintLetterGenerator` integrated into `LiveClassifier` with EN/HI/PA selector, optional applicant fields, editable preview, Copy Letter, Download PDF, and OS-shaped Print / Save PDF.
- **Verification:** Included in **81/81** passing pytest suite; `EXP-LETTER-001..006` (`100%` section completeness, `100%` verbatim fact preservation, `0%` fabricated emails/URLs, `0.0471 ms` mean generation as of v2.0.1).

### Phase 5 — Active Learning & Continuous Model Improvement
- **Persistence:** SQLite (`frontend/backend/data/sahivibhag.db`) kept strictly separate from original PIB datasets.
- **Security:** `/api/admin/*` endpoints require `X-Admin-Token` matching `SAHIVIBHAG_ADMIN_TOKEN` (fail closed `403` when unset).
- **UI:** `FeedbackWidget` inside `LiveClassifier` + new `Admin / Active Learning` tab (`AdminDashboard`) backed exclusively by persisted SQLite records.
- **Verification:** **81/81** pytest tests passing (`sahivibhag-cnb-v1.0` retained; v2.0.1 normalization fix verified with **0** regressions and 104-example regression set `0.9712` acc / `0.9707` Macro F1 / `0` Health↔Labour confusions); `EXP-AL-001` top-20% uncertainty recall **`78.57%`** (`11/14` errors); controlled simulation retraining verified (`0.9458` → `0.9532` HI Macro F1, `0.7486` PA F1; candidate **NOT** promoted).
