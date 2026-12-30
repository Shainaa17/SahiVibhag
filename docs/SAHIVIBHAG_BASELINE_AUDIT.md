# SahiVibhag — Baseline Audit (Phase 0)

**Date:** 2026-12-28  
**Branch:** `main` (clean working tree, up to date with `origin/main`)  
**Audited Release:** SahiVibhag 1.0 (UCS551 Mini-Project)

---

## 1. Primary Technical Report Identification

Multiple report artifacts exist under `UCS551_SahiVibhag/09_project_report/`:

| File | Size | Role |
|---|---|---|
| `SahiVibhag_Project_Report.md` | 25.9 KB | **Primary editable technical report** (Markdown source covering Executive Summary, Tasks 1–9, Tables 1–12, Figures 1–13, Error Analysis, Limitations, Attribution) |
| `SahiVibhag_Final_Report.pdf` | 3.17 MB | Compiled PDF distribution generated from project artifacts |
| `build_report.py` | 16.0 KB | Script that generates `SahiVibhag_Project_Report.md` from CSV tables |
| `build_final_pdf.py` | 43.5 KB | Script that compiles the formatted PDF report |

**Decision:** `UCS551_SahiVibhag/09_project_report/SahiVibhag_Project_Report.md` is designated the **primary development report** and will be updated at the end of every phase while preserving all original UCS551 research content intact. SahiVibhag 2.0 additions will be clearly separated from original project work.

---

## 2. Repository Structure & Architecture

```
SahiVibhag/
├── .github/workflows/deploy.yml      # GitHub Pages CI/CD for frontend/dist
├── README.md                         # Project overview & reproduction commands
├── PROGRESS.md                       # Original 1.0 phase completion log
├── frontend/                         # React 18 + Vite 5 web application
│   ├── index.html
│   ├── package.json                  # react ^18.3.1, react-dom ^18.3.1, vite ^5.4.8
│   ├── vite.config.js                # base: "./", dev proxy /api -> http://127.0.0.1:5000
│   ├── public/figures/               # Copies of 13 300-dpi experiment PNGs
│   ├── backend/
│   │   ├── app.py                    # Flask 3 + flask-cors inference API (102 lines)
│   │   └── requirements.txt          # flask, flask-cors, numpy, pandas, scikit-learn
│   └── src/
│       ├── main.jsx
│       ├── App.jsx                   # Tab-based SPA shell (5 tabs)
│       ├── index.css                 # Custom CSS design system (navy/indigo/emerald/amber)
│       ├── data/results.js           # Static verified metrics & figure metadata
│       └── components/
│           ├── Navbar.jsx            # Sticky header with SV mark & 5 tabs
│           ├── Overview.jsx          # KPIs, temporal split, 8 ministry pills
│           ├── LiveClassifier.jsx    # Hindi/Punjabi text input -> POST /api/predict
│           ├── Performance.jsx       # Leaderboard bar chart, table, 10_ml_vs_dnn.png
│           ├── Experiments.jsx       # Filterable gallery of 8 original PNG figures
│           └── About.jsx             # Pipeline diagram & methodology cards
└── UCS551_SahiVibhag/                # Research & ML/DNN codebase (PRESERVED)
    ├── 01_raw_dataset/               # Raw JSONL scraped PIB releases & link lists
    ├── 02_processed_dataset/         # Cleaned Hindi splits + Punjabi zero-shot CSV
    ├── 03_data_collection_code/      # Polite ASP.NET PIB scraper (1.5 s delay)
    ├── 04_preprocessing_notebook/    # text_utils.py, run_preprocessing.py, notebook
    ├── 05_ml_notebook/               # run_ml_experiments.py, 02_ml_models.ipynb
    ├── 06_dnn_notebook/              # run_dnn_experiments.py, 03_dnn_from_scratch.ipynb
    ├── 07_optimization_module/       # Scratch NumPy BatchGD, SGD, MiniBatch, Momentum, RMSProp, Adam
    ├── 08_experimental_results/      # 16 CSV tables, JSON histories, NPZ evals, 13 PNG figures
    └── 09_project_report/            # Primary MD report, PDF, and build scripts
```

---

## 3. Existing Features

1. **Multilingual PIB Dataset Pipeline:** Polite ASP.NET ViewState scraping of Hindi and Punjabi releases with caching, resume, NFC normalization, HTML/dateline/signature/ministry-name masking, Indic regex tokenization, exact/near-duplicate removal (3-gram Jaccard ≥ 0.85), and temporal splitting.
2. **Traditional ML Benchmarking:** 6 tuned classifiers (KNN, Decision Tree, Random Forest, ComplementNB, Logistic Regression, LinearSVC) via 5-fold Stratified CV on BoW, Word TF-IDF, Char TF-IDF, Word+Char TF-IDF, plus Chi-square, Mutual Information, and Truncated SVD selection.
3. **Pure-NumPy Scratch DNN & Optimizers:** Configurable MLP with finite-difference gradient check (`max_rel_error = 1.611e-08 < 1e-6`), 6 scratch optimizers, activation sweeps, 30-trial random search, and regularization ablations.
4. **Cross-Lingual Zero-Shot Transfer:** Deterministic Unicode-offset Gurmukhi-to-Devanagari transliteration (`gurmukhi_to_devanagari`).
5. **Interactive Web Dashboard (React + Vite):** Overview, Live Classification (via Flask API), Model Performance, Experiments gallery, About.
6. **Live Flask Inference API:** Fits `BoW (CountVectorizer, ngram=(1,2), min_df=2, max_features=20000) + ComplementNB(alpha=1.0)` on `hindi_train.csv` at startup.

---

## 4. Existing API Endpoints

| Method | Endpoint | Purpose | Request | Response |
|---|---|---|---|---|
| `GET` | `/api/health` | Health check & model metadata | None | `{ status, model, train_samples, classes, note }` |
| `POST` | `/api/predict` | Classify Hindi/Punjabi text | `{ text: string (>=10 chars), language: "hi"\|"pa" }` | `{ predicted_ministry, confidence, probabilities[], detected_language, selected_language, used_transliteration, token_count, model }` |

---

## 5. Existing NLP & Model Pipeline

- **Preprocessing (`UCS551_SahiVibhag/04_preprocessing_notebook/text_utils.py`):**
  - `strip_html` → `normalize_unicode` (NFC, strip ZW chars) → strip URLs/datelines/signatures → `split_sentences` (up to `max_sentences=5` in training, `10` in API) → mask explicit ministry names (`MINISTRY_RE`), optional minister names (`MINISTER_RE`).
  - `indic_tokenize(text, remove_stopwords=True, min_len=2)` using regex `[\u0900-\u097F\u0A00-\u0A7F]+|[A-Za-z]+|\d+`, skipping pure digits and combining Hindi/Punjabi stopwords.
  - `detect_language(text)` uses Unicode character ratios: Gurmukhi ≥ 35% → `"pa"`, Devanagari ≥ 35% → `"hi"`, Latin ≥ 50% → `"en"`, else `"mixed"` / `"unknown"`.
  - `gurmukhi_to_devanagari(text)` maps Gurmukhi codepoints `U+0A01–U+0A6F` by `-0x0100` to Devanagari plus special mappings (`tippi`, `addak`, `iri`, `ura`, `ek onkar`, nukta consonants).
- **Production Classifier (`frontend/backend/app.py`):**
  - `CountVectorizer(tokenizer=tokenize_fn, token_pattern=None, ngram_range=(1, 2), min_df=2, max_features=20000)` → `12,562` features on `hindi_train.csv`.
  - `ComplementNB(alpha=1.0)`.
  - **Note on `predict_proba`:** In `ComplementNB`, `predict_proba` computes softmax over the normalized complement log-likelihood scores (`feature_log_prob_` weighted negatively for complement counts). These are **uncalibrated model scores**, not calibrated probabilities.

---

## 6. Existing Dataset Statistics

From `cleaning_summary.csv` and `dataset_summary.csv`:

- **Raw scraped:** 1,422 Hindi releases, 318 Punjabi releases (0 fetch errors).
- **After cleaning:** 1,405 Hindi (`897` train 2023–2025, `249` val Jan–Jun 2026, `259` test Jul–Dec 2026) and 316 Punjabi (zero-shot only).
- **Dropped:** Hindi: 2 missing, 1 language, 2 exact dup, 12 near dup, 0 translation leak. Punjabi: 2 exact dup.

| Ministry | Hindi Train | Hindi Val | Hindi Test | Hindi Total | Punjabi Total | Mean Words |
|---|---:|---:|---:|---:|---:|---:|
| Agriculture | 112 | 32 | 34 | 178 | 43 | 162.6 |
| Health | 116 | 28 | 30 | 174 | 45 | 164.1 |
| Railways | 107 | 33 | 30 | 170 | 43 | 159.8 |
| Education | 112 | 32 | 33 | 177 | 45 | 154.0 |
| Finance | 116 | 33 | 34 | 183 | 45 | 182.9 |
| Road Transport | 110 | 30 | 37 | 177 | 37 | 170.9 |
| Rural Development | 114 | 33 | 28 | 175 | 22 | 169.5 |
| Labour | 110 | 28 | 33 | 171 | 36 | 155.6 |

---

## 7. Existing Model Performance (Independent Test Set, Jul–Dec 2026, n=259)

From `final_leaderboard.csv` and `extra_experiments.csv`:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC-AUC | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Naive Bayes (ComplementNB)** | **0.9459** | **0.9460** | **0.9461** | **0.9458** | **0.9459** | **0.9963** | 0.328 |
| Logistic Regression | 0.9305 | 0.9319 | 0.9310 | 0.9304 | 0.9305 | 0.9945 | 6.873 |
| SVM (LinearSVC) | 0.9305 | 0.9316 | 0.9313 | 0.9301 | 0.9306 | 0.9919 | 0.821 |
| Random Forest | 0.9035 | 0.9067 | 0.9031 | 0.9023 | 0.9033 | 0.9943 | 26.241 |
| DNN - RMSProp | 0.8996 | 0.9036 | 0.9000 | 0.8983 | 0.9004 | 0.9905 | 3.145 |
| DNN - Best Config (reg.) | 0.8919 | 0.8922 | 0.8921 | 0.8912 | 0.8917 | 0.9868 | 0.343 |
| DNN - Adam | 0.8726 | 0.8746 | 0.8715 | 0.8707 | 0.8728 | 0.9865 | 3.812 |
| DNN - Momentum | 0.8456 | 0.8506 | 0.8445 | 0.8439 | 0.8456 | 0.9824 | 1.952 |
| Decision Tree | 0.7954 | 0.8256 | 0.7958 | 0.7982 | 0.7980 | 0.9095 | 1.847 |
| DNN - Mini-Batch GD | 0.7954 | 0.8027 | 0.7935 | 0.7922 | 0.7940 | 0.9704 | 1.805 |
| KNN (SVD-250) | 0.6950 | 0.7678 | 0.6970 | 0.6985 | 0.7024 | 0.9264 | 13.033 |

Additional verified highlights:
- `Inverted Dropout (0.4)` DNN test Macro F1: `0.9142` (`regularization_comparison.csv`).
- Zero-shot Hindi→Punjabi: `0.0367` Macro F1 (raw Gurmukhi) → `0.5862` Macro F1 (Gurmukhi→Devanagari).
- Gradient check: `max_rel_error = 1.611e-08` (PASSED).

---

## 8. Baseline Tests & Runtime Environment Check

| Check | Result | Notes |
|---|---|---|
| Existing automated test suites | **None found** | No `pytest`, `unittest`, or frontend test files exist in the baseline repo. |
| Frontend production build (`npm --prefix frontend run build`) | **PASS** | Vite v5.4.21 built cleanly in `552ms` (38 modules, `dist/assets/index-CB417YOo.js` 164.75 kB). |
| Node.js / npm | `v24.18.0` / `11.16.0` | Working. |
| Python on PATH | `3.11.9` | Also present: `3.13`, `3.14`. |
| Python ML/API packages | **NOT INSTALLED** | `flask`, `flask_cors`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib` are missing from global Python 3.11, 3.13, and 3.14. A project-local `.venv` must be created and populated during Phase 1 setup. |

---

## 9. Existing Limitations & Technical Debt

1. **No automated tests:** Neither backend nor frontend has unit, integration, or E2E tests.
2. **No serialized model artifact:** `frontend/backend/app.py` refits `BoW + ComplementNB` from `hindi_train.csv` on every startup.
3. **No persistence layer:** No database exists for feedback, review queues, or model version metadata.
4. **No explainability:** `/api/predict` returns class scores only, with no feature contributions or confidence-calibration disclaimer.
5. **No Roman-script support:** `detect_language` classifies Hinglish and Roman Punjabi as `"en"` and `indic_tokenize` discards or leaves Latin tokens unmatched against the Devanagari BoW vocabulary.
6. **No voice input, letter generator, or feedback loop:** Citizens must manually type Devanagari/Gurmukhi text and cannot draft formal letters or report misclassifications.
7. **Font rendering:** `frontend/index.html` and `index.css` rely on system fallback fonts for Devanagari/Gurmukhi rather than explicitly declaring `Noto Sans Devanagari` / `Noto Sans Gurmukhi`.
8. **Python environment gap:** No committed virtual environment or lockfile for backend dependencies.
9. **Static frontend deployment:** GitHub Pages workflow builds only `frontend/dist` (static assets); live API features require the local Flask backend (graceful offline messaging must be preserved).
10. **Register gap:** Model is trained on formal PIB press releases; short citizen grievances use colloquial vocabulary.

---

## 10. Files Expected to Be Added or Modified (Summary)

- **Preserved unchanged:** `UCS551_SahiVibhag/01_raw_dataset/*`, `02_processed_dataset/*`, `03_data_collection_code/*`, `04_preprocessing_notebook/text_utils.py` (imported read-only), `05_ml_notebook/*`, `06_dnn_notebook/*`, `07_optimization_module/*`, `08_experimental_results/*`.
- **Modified:** `frontend/backend/app.py` (register new blueprints & keep existing `/api/health` and `/api/predict`), `frontend/backend/requirements.txt`, `frontend/index.html`, `frontend/src/index.css`, `frontend/src/App.jsx`, `frontend/src/components/Navbar.jsx`, `frontend/src/components/LiveClassifier.jsx`, `UCS551_SahiVibhag/09_project_report/SahiVibhag_Project_Report.md`, `README.md`.
- **New backend modules:** `frontend/backend/services/*`, `frontend/backend/routes/*`, `frontend/backend/models/*`, `frontend/backend/db.py`, `frontend/backend/tests/*`.
- **New frontend modules:** `frontend/src/components/ExplainabilityPanel/`, `LanguageSelector/`, `VoiceComplaintInput/`, `ComplaintLetterGenerator/`, `FeedbackWidget/`, `frontend/src/pages/AdminDashboard/`, `frontend/src/services/*`.
- **New research & docs:** `experiments/EXP-*/*`, `docs/DEVELOPMENT_ROADMAP.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/CHANGELOG.md`, `docs/API_DOCUMENTATION.md`.
