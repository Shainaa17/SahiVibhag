# SahiVibhag 2.0 — Final Architecture Audit

**Date:** 2026-12-28 | **Release:** SahiVibhag 2.0

## 1. Preserved Original Assets (UCS551)
All original assets remain untouched:
- `UCS551_SahiVibhag/01_raw_dataset/*` & `02_processed_dataset/*`
- `UCS551_SahiVibhag/03_data_collection_code/*`
- `UCS551_SahiVibhag/04_preprocessing_notebook/text_utils.py`
- `UCS551_SahiVibhag/05_ml_notebook/*`, `06_dnn_notebook/*`, `07_optimization_module/*`
- `UCS551_SahiVibhag/08_experimental_results/*`
- Original Sections 1–8 of `SahiVibhag_Project_Report.md` and Sections 1–10 of `build_final_pdf.py`.

## 2. Final Backend Architecture (`frontend/backend/`)
```
app.py                              # Flask factory (create_app), blueprint registration, CORS
db.py                               # Context-managed SQLite layer (7 tables + schema_meta)
services/
  model_service.py                  # Singleton BoW + ComplementNB(alpha=1.0) (sahivibhag-cnb-v1.0)
  explainability_service.py         # Exact additive ComplementNB score/margin decomposition
  language_detection_service.py     # 4-script + mixed/en/unknown detector
  transliteration_service.py        # Approach A (phonetic) & Approach B (language-aware)
  complaint_generation_service.py   # Exact 8-ministry EN/HI/PA template engine + ReportLab PDF
  feedback_service.py               # Anonymous, deduplicated feedback + review audit trail
  active_learning_service.py        # Uncalibrated entropy, margin & least-score sampling
  model_registry_service.py         # Immutable datasets, candidate training, promote/rollback
routes/
  explain.py, language.py, complaint.py, feedback.py, admin.py
tests/
  test_explainability.py, test_language.py, test_complaint_letter.py,
  test_active_learning.py, test_e2e_workflows.py
```

## 3. Final Frontend Architecture (`frontend/src/`)
6 tabs (`Overview`, `Live Classification`, `Model Performance`, `Experiments`, `Admin / Active Learning`, `About`) preserving the original React 18 + Vite 5 + custom CSS design system:
- `components/ExplainabilityPanel/`
- `components/LanguageSelector/`
- `components/VoiceComplaintInput/`
- `components/ComplaintLetterGenerator/`
- `components/FeedbackWidget/`
- `pages/AdminDashboard/`
- `services/{explainability,language,voice,complaint,feedback}Service.js`

## 4. Production Model Decision
- **Retained Production Model:** **`sahivibhag-cnb-v1.0`** (`BoW + ComplementNB (alpha=1.0)` trained on `hindi_train.csv`).
- **Benchmark:** Hindi test Macro F1 **`0.9458`** (`n=259`), Punjabi zero-shot Macro F1 **`0.7574`** (`n=316`).
- **Why simulated candidate `sahivibhag-cnb-cand-20261228101828-a4ff` was NOT promoted:** Although Hindi Macro F1 moved `0.9458 → 0.9532` (`+0.0074`) in controlled simulation using `hindi_val.csv`, Punjabi zero-shot Macro F1 slipped `0.7574 → 0.7486` (`-0.0088`). Per promotion policy, no simulated candidate is promoted into production.

## 5. Audit Findings & Technical Debt
- No duplicate classification logic between `/api/predict` and `/api/explain`.
- Zero hardcoded API keys or secrets in frontend or backend.
- All frontend API calls use relative `/api/*` paths.
- Runtime SQLite DB (`frontend/backend/data/`) should be ignored in `.gitignore` prior to production commits.
