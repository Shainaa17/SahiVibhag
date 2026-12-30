# Changelog

All notable changes for SahiVibhag 2.0 are documented in this file.

## [2.0.0-phase0] — 2026-12-28
### Added
- `docs/SAHIVIBHAG_BASELINE_AUDIT.md` — full Phase 0 audit of repository, datasets, benchmarks, API endpoints, frontend components, and environment status.
- `docs/DEVELOPMENT_ROADMAP.md` — phased implementation plan and architectural decisions for Features 01–05.
- `docs/IMPLEMENTATION_STATUS.md` — live feature completion tracker.
- `docs/CHANGELOG.md` — chronological development log.

### Verified
- Git status clean on `main` (up to date with `origin/main`).
- Frontend production build (`npm --prefix frontend run build`) passes cleanly (`552ms`).
- Identified `UCS551_SahiVibhag/09_project_report/SahiVibhag_Project_Report.md` as the primary editable technical report.
- Flagged missing Python ML/API packages across global Python 3.11/3.13/3.14; `.venv` setup scheduled for Phase 1.

## [2.0.0-phase1] — 2026-12-28
### Added
- Project-local `.venv` with `flask`, `flask-cors`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, and `pytest`.
- `frontend/backend/services/model_service.py` — shared `ModelBundle` singleton (`sahivibhag-cnb-v1.0`) serving exact `BoW + ComplementNB(alpha=1.0)`.
- `frontend/backend/services/explainability_service.py` — mathematically exact `ComplementNB` additive score and margin decomposition engine.
- `frontend/backend/routes/explain.py` — `POST /api/explain` Flask Blueprint with strict validation.
- `frontend/backend/tests/test_explainability.py` — 17-test `pytest` suite covering agreement, faithfulness (`< 1e-9`), signs, determinism, Punjabi transliteration, and error handling.
- `frontend/src/services/explainabilityService.js` — frontend API client helpers.
- `frontend/src/components/ExplainabilityPanel/ExplainabilityPanel.jsx` — interactive XAI panel with supporting/opposing bars, unigram/bigram views, 8-class table, uncalibrated-score disclosure, and expandable technical verification.
- `experiments/run_xai_experiments.py` and verified artifacts under `experiments/EXP-XAI-001/` through `EXP-XAI-004/`.
- `docs/API_DOCUMENTATION.md` — full endpoint reference for `/api/health`, `/api/predict`, and `/api/explain`.

### Changed
- Refactored `frontend/backend/app.py` to use `create_app()` and shared `model_service`, preserving full backward compatibility for `/api/health` and `/api/predict`.
- Integrated `ExplainabilityPanel` into `frontend/src/components/LiveClassifier.jsx` and added scoped XAI CSS rules to `frontend/src/index.css`.
- Appended Section 9 (*Explainable AI for Ministry Classification*) to `UCS551_SahiVibhag/09_project_report/SahiVibhag_Project_Report.md` without modifying original Sections 1–8.

## [2.0.0-phase2] — 2026-12-28
### Added
- `frontend/backend/services/language_detection_service.py` — 4-script (`hi`, `pa`, `hi-Latn`, `pa-Latn`) + `mixed`/`en`/`unknown` detection with uncalibrated heuristic scores and uncertainty indicators.
- `frontend/backend/services/transliteration_service.py` — Approach A (phonetic Roman→Devanagari transliteration) and Approach B (language-aware spelling & domain lexicon normalization).
- `frontend/backend/routes/language.py` — `POST /api/detect-language` and `POST /api/normalize`.
- `frontend/src/services/languageService.js` and `frontend/src/components/LanguageSelector/LanguageSelector.jsx`.
- `experiments/eval_data/multilingual_eval.csv` — 48 manually verified examples (separate from training data) across Roman HI, Roman PA, Mixed HI-EN, and Mixed PA-EN.
- `frontend/backend/tests/test_language.py` — 14 new tests covering detection, normalization, Roman XAI faithfulness, manual override, and error handling.
- `experiments/run_lang_experiments.py` and verified outputs under `experiments/EXP-LANG-001/` through `EXP-LANG-005/`.

### Changed
- Extended `model_service.py`, `explainability_service.py`, `routes/explain.py`, and `app.py` with backward-compatible 4-script normalization support.
- Updated `LiveClassifier.jsx` with live script detection, manual override, Approach A/B selector, and expandable Original vs Normalized text preview.
- Appended Section 10 to `SahiVibhag_Project_Report.md` and updated `docs/API_DOCUMENTATION.md`, `docs/IMPLEMENTATION_STATUS.md`, and `docs/DEVELOPMENT_ROADMAP.md`.

## [2.0.0-phase3] — 2026-12-28
### Added
- `frontend/src/services/voiceService.js` — Web Speech API capability detection, duration formatting, and error mapping.
- `frontend/src/components/VoiceComplaintInput/VoiceComplaintInput.jsx` — modular voice input component with `hi-IN` / `pa-IN` / `en-IN` selection, start/stop controls, live recording indicator, interim preview, original transcript reference, error handling, unsupported-browser fallback, and privacy notice.
- `experiments/run_voice_experiments.py` and `experiments/EXP-VOICE-001/` through `EXP-VOICE-005/` (with `001`/`002` honestly marked PENDING — no fabricated human audio metrics).

### Changed
- Integrated `Type Complaint / Speak Complaint (Voice)` mode switcher and editable transcript review into `frontend/src/components/LiveClassifier.jsx`.
- Appended Section 11 to `SahiVibhag_Project_Report.md` and Section 13 (Table 18, Figure 19) to `build_final_pdf.py`.

## [2.0.0-phase4] — 2026-12-28
### Added
- `frontend/backend/services/complaint_generation_service.py` — exact 8-ministry metadata registry, deterministic EN/HI/PA template generator, factual validator, and ReportLab Unicode (`Nirmala.ttc`) PDF exporter.
- `frontend/backend/routes/complaint.py` — `GET /api/ministries`, `POST /api/generate-letter`, `POST /api/generate-letter-pdf`.
- `frontend/src/services/complaintService.js` and `frontend/src/components/ComplaintLetterGenerator/ComplaintLetterGenerator.jsx`.
- `frontend/backend/tests/test_complaint_letter.py` — 30 new tests (all 8 ministries × 3 languages, optional fields, validation errors, Unicode PDF export).
- `experiments/run_letter_experiments.py` and `experiments/EXP-LETTER-001/` through `EXP-LETTER-006/`.

### Changed
- Registered `complaint_bp` in `frontend/backend/app.py`.
- Integrated `ComplaintLetterGenerator` into `frontend/src/components/LiveClassifier.jsx` and added styles to `index.css`.
- Appended Section 12 to `SahiVibhag_Project_Report.md` and Section 14 (Table 19) to `build_final_pdf.py`.

## [2.0.0-phase5] — 2026-12-28
### Added
- `frontend/backend/db.py` — SQLite persistence with schema versioning and 7 normalized tables (`feedback`, `review_records`, `dataset_versions`, `model_versions`, `training_runs`, `evaluation_results`, `promotion_history`).
- `frontend/backend/services/feedback_service.py`, `active_learning_service.py`, `model_registry_service.py`.
- `frontend/backend/routes/feedback.py` and protected `frontend/backend/routes/admin.py` (fail-closed `SAHIVIBHAG_ADMIN_TOKEN`).
- `frontend/src/services/feedbackService.js`, `FeedbackWidget.jsx`, and `pages/AdminDashboard/AdminDashboard.jsx`.
- `frontend/backend/tests/test_active_learning.py` — full lifecycle, auth, deduplication, dataset versioning, training, promotion, and rollback tests.
- `experiments/run_al_experiments.py` and `experiments/EXP-AL-001/` through `EXP-AL-007/`.

### Changed
- Wired `feedback_bp`, `admin_bp`, `init_db()`, and `ensure_baseline_registered()` into `frontend/backend/app.py`.
- Integrated `FeedbackWidget` into `LiveClassifier.jsx` and added `Admin / Active Learning` tab to `Navbar.jsx` + `App.jsx` (all 5 original tabs preserved).
- Appended Section 13 to `SahiVibhag_Project_Report.md` and Section 15 (Table 20, Figure 20) to `build_final_pdf.py`.

## [2.0.0] — 2026-12-28 (Phase 6 — Final Integration & Release Audit)
### Added
- `frontend/backend/tests/test_e2e_workflows.py` — E2E integration tests covering Workflows A, B, C, D, F, and G.
- `docs/FINAL_ARCHITECTURE_AUDIT.md`, `docs/SECURITY_AND_PRIVACY_AUDIT.md`, `docs/FINAL_TEST_REPORT.md`, `docs/DEPLOYMENT_GUIDE.md`, `docs/DEMO_GUIDE.md`, `docs/RELEASE_CHECKLIST.md`.

### Changed
- Appended Section 14 (final release audit, benchmarks, and production model decision) to `SahiVibhag_Project_Report.md`.
- Marked Phase 6 Completed in `docs/IMPLEMENTATION_STATUS.md` and `docs/DEVELOPMENT_ROADMAP.md`.
- Added runtime SQLite DB and artifact ignores to `.gitignore`.

## [2.0.0-final-audit] — 2026-12-28
### Added
- `FINAL_PROJECT_AUDIT.md`, `FINAL_REPORT_QUALITY_AUDIT.md`, `FINAL_VERIFICATION_MATRIX.md`.

### Fixed
- Closed Markdown ↔ PDF parity gap by adding **Section 16 (Table 21 — Phase 6 Final Integration, Performance & Release Verification)** to `UCS551_SahiVibhag/09_project_report/build_final_pdf.py` and regenerating `SahiVibhag_Final_Report.pdf`.

## [2.0.1] — 2026-12-30 (Critical Bug Fix — Health vs Labour Hinglish Normalization)
### Fixed
- Root cause: `transliteration_service.py` fell back to phonetic transliteration for English/Hinglish medical words (`humare`, `doctors`, `medicines`, `treatment`, `emergency`, `district`, `nurse`/`nurses`, `kami`, `shortage`, etc.), leaving only `अस्पताल` (`H-L = -0.624`, shared with ESIC Labour releases) and `दवा` matched.
- Expanded `SPELLING_VARIANTS` and `DOMAIN_ROMAN_TO_DEV` with linguistically accurate formal Hindi equivalents matching the real `hindi_train.csv` vocabulary (`चिकित्सा`, `दवाओं`, `उपचार`, `आपातकालीन`, `जिला`, `मरीजों`, `नर्सों`, `बिस्तर`, etc.). No hardcoded ministry overrides; production model `sahivibhag-cnb-v1.0` untouched.

### Added
- `experiments/eval_data/multilingual_regression_100.csv` — 104-example balanced regression dataset (13 × 8 ministries, strictly separate from PIB benchmarks).
- `frontend/backend/tests/test_healthcare_regression.py` — 11 automated regression tests (exact bug report, paraphrases, Devanagari/mixed equivalents, hard Labour negatives).

### Verified
- Exact complaint moved from **`Labour (20.68%)`** → **`Health (67.7%)`** (uncalibrated comparative score).
- `pytest`: **81 / 81 PASSED** (`4.10s`).
- Official PIB benchmarks unchanged: Hindi (`n=259`) Acc `0.9459`, Macro F1 `0.9458`, ROC-AUC `0.9963`; Punjabi zero-shot (`n=316`) Acc `0.7658`, Macro F1 `0.7574`.
- 104-example regression set: Acc `0.9712` (`101/104`), Macro F1 `0.9707`, Health P `1.0000` / R `0.9231`, Health↔Labour confusions `0`.

## [2.0.1-sync] — 2026-12-30 (Global Results & Documentation Sync Audit)
### Added
- `docs/POST_CHANGE_REGRESSION_REPORT.md` — full before-vs-after revalidation across all Phase 1–5 experiment scripts.
- `GLOBAL_RESULTS_CONSISTENCY_AUDIT.md` — repository-wide consistency matrix.

### Changed
- Synchronized `81 / 81` pytest counts and v2.0.1 rerun latencies (`EXP-XAI-004` `0.7687 ms`, `EXP-VOICE-004` `2.7755 ms`, `EXP-LETTER-006` `0.0471 ms` / `15.5924 ms`) across `README.md`, `FINAL_PROJECT_AUDIT.md`, `docs/FINAL_TEST_REPORT.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/RELEASE_CHECKLIST.md`, `SahiVibhag_Project_Report.md`, and `build_final_pdf.py` Table 21 (keeping Section 16.1 removed from PDF per user request).
- Regenerated `SahiVibhag_Final_Report.pdf`.
