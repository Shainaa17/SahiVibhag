# SahiVibhag 2.0 — Development Roadmap

This roadmap organizes the expansion of **SahiVibhag** into an intelligent, multilingual government grievance routing platform across 7 traceable phases. All original UCS551 datasets, models, experiments, and benchmark tables remain untouched.

---

## Phase Overview

| Phase | Name | Primary Deliverable | Status |
|---|---|---|---|
| **0** | Repository Audit & Baseline | `docs/SAHIVIBHAG_BASELINE_AUDIT.md`, roadmap, status tracker, changelog | **Completed** |
| **1** | Explainable AI (XAI) | Model-specific ComplementNB contribution service, `POST /api/explain`, interactive `ExplainabilityPanel`, `EXP-XAI-001` | **Completed** |
| **2** | Hinglish & Roman Punjabi | 4-script detector, Roman Hindi & Roman Punjabi normalizers, approach comparison, `LanguageSelector`, `EXP-LANG-001..005` | **Completed** |
| **3** | Voice-Based Registration | Browser Web Speech API modular `VoiceComplaintInput` (hi-IN / pa-IN / en-IN), editable transcript, `EXP-VOICE-001..005` | **Implemented / Tested** |
| **4** | Complaint Letter Generator | Structured multilingual template engine (EN/HI/PA), factual-consistency guardrails, copy/PDF export, `EXP-LETTER-001..006` | **Completed** |
| **5** | Active Learning & Admin | SQLite persistence, feedback API, uncertainty sampling, human-review queue, dataset/model versioning, controlled retraining, `AdminDashboard`, `EXP-AL-001..007` | **Completed** |
| **6** | Integration & Final Validation | Full regression suite, E2E workflow tests, API docs, audit/security/deploy/demo docs, final report & PDF | **Completed** |

---

## Phase Details & Technical Decisions

### Phase 1 — Explainable AI (`EXP-XAI-001`)
- **Environment setup:** Create project `.venv` and install `frontend/backend/requirements.txt` + `pytest` (leaving global Python untouched).
- **Exact ComplementNB math:** Verify sklearn's `ComplementNB` scoring formula (`score_c(x) = sum_j x_j * (-feature_log_prob_[c, j])` plus class prior handling when `fit_prior=True`, noting `ComplementNB` uses `feature_log_prob_` already normalized by L1 norm when `norm=False`). Decompose the predicted class score vs runner-up / baseline mean to obtain **exact additive per-feature contributions** that sum to the model's exact score margin (faithfulness check `< 1e-9`).
- **UI:** Dedicated `ExplainabilityPanel` showing predicted ministry, uncalibrated score disclaimer, top supporting and opposing features (word unigrams/bigrams), alternative ministries, natural-language summary, and expandable technical formula view.
- **API:** `POST /api/explain` (consistent with `/api/predict`, zero retraining required).

### Phase 2 — Hinglish & Roman Punjabi (`EXP-LANG-001` to `EXP-LANG-004`)
- **4-script detection:** Extend beyond Unicode ratio checks using curated Roman Hindi & Roman Punjabi lexical/morphological markers (e.g., Punjabi `da/di/de/nu/vich/sada/tussi/pind/kisan` vs Hindi `ka/ki/ke/ko/mein/humara/gaon/sadak`) plus English/mixed handling.
- **Comparative evaluation:** Implement and benchmark two distinct strategies on a manually verified evaluation set covering all 8 ministries × 4 scripts:
  - **Approach A:** Rule-based phonetic/grapheme transliteration → existing Devanagari classifier.
  - **Approach B:** Curated lexical + phonetic normalization mapping Roman Hindi/Punjabi directly into canonical Devanagari domain & function tokens before the existing classifier.
- **UI:** `LanguageSelector` supporting auto-detect, manual override across Devanagari Hindi, Gurmukhi Punjabi, Hinglish, and Roman Punjabi, with clear detected-script feedback.

### Phase 3 — Voice-Based Complaint Registration (`EXP-VOICE-001`)
- **Implementation:** Modular `VoiceComplaintInput` using the browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) — zero paid external API cost, zero raw audio storage on backend, explicit mic permissions, start/stop controls, live recording indicator, `hi-IN` / `pa-IN` / `en-IN` selector, editable transcript, never auto-submits.
- **Fallback:** Graceful unsupported-browser and denied-permission UX with clear instructions.

### Phase 4 — Complaint Letter Generator (`EXP-LETTER-001`)
- **Implementation:** Deterministic, template-driven `complaint_generation_service.py` supporting Hindi, English, and Punjabi.
- **Guardrails:** Strictly separates *predicted ministry recommendation* from verified official authority; never fabricates dates, emails, portals, legal provisions, or personal data; marks missing optional applicant fields with explicit placeholders.
- **UI:** Editable letter preview, copy to clipboard, print-to-PDF / download PDF, regenerate, switch language (EN/HI/PA).

### Phase 5 — Active Learning & Continuous Improvement (`EXP-AL-001` to `EXP-AL-003`)
- **Persistence:** SQLite (`frontend/backend/data/sahivibhag.db`, kept strictly separate from `UCS551_SahiVibhag/02_processed_dataset/`).
- **Tables:** `feedback`, `review_audit`, `model_versions`, `dataset_versions`, `retraining_runs`.
- **Uncertainty Sampling:** Shannon entropy of `predict_proba`, top-1 margin (`p1 - p2`), low-confidence threshold flagging, and repeated confusion tracking.
- **Human-in-the-Loop:** Review queue (`pending` → `approved` / `rejected`), immutable original prediction record.
- **Controlled Retraining:** Trains candidate `ComplementNB` on `hindi_train.csv` + approved feedback snapshot only; evaluates against fixed `hindi_val.csv` and `hindi_test.csv` benchmarks; blocks promotion on regression; never auto-deploys.
- **UI:** `FeedbackWidget` inside the complaint workflow + dedicated `AdminDashboard` tab.

### Phase 6 — System Integration & Final Validation
- Unified 7-step complaint workflow in the UI.
- Full `pytest` backend suite + frontend build & component tests + E2E workflow verification.
- Documentation audit: `SahiVibhag_Project_Report.md`, `docs/API_DOCUMENTATION.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/CHANGELOG.md`, `README.md`.

---

## Non-Negotiable Constraints

- Preserve all original PIB raw/processed datasets and labels untouched.
- Never overwrite original experiment tables, figures, or model benchmarks.
- Never fabricate metrics, counts, explanations, or official ministry contact details.
- Keep core classification fully deterministic and offline-capable (no LLM required).
- Keep the project runnable after every phase.
