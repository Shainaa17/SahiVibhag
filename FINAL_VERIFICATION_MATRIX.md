# FINAL VERIFICATION MATRIX — SahiVibhag 2.0

**Allowed Statuses:** `PASS` | `FAIL` | `PARTIAL` | `NOT VERIFIED` | `NOT APPLICABLE`

| Requirement | Verification Method | Result | Evidence | Status |
|---|---|---|---|---|
| Original PIB datasets preserved untouched | `git status` & CSV inspect | Unchanged | `UCS551_SahiVibhag/01..02_*` | PASS |
| Hindi test Accuracy `0.9459`, Macro F1 `0.9458`, ROC-AUC `0.9963` | Independent Python eval | Exact match (`n=259`) | `hindi_test.csv` + live model | PASS |
| Punjabi zero-shot Macro F1 `0.7574` | Independent Python eval | Exact match (`n=316`) | `punjabi_processed.csv` + live model | PASS |
| Production model remains `sahivibhag-cnb-v1.0` | Model service & registry check | Retained (cand NOT promoted) | `model_service.py`, `test_e2e_workflows.py` | PASS |
| Exact XAI reconstruction (`575/575`, max err `0.0` / `1.7e-12`) | `EXP-XAI-002` + `pytest` | 100% exact | `experiments/EXP-XAI-002/metrics.json` | PASS |
| 4-script detection (`hi`, `pa`, `hi-Latn`, `pa-Latn`) | `EXP-LANG-001` + `pytest` | `1.000` (`n=112`) | `experiments/EXP-LANG-001/metrics.json` | PASS |
| Roman HI/PA & Mixed (Approach A vs B) | `EXP-LANG-002..005` + `pytest` | Curated `n=48` set (scoped) | `experiments/EXP-LANG-002..005/` | PASS |
| Voice component UI & privacy notice | Code audit + `vite build` | Built cleanly, zero audio stored | `VoiceComplaintInput.jsx` | PASS |
| Live human-audio WER/CER (`EXP-VOICE-001/002`) | Environment check | No recorded audio corpus | `experiments/EXP-VOICE-001..002/` | NOT VERIFIED |
| Live browser mic Workflow E | Hardware check | Requires Chromium + mic | `docs/DEMO_GUIDE.md` | NOT VERIFIED |
| Simulated ASR token-drop robustness (`EXP-VOICE-003`) | Script execution | HI `0.9137` F1 at 40% drop | `experiments/EXP-VOICE-003/metrics.json` | PASS |
| Complaint letter generation (8 ministries × 3 langs) | `pytest` (30 tests) + `EXP-LETTER-001..006` | `100%` completeness & verbatim facts | `experiments/EXP-LETTER-001/metrics.json` | PASS |
| Human letter fluency evaluation (`EXP-LETTER-004`) | Audit review | Automated checks only | `experiments/EXP-LETTER-004/report.md` | NOT VERIFIED |
| Unicode PDF export (`Nirmala.ttc`) | `pytest` + byte/font check | `100%` valid `%PDF-` (no OS shaping) | `test_complaint_letter.py` | PARTIAL |
| SQLite feedback persistence & audit trail | `test_active_learning.py` | 7 tables, dup guard, immutable rows | `frontend/backend/db.py` | PASS |
| Uncertainty sampling (`EXP-AL-001`) | Real `hindi_val.csv` (`n=249`) | `78.57%` error recall in top 20% | `experiments/EXP-AL-001/metrics.json` | PASS |
| Candidate training, promote & rollback | `pytest` + `EXP-AL-002..007` | Controlled sim verified; prod untouched | `test_active_learning.py` | PASS |
| Admin auth fails closed (`403` / `401`) | `pytest` | Verified | `test_active_learning.py` | PASS |
| Full backend + E2E test suite | `pytest` | **81 / 81 PASSED** (`4.10s`, incl. v2.0.1 healthcare regressions) | `frontend/backend/tests/` | PASS |
| Frontend production build | `npm --prefix frontend run build` | **PASS** (`606ms`) | `frontend/dist/` | PASS |
| Zero hardcoded secrets | Source scan | Clean | `docs/SECURITY_AND_PRIVACY_AUDIT.md` | PASS |
| Markdown image links (`20/20`) | Regex path verifier | `MISSING: []` | `SahiVibhag_Project_Report.md` | PASS |
| Markdown ↔ PDF section parity | Audit + `build_final_pdf.py` | Section 16 (Table 21) added | `SahiVibhag_Final_Report.pdf` | PASS |
| Public production RBAC / OAuth2 / HTTPS | Audit review | Shared env token only (dev-grade) | `docs/DEPLOYMENT_GUIDE.md` | PARTIAL |
