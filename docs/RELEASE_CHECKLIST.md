# SahiVibhag 2.0 — Final Release Checklist

- [x] Original UCS551 datasets, notebooks, optimizers, and benchmark tables preserved untouched
- [x] All 5 original UI tabs preserved + `Admin / Active Learning` tab added
- [x] Phase 1 Explainable AI (`POST /api/explain`) verified (`575/575` exact reconstructions)
- [x] Phase 2 4-script detection & Roman normalization verified (`EXP-LANG-001..005`)
- [x] Phase 3 Voice input component integrated with privacy notice & fallback (`EXP-VOICE-001/002` honestly marked PENDING)
- [x] Phase 4 Complaint letter generator (8 ministries × 3 langs) + Unicode PDF export verified
- [x] Phase 5 SQLite active learning, review queue, dataset versioning, candidate training, promote & rollback verified
- [x] Production model decision documented (`sahivibhag-cnb-v1.0` retained; simulated candidate NOT promoted)
- [x] Admin security verified (`403` when unset, `401` when invalid, zero hardcoded secrets)
- [x] Full backend test suite: **81 / 81 PASSED** (`pytest`, incl. v2.0.1 healthcare regressions)
- [x] Frontend production build: **PASS** (`vite build`)
- [x] Primary Markdown report (`SahiVibhag_Project_Report.md`) & PDF (`SahiVibhag_Final_Report.pdf`) updated
- [x] Audit, security, test, deployment, demo, and API documentation created
- [ ] Optional before public production: add `frontend/backend/data/*.db` & `*.pkl` to `.gitignore`, replace dev env token with RBAC/OAuth2, collect live human audio corpus for `EXP-VOICE-001/002`
