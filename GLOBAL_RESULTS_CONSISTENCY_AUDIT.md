# GLOBAL RESULTS CONSISTENCY AUDIT — SahiVibhag v2.0.1

**Date:** 2026-12-30  
**Authoritative Source:** `docs/POST_CHANGE_REGRESSION_REPORT.md` + live `experiments/EXP-*/metrics.json`  
**Final Status:** **SYNCHRONIZED WITH DOCUMENTED EXCEPTIONS** *(Section 16.1 omitted from `SahiVibhag_Final_Report.pdf` per explicit user request)*

| Result / Claim | Authoritative Value | File | Previous Value | Status | Correction |
|---|---|---|---|---|---|
| Official Hindi test (`n=259`) | Acc `0.9459`, F1 `0.9458`, AUC `0.9963` | All reports, `README.md`, `results.js` | Exact match | **MATCH** | None needed |
| Official Punjabi zero-shot (`n=316`) | Acc `0.7658`, F1 `0.7574` | All reports, `README.md` | Exact match | **MATCH** | None needed |
| `EXP-XAI-002` exact reconstructions | `575/575`, max err `0.0` | All reports, `README.md` | Exact match | **MATCH** | None needed |
| `EXP-XAI-004` mean explain latency | `0.7687 ms` (v2.0.1 rerun) | `README.md`, `SahiVibhag_Project_Report.md` | `0.8794 ms` | **UPDATED** | Updated to `0.7687 ms` (baseline preserved as historical) |
| `EXP-LANG-001` detection (`n=112`) | `1.0000` | All reports | Exact match | **MATCH** | None needed |
| `EXP-LANG-002..005` Approach B | `1.0000` (curated `n=48`, scoped) | All reports, `README.md` | Exact match | **MATCH** | Scoped caveat verified |
| `EXP-VOICE-001/002` audio WER/CER | PENDING / NOT VERIFIED | All reports, `README.md` | PENDING | **NOT VERIFIED** | Kept honestly PENDING |
| `EXP-VOICE-003` 40% token drop | HI `0.9137`, PA `0.7067` | All reports, `README.md` | Exact match | **MATCH** | None needed |
| `EXP-VOICE-004` downstream latency | `2.7755 ms` mean (v2.0.1 rerun) | `README.md`, `SahiVibhag_Project_Report.md` | `2.3127 ms` / `2.31 ms` | **UPDATED** | Updated to `2.7755 ms` |
| `EXP-LETTER-006` gen / PDF latency | `0.0471 ms` / `15.5924 ms` | `README.md`, `SahiVibhag_Project_Report.md` | `0.0663 ms` / `17.3929 ms` | **UPDATED** | Updated to latest rerun |
| `EXP-AL-001` top-20% error recall | `11/14 = 0.7857` | All reports, `README.md` | Exact match | **MATCH** | None needed |
| `EXP-AL-002..007` sim candidate | HI `0.9532`, PA `0.7486` (NOT promoted) | All reports, `README.md` | Exact match | **MATCH** | Promotion rejection verified |
| Automated `pytest` suite count | **81 / 81 PASSED** (`4.10s`) | `README.md`, `FINAL_PROJECT_AUDIT.md`, `FINAL_TEST_REPORT.md`, `IMPLEMENTATION_STATUS.md`, `RELEASE_CHECKLIST.md`, `SahiVibhag_Project_Report.md`, `build_final_pdf.py` | `70/70` (and earlier `17/17`, `31/31`, `61/61`, `65/65`) | **UPDATED** | Synchronized to `81 / 81 PASSED` |
| `SahiVibhag_Final_Report.pdf` Sec 16.1 | Omitted per user request | `build_final_pdf.py` / PDF | Removed | **NOT APPLICABLE** | Kept removed per user instruction |
| Production model | `sahivibhag-cnb-v1.0` | All docs & code | Exact match | **MATCH** | Unchanged |
