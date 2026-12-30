# SahiVibhag 2.0 — Final Test Report

**Date:** 2026-12-28

## 1. Automated Test Suites

| Suite | Category | Tests | Result | Notes |
|---|---|---:|---|---|
| `test_explainability.py` | Unit / API / XAI Faithfulness | 17 | **PASS** | Exact reconstruction `< 1e-9`, determinism, HI/PA agreement |
| `test_language.py` | Detection / Normalization / API | 14 | **PASS** | 4-script + mixed, Approach A/B, Roman XAI, override |
| `test_complaint_letter.py` | Templates / Guardrails / PDF | 30 | **PASS** | All 8 ministries × 3 langs, verbatim preservation, `Nirmala.ttc` PDF |
| `test_active_learning.py` | SQLite / Auth / Registry / Rollback | 4 | **PASS** | Fail-closed `403`, `401`, dup guard, full train→promote→rollback |
| `test_healthcare_regression.py` | Hinglish Health vs Labour Regressions (v2.0.1) | 11 | **PASS** | Exact bug report, paraphrases, Devanagari/mixed, hard Labour negatives |
| `test_e2e_workflows.py` | End-to-End Integration (A,B,C,D,F,G) | 5 | **PASS** | Full citizen detect→predict→explain→letter→PDF→feedback flow |
| **Total Backend (`pytest`)** | **Regression + E2E** | **81** | **81 / 81 PASS** | `4.10s` on Python 3.11.9 (`.venv`) |
| **Frontend Build (`vite build`)** | Production Bundle | 1 | **PASS** | `682ms`, `dist/assets/index-g4uqa1ah.js` (`201.89 kB`) |

## 2. Manual / Hardware-Limited Items (Not Fabricated)
- **Workflow E (Live microphone + Web Speech API streaming):** Browser-hardware dependent; verified structurally via build & code audit, requires manual Chromium check (`docs/DEMO_GUIDE.md`).
- **`EXP-VOICE-001` / `EXP-VOICE-002` (Human audio WER/CER):** Marked **PENDING** — no recorded human audio corpus available.
- **Human linguistic fluency evaluation (`EXP-LETTER-004`):** Automated structural & fact checks passed; human fluency scoring not conducted.

## 3. Repeatable Latency Benchmarks (CPU)
| Stage | Mean (ms) | Notes |
|---|---:|---|
| Cold model load (`hindi_train.csv`) | `2187.7` | One-time at startup |
| Language detection | `0.049` | p95 `0.073 ms` |
| Roman normalization (Approach B) | `0.044` | Lexicon + phonetic fallback |
| `ComplementNB` prediction | `0.417` | Sparse BoW vector |
| Exact XAI explanation | `0.530` | Full 12,562-vocab additive decomposition |
| Complaint letter template | `0.023` | EN / HI / PA |
| Unicode PDF export (`Nirmala.ttc`) | `45.82` | ReportLab A4 selectable-text PDF |
