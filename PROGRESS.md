# UCS551 SahiVibhag — Progress

## Completed (All Phases)
- Phase 0: Verified `pib.gov.in` (`robots.txt` soft 404, no disallow rules; Copyright Policy allows free reproduction with source attribution).
- Phase 1: Polite ASP.NET scraping (`1.5 s` delay, caching, resume) collected **1,422 Hindi** releases (from 5,778 links) and **318 Punjabi** releases (from 877 links) with **0 errors**.
- Phase 2: Cleaned, NFC-normalized, stripped HTML/datelines/signatures/ministry names, deduplicated, removed cross-split translation leakage, and temporally split into **1,405 Hindi** (`897` train, `249` val, `259` test) + **316 Punjabi** zero-shot releases.
- Phase 3: Feature comparison (best: `BoW`, val macro F1 `0.9391`), selection/reduction (`None`, `Chi-square`, `Mutual Information`, `Truncated SVD`), 6 tuned ML models (`Naive Bayes / ComplementNB` led at **test accuracy `0.9459`, macro F1 `0.9458`, ROC-AUC `0.9963`**), minister-name masking ablation, and Hindi→Punjabi zero-shot transfer (`0.0367` → **`0.5862` macro F1** with Gurmukhi→Devanagari mapping).
- Phase 4: Pure-NumPy `ScratchDNN` passed finite-difference gradient check (`max_rel_error = 1.611e-08 < 1e-6`). Controlled 6-optimizer comparison (`RMSProp` `0.8983`, `Adam` `0.8707`, `Momentum` `0.8439`, `SGD` `0.8283`, `Mini-Batch GD` `0.7922`, `Batch GD` `0.6002`), activation comparison, one-factor sweeps, 30-trial random search, and regularization (`Inverted Dropout 0.4` reached **test macro F1 `0.9142`**; `L2+Dropout+ES` reduced overfitting gap from `0.1004` to `0.0643`).
- Phase 5: Generated all 13 300-dpi figures, 14 CSV tables, and executed all 3 notebooks from a clean kernel keeping all outputs.
- Phase 6: Wrote final report `09_project_report/SahiVibhag_Project_Report.md`, verified all 9 PDF tasks, and packaged `UCS551_SahiVibhag.zip`.
