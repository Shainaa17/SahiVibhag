# EXP-XAI-002 — Explanation Reconstruction & Faithfulness Validation

- **Objective:** Verify that feature-level contributions sum exactly to scikit-learn's `ComplementNB._joint_log_likelihood` scores and top-vs-runner-up margins.
- **Hypothesis:** Because `ComplementNB` is strictly additive in log-complement space (no class prior in multi-class mode), reconstruction errors will be at floating-point machine precision (`<< 1e-7`).
- **Results (575 documents):**
  - Exact match rate (`< 1e-7`): **575 / 575 (100.00%)**
  - Max score abs error: **0.000e+00**
  - Mean score abs error: **0.000e+00**
  - Max margin abs error: **1.705e-12**
  - Max mean-contrast abs error: **1.066e-12**
- **Figure:** `reconstruction_error_hist.png`
- **Conclusion:** Every generated explanation is mathematically faithful to the exact ComplementNB decision score and margin.
