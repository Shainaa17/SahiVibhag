# EXP-XAI-003 — Explanation Consistency Across Hindi and Punjabi Inputs

- **Objective:** Evaluate explanation determinism and compare supporting/opposing feature profiles across Hindi (native Devanagari) and Punjabi (zero-shot Gurmukhi→Devanagari).
- **Results:**
  - Determinism: **50 / 50 (100.0%)** identical JSON explanations on repeated calls.
  - Hindi mean top-k supporting / opposing features: **10.0** / **9.95**.
  - Punjabi mean top-k supporting / opposing features: **9.45** / **8.52**.
  - Linked Hindi–Punjabi pairs found in `hindi_test`: **16** (agreement rate: 0.875, mean top-10 Jaccard: 0.1094).
- **Conclusion:** Explanations are 100% deterministic. Cross-script feature alignment highlights the orthographic gap where transliterated Punjabi produces fewer overlapping supporting features than native Hindi.
