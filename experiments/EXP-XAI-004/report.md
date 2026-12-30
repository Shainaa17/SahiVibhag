# EXP-XAI-004 — Explanation Latency & Computational Overhead

- **Objective:** Measure real-time CPU latency of exact `ComplementNB` explanation generation compared to prediction alone.
- **Results (`n=575` documents):**
  - Hindi Test mean prediction: **0.4622 ms** (p95: **0.6714 ms**)
  - Hindi Test mean explanation: **0.8476 ms** (p95: **1.3098 ms**)
  - Punjabi mean prediction: **0.5280 ms**
  - Punjabi mean explanation: **0.7040 ms**
  - Overall mean explanation time: **0.7687 ms**
- **Figure:** `latency_comparison.png`
- **Conclusion:** Sub-millisecond exact explanations add negligible overhead and are suitable for interactive production use without GPU hardware or model retraining.
