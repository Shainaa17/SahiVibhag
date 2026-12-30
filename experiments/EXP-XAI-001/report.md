# EXP-XAI-001 — ComplementNB Feature Contribution Decomposition

- **Objective:** Decompose exact `ComplementNB` decision scores into unigram and bigram feature contributions across Hindi and Punjabi evaluation sets.
- **Hypothesis:** Word unigrams and bigrams both actively contribute to multi-class separation, with higher active feature overlap in in-domain Hindi releases than zero-shot transliterated Punjabi releases.
- **Methodology:** Ran `explain_prediction()` on all 259 Hindi test releases (`hindi_test.csv`) and 316 Punjabi releases (`punjabi_processed.csv`, Gurmukhi→Devanagari transliterated).
- **Results:**
  - Hindi Test (`n=259`): Mean active features = **81.87** (61.44 unigrams, 20.43 bigrams), mean margin vs runner-up = **46.334**, accuracy = **0.9459**.
  - Punjabi Zero-Shot (`n=316`): Mean active features = **24.43**, mean margin = **10.1117**, accuracy = **0.7658**.
- **Figure:** `active_features_by_ministry.png`
- **Failure Analysis:** Lower Punjabi accuracy corresponds directly to fewer matched Devanagari vocabulary features after character-offset transliteration (orthographic bridge without lexical translation).
- **Reproducibility:** `.venv\Scripts\python.exe experiments\run_xai_experiments.py`
