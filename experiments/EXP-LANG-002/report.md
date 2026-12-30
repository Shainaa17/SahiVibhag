# EXP-LANG-002 — Roman Hindi Normalization Comparison

| n | method | accuracy | macro_precision | macro_recall | macro_f1 | failures | failure_rate | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | none | 0.125 | 0.0156 | 0.125 | 0.0278 | 0 | 0.0 | 0.6495 |
| 16 | transliteration | 0.375 | 0.3333 | 0.375 | 0.3271 | 0 | 0.0 | 0.8585 |
| 16 | language_aware | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0.0 | 0.727 |
