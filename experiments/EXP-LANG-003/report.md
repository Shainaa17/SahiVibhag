# EXP-LANG-003 — Roman Punjabi Normalization Comparison

| n | method | accuracy | macro_precision | macro_recall | macro_f1 | failures | failure_rate | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | none | 0.125 | 0.0156 | 0.125 | 0.0278 | 0 | 0.0 | 0.6189 |
| 16 | transliteration | 0.375 | 0.4554 | 0.375 | 0.3819 | 0 | 0.0 | 0.7317 |
| 16 | language_aware | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0.0 | 0.7004 |
