# EXP-LANG-004 — Cross-Script Classification Performance

| script | n | accuracy | macro_f1 | method |
| --- | --- | --- | --- | --- |
| Hindi (Devanagari, PIB test) | 259 | 0.9459 | 0.9458 | native_devanagari |
| Punjabi (Gurmukhi, PIB zero-shot) | 316 | 0.7658 | 0.7574 | gurmukhi_to_devanagari |
| Roman Hindi (Approach A) | 16 | 0.375 | 0.3271 | transliteration |
| Roman Hindi (Approach B) | 16 | 1.0 | 1.0 | language_aware |
| Roman Punjabi (Approach A) | 16 | 0.375 | 0.3819 | transliteration |
| Roman Punjabi (Approach B) | 16 | 1.0 | 1.0 | language_aware |
