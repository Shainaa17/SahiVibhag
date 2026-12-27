# SahiVibhag

**Hindi & Punjabi Government of India Ministry Classification** (UCS551: Conversational AI — Accelerated Data Science Mini-Project).

Classifies short Hindi and Punjabi Press Information Bureau (PIB) press releases (`2023–2026`) into eight ministries: **Agriculture**, **Health**, **Railways**, **Education**, **Finance**, **Road Transport**, **Rural Development**, and **Labour**.

## Technologies
- Python 3.13, NumPy, Pandas, SciPy, scikit-learn
- Requests & BeautifulSoup4 (polite ASP.NET ViewState scraping with `1.5 s` delay, caching, and resume)
- Matplotlib (300 dpi figures), Jupyter (`nbformat` / `nbconvert`)

## Dataset & Methodology
- **Source:** Official PIB press releases (`https://www.pib.gov.in/`), reproduced with attribution per PIB's Copyright Policy. Labels come from the `#MinistryName` heading.
- **Collection:** 1,422 Hindi releases (from 5,778 links) and 318 Punjabi releases (from 877 links), `0` fetch errors.
- **Preprocessing:** Unicode NFC normalization, HTML/dateline/signature/ministry-name masking, custom Indic-safe regex tokenizer, exact/near-duplicate filtering (3-gram Jaccard ≥ 0.85), cross-split linked-translation filtering.
- **Temporal Split:** Hindi — **1,405** clean releases (`897` train: 2023–2025, `249` val: Jan–Jun 2026, `259` test: Jul–Dec 2026). Punjabi — **316** clean releases for zero-shot cross-lingual evaluation.
- **Features & Selection (fit on train only):** Compared BoW, Word TF-IDF, Char TF-IDF, and Word+Char TF-IDF (`BoW` led val Macro F1: `0.9391`), plus Chi-square, Mutual Information, and Truncated SVD.

## Models & Key Results (Independent Test Set)
- **Best ML Model:** `Naive Bayes (ComplementNB)` — Accuracy **`0.9459`**, Macro F1 **`0.9458`**, ROC-AUC **`0.9963`** (`0.328 s`).
- **Other Tuned ML Models (Macro F1):** Logistic Regression `0.9304`, LinearSVC `0.9301`, Random Forest `0.9023`, Decision Tree `0.7982`, KNN `0.6985`.
- **Scratch NumPy DNN (`06_dnn_notebook/`):** Pure NumPy, configurable layers, Random/Xavier/He init, Sigmoid/Tanh/ReLU/Leaky ReLU, Softmax + Categorical Cross-Entropy, manual backprop, L1/L2, inverted dropout, early stopping. Gradient check passed (`max_rel_error = 1.611e-08 < 1e-6`).
- **Controlled 6-Optimizer Comparison (`07_optimization_module/`, Macro F1):** `RMSProp` **`0.8983`**, `Adam` `0.8707`, `Momentum` `0.8439`, `SGD` `0.8283`, `Mini-Batch GD` `0.7922`, `Batch GD` `0.6002`.
- **Regularization:** `Inverted Dropout (0.4)` improved test Macro F1 from `0.8720` → **`0.9142`**; `L2 + Dropout + Early Stopping` cut the train–val gap from `0.1004` → `0.0643`.
- **Extra Experiments:**
  - Masking minister names slightly improved `LinearSVC` (`0.9301` → `0.9338` Macro F1).
  - Zero-shot Hindi→Punjabi jumped from `0.0367` (raw Gurmukhi) → **`0.5862`** Macro F1 (`0.5918` accuracy) with deterministic Gurmukhi→Devanagari transliteration.

## Structure
```
UCS551_SahiVibhag/
  01_raw_dataset/            Raw JSONL releases and link indexes
  02_processed_dataset/      Cleaned Hindi splits and Punjabi zero-shot CSVs
  03_data_collection_code/   PIB ASP.NET scraper and runner
  04_preprocessing_notebook/ Indic tokenizer, cleaning script, EDA notebook
  05_ml_notebook/            ML pipeline, extra experiments, ML notebook
  06_dnn_notebook/           Pure-NumPy DNN, experiments, executed notebook
  07_optimization_module/    Scratch Batch GD, SGD, Mini-Batch, Momentum, RMSProp, Adam
  08_experimental_results/   CSV tables, JSON histories, 13 figures (300 dpi)
  09_project_report/         Final project report
  requirements.txt
```

## Execution
```bash
pip install -r UCS551_SahiVibhag/requirements.txt
python UCS551_SahiVibhag/03_data_collection_code/run_collection.py
python UCS551_SahiVibhag/04_preprocessing_notebook/run_preprocessing.py
python UCS551_SahiVibhag/05_ml_notebook/run_ml_experiments.py
python UCS551_SahiVibhag/06_dnn_notebook/run_dnn_experiments.py
python UCS551_SahiVibhag/08_experimental_results/make_figures.py
python UCS551_SahiVibhag/build_notebooks.py
python UCS551_SahiVibhag/09_project_report/build_report.py
```

## Attribution
Data sourced from the **Press Information Bureau (PIB), Government of India** (`https://www.pib.gov.in/`).
