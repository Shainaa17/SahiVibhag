# SahiVibhag — UCS551 Mini-Project

End-to-end Hindi & Punjabi Government of India ministry classification pipeline using scraped Press Information Bureau (PIB) releases (`2023–2026`), traditional ML models, and a pure-NumPy Deep Neural Network trained with 6 scratch optimization algorithms.

## Structure
- `01_raw_dataset/` — Raw scraped JSONL releases (with `source_url`, `scraped_at`, `ministry_heading`), HTML cache, and scraper log.
- `02_processed_dataset/` — Cleaned, deduplicated, leak-free temporal splits (`train: 2023–2025`, `val: Jan–Jun 2026`, `test: Jul–Dec 2026`) and Punjabi zero-shot set.
- `03_data_collection_code/` — Polite ASP.NET postback scraper (`1.5 s` delay, caching, resume).
- `04_preprocessing_notebook/` — Indic-safe tokenizer, text cleaning, preprocessing script, and executed EDA notebook.
- `05_ml_notebook/` — Feature comparison, selection/reduction, tuned ML models (6 classifiers), extra experiments, and executed ML notebook.
- `06_dnn_notebook/` — Pure-NumPy `ScratchDNN`, gradient check, 6-optimizer comparison, sweeps, 30-trial random search, regularization, and executed DNN notebook.
- `07_optimization_module/` — Scratch NumPy implementations of Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, and Adam.
- `08_experimental_results/` — Saved CSV tables, histories, and 13 publication-grade 300 dpi figures.
- `09_project_report/` — Final project report with tables, figures, observations, error analysis, limitations, and PIB attribution.

## Reproducibility
```bash
pip install -r requirements.txt
python UCS551_SahiVibhag/03_data_collection_code/run_collection.py
python UCS551_SahiVibhag/04_preprocessing_notebook/run_preprocessing.py
python UCS551_SahiVibhag/05_ml_notebook/run_ml_experiments.py
python UCS551_SahiVibhag/06_dnn_notebook/run_dnn_experiments.py
python UCS551_SahiVibhag/08_experimental_results/make_figures.py
python UCS551_SahiVibhag/build_notebooks.py
```

## Data Attribution
Data sourced from Press Information Bureau (PIB), Government of India (`https://www.pib.gov.in/`). PIB's Copyright Policy permits free reproduction with prominent source attribution.
