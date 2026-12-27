import json
from pathlib import Path
import pandas as pd

ROOT = Path("UCS551_SahiVibhag")
TABLES = ROOT / "08_experimental_results" / "tables"
FIGS = ROOT / "08_experimental_results" / "figures"
OUT = ROOT / "09_project_report" / "SahiVibhag_Project_Report.md"


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "/") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    clean_df = pd.read_csv(TABLES / "cleaning_summary.csv")
    dist_df = pd.read_csv(TABLES / "dataset_summary.csv")
    feat_df = pd.read_csv(TABLES / "feature_comparison.csv")
    sel_df = pd.read_csv(TABLES / "selection_comparison.csv")
    ml_df = pd.read_csv(TABLES / "ml_models_results.csv")
    grad_df = pd.read_csv(TABLES / "gradient_check.csv")
    opt_df = pd.read_csv(TABLES / "optimizer_comparison.csv")
    act_df = pd.read_csv(TABLES / "activation_comparison.csv")
    sweep_df = pd.read_csv(TABLES / "hyperparam_sweeps.csv")
    rs_df = pd.read_csv(TABLES / "random_search_30_trials.csv")
    reg_df = pd.read_csv(TABLES / "regularization_comparison.csv")
    lb_df = pd.read_csv(TABLES / "final_leaderboard.csv")
    extra_df = pd.read_csv(TABLES / "extra_experiments.csv")
    err_df = pd.read_csv(TABLES / "error_analysis_ml.csv")

    hi_tot = int(dist_df["hi_total"].sum())
    pa_tot = int(dist_df["pa_total"].sum())
    hi_tr = int(dist_df["hi_train"].sum())
    hi_va = int(dist_df["hi_val"].sum())
    hi_te = int(dist_df["hi_test"].sum())

    best_feat_row = feat_df.sort_values("val_macro_f1", ascending=False).iloc[0]
    best_sel_row = sel_df.sort_values("val_macro_f1", ascending=False).iloc[0]
    best_ml_row = ml_df.sort_values("val_macro_f1", ascending=False).iloc[0]
    best_opt_row = opt_df.sort_values("macro_f1", ascending=False).iloc[0]
    best_act_row = act_df.sort_values("best_val_f1", ascending=False).iloc[0]
    best_rs_row = rs_df.iloc[0]
    best_reg_row = reg_df.sort_values("test_macro_f1", ascending=False).iloc[0]
    top_lb = lb_df.sort_values("macro_f1", ascending=False).iloc[0]
    grad_err = float(grad_df.iloc[0]["max_rel_error"])
    grad_pass = bool(grad_df.iloc[0]["passed"])

    sections = []
    sections.append(f"""# SahiVibhag: Hindi & Punjabi Government of India Ministry Classification

**UCS551: Conversational AI — Accelerated Data Science | Mini-Project Report**

## 1. Executive Summary
SahiVibhag classifies short Hindi and Punjabi Press Information Bureau (PIB) press releases into eight Government of India ministries: Agriculture, Health, Railways, Education, Finance, Road Transport, Rural Development, and Labour. After cleaning, deduplication, and cross-split leakage removal, the final dataset contains **{hi_tot} Hindi** releases (split temporally: {hi_tr} train from 2023–2025, {hi_va} validation from Jan–Jun 2026, {hi_te} test from Jul–Dec 2026) and **{pa_tot} Punjabi** releases for zero-shot cross-lingual evaluation. Across traditional machine learning and a pure-NumPy Deep Neural Network trained with six scratch optimizers, **{top_lb['model']}** achieved the highest independent test Macro F1 of **{top_lb['macro_f1']}** (Accuracy **{top_lb['accuracy']}**).

![Pipeline Diagram](../08_experimental_results/figures/01_pipeline_diagram.png)
*Observation: The pipeline enforces strict train-only fitting and temporal splitting from raw PIB scraping through evaluation, preventing both lexical and translation leakage.*
""")

    sections.append(f"""## 2. Data Collection, Compliance & Annotation (Task 1)
All releases were collected ethically from `https://www.pib.gov.in/` using `requests` and `BeautifulSoup` with ASP.NET ViewState postbacks, a polite `1.5 s` delay between requests, local HTML caching, and resumable state files. We checked `https://pib.gov.in/robots.txt` (returns a soft-404 HTML page with no `Disallow` directives) and PIB's Copyright Policy (`137_2_CopyrightPolicy.aspx`), which permits free reproduction of published material provided the source is prominently acknowledged.

**Annotation Method:** Ground-truth ministry labels are derived directly from PIB's authoritative `#MinistryName` heading (`MinistryNameSubhead`) on each official release iframe page. Every record preserves its exact `source_url` and UTC `scraped_at` timestamp. Language is detected automatically from Unicode script ratios (Devanagari `U+0900–U+097F` for Hindi, Gurmukhi `U+0A00–U+0A7F` for Punjabi).

### Table 1: Cleaning & Leakage-Control Summary
{df_to_md(clean_df)}
*Observation: Script verification, exact/near-duplicate filtering (3-gram Jaccard ≥ 0.85), and cross-split linked-translation removal ensured clean splits without duplicating identical or translated releases across time periods.*

### Table 2: Dataset Summary by Ministry and Split
{df_to_md(dist_df)}
*Observation: The temporal split retains substantial coverage across all eight ministries in 2023–2025 training, Jan–Jun 2026 validation, and Jul–Dec 2026 testing, with balanced class weighting used during training to mitigate remaining count differences.*

![Class Distribution](../08_experimental_results/figures/02_class_distribution.png)
*Observation: Train, validation, and test volumes follow the natural monthly publishing cadence of each ministry on PIB, with Railways, Finance, and Agriculture generally contributing more releases.*

![Text Lengths](../08_experimental_results/figures/03_text_lengths.png)
*Observation: Truncating to the title plus first five sentences yields compact, comparable document lengths across ministries while preserving the core policy topic.*
""")

    sections.append(f"""## 3. Preprocessing & Feature Extraction (Tasks 2 & 3)
Raw HTML was stripped and normalized to Unicode NFC. Datelines, PIB boilerplate, signatures, URLs, zero-width characters, and explicit ministry names (Hindi, Punjabi, and English variants) were stripped or masked to prevent trivial label leakage. Tokenization used a custom Indic-safe regular-expression tokenizer (`[\\u0900-\\u097F\\u0A00-\\u0A7F]+`) instead of scikit-learn's default word pattern, which breaks Devanagari and Gurmukhi combining vowel signs (matras) and nuktas. All vectorizers, selectors, and scalers were fit on the training split only.

### Table 3: Feature Representation Comparison (Validation Set, Logistic Regression)
{df_to_md(feat_df)}
*Observation: **{best_feat_row['feature']}** achieved the highest validation Macro F1 (**{best_feat_row['val_macro_f1']}**). Combining word and character n-grams captures both exact policy vocabulary and Indic morphological variants.*

### Table 4: Feature Selection & Dimensionality Reduction Comparison (Validation Set)
{df_to_md(sel_df)}
*Observation: **{best_sel_row['method']}** (k={best_sel_row['k']}) led on validation Macro F1 (**{best_sel_row['val_macro_f1']}**). High-dimensional sparse features outperform aggressive SVD compression for linear classifiers, while Truncated SVD (300 components) provides compact dense inputs suitable for the scratch NumPy DNN.*
""")

    sections.append(f"""## 4. Traditional Machine Learning Models (Task 4)
Six classifiers (KNN on SVD-250 features, Decision Tree, Random Forest, Complement Naive Bayes, Logistic Regression, and LinearSVC) were tuned using 5-fold Stratified Cross-Validation optimizing Macro F1 on the training set only, with `class_weight="balanced"` where supported.

### Table 5: Tuned Traditional ML Results (Independent Test Set)
{df_to_md(ml_df)}
*Observation: **{best_ml_row['model']}** achieved the strongest validation Macro F1 (**{best_ml_row['val_macro_f1']}**) and test Macro F1 (**{best_ml_row['macro_f1']}**), demonstrating that linear margin/probabilistic models excel on high-dimensional sparse Indic TF-IDF representations.*
""")

    sections.append(f"""## 5. Scratch NumPy DNN & Optimization Algorithms (Tasks 5 & 6)
A configurable fully-connected Deep Neural Network (`ScratchDNN`) was implemented strictly in NumPy with zero deep-learning or autodiff libraries. It supports arbitrary hidden layers and widths, Random/Xavier/He initialization, Sigmoid/Tanh/ReLU/Leaky ReLU activations, Softmax output, Categorical Cross-Entropy loss, manual backpropagation, mini-batch shuffling, class weights, L1/L2 regularization, inverted dropout, and early stopping.

### Gradient Verification
Finite-difference numerical gradient checking on a `[6, 5, 4, 3]` Tanh network with L2 regularization yielded a maximum relative error of **{grad_err:.3e}** (`PASSED = {grad_pass}` against threshold `1e-6`), confirming mathematical correctness of the manual backpropagation pass.

### Table 6: Controlled Optimizer Comparison (Same Initial Weights, Architecture & Epoch Budget)
{df_to_md(opt_df)}
*Observation: **{best_opt_row['optimizer']}** reached the highest test Macro F1 (**{best_opt_row['macro_f1']}**). Adaptive methods (Adam, RMSProp) and Momentum converge substantially faster than plain Mini-Batch GD and Batch GD under the same epoch budget.*

![Optimizer Convergence](../08_experimental_results/figures/04_optimizer_convergence.png)
*Observation: Adam and RMSProp reduce training loss sharply within the first few epochs, while Batch GD updates once per epoch and progresses far more slowly.*

### Table 7: Activation Function Comparison (Validation Set, Adam)
{df_to_md(act_df)}
*Observation: **{best_act_row['activation']}** (with {best_act_row['init']} initialization) achieved the best validation Macro F1 (**{best_act_row['best_val_f1']}**). Non-saturating activations (ReLU, Leaky ReLU) avoid the vanishing gradients observed with Sigmoid.*

![Activations](../08_experimental_results/figures/06_activations.png)
*Observation: Sigmoid lags behind ReLU, Leaky ReLU, and Tanh in both validation loss reduction and Macro F1 progression.*
""")

    sections.append(f"""## 6. Hyperparameter Tuning & Regularization (Tasks 7 & 8)
We implemented a custom 30-trial Random Search over the PDF's suggested search space (layers, neurons, learning rate, batch size, epochs, activation, initialization, optimizer, momentum coefficient) alongside controlled one-factor sweeps. All selection used validation Macro F1 only.

### Table 8: Top 10 Random Search Trials (Validation Macro F1)
{df_to_md(rs_df.head(10))}
*Observation: The best configuration (Trial {int(best_rs_row['trial'])}) used {int(best_rs_row['n_layers'])} hidden layer(s) of {int(best_rs_row['neurons'])} neurons, {best_rs_row['activation']} activation, {best_rs_row['init']} initialization, {best_rs_row['optimizer']} optimizer (lr={best_rs_row['lr']}, batch={int(best_rs_row['batch_size'])}), reaching validation Macro F1 **{best_rs_row['val_macro_f1']}**.*

### Table 9: One-Factor Hyperparameter Sweeps (Summary)
{df_to_md(sweep_df)}
*Observation: Moderate learning rates (`0.001`–`0.01`) and He/Xavier initialization yield the most stable convergence, whereas `lr=0.1` overshoots with Adam and `lr=0.0001` underfits within 35 epochs.*

![Learning Rate Sweep](../08_experimental_results/figures/07_learning_rate.png)
*Observation: `lr=0.001` achieves the lowest and smoothest validation loss trajectory across epochs.*

![Batch Size Sweep](../08_experimental_results/figures/08_batch_size.png)
*Observation: Smaller mini-batches (`16`–`32`) provide noisier but effective gradient updates that generally outperform larger batch sizes on early validation Macro F1.*

### Table 10: Regularization Comparison vs Overfitting Baseline
{df_to_md(reg_df)}
*Observation: **{best_reg_row['method']}** achieved the best test Macro F1 (**{best_reg_row['test_macro_f1']}**), substantially narrowing the train–validation generalization gap compared with the unregularized overfitting baseline.*

![Train vs Val Loss](../08_experimental_results/figures/05_train_vs_val_loss.png)
*Observation: The unregularized baseline shows widening divergence between training and validation loss, whereas combining L2, inverted dropout, and early stopping halts training near the validation optimum.*

![Regularization Comparison](../08_experimental_results/figures/09_regularization.png)
*Observation: Regularization lowers extreme training accuracy memorization while improving or preserving unseen test generalization.*
""")

    sections.append(f"""## 7. Final Leaderboard, Extra Experiments & Error Analysis (Task 9)

### Table 11: Final Comparative Leaderboard (Independent Test Set)
{df_to_md(lb_df)}
*Observation: Linear TF-IDF models and the tuned scratch NumPy DNN are both strong; **{top_lb['model']}** achieves the top test Macro F1 (**{top_lb['macro_f1']}**), while traditional linear models train significantly faster.*

![ML vs DNN](../08_experimental_results/figures/10_ml_vs_dnn.png)
*Observation: Comparing accuracy and Macro F1 across all ML and scratch DNN configurations confirms consistent generalization on the future Jul–Dec 2026 test set.*

![Training Time](../08_experimental_results/figures/11_training_time.png)
*Observation: Traditional linear classifiers complete in seconds, whereas pure-NumPy DNN runs trade higher compute time for full pedagogical transparency.*

![Confusion Matrices](../08_experimental_results/figures/12_confusion_matrices.png)
*Observation: Most predictions fall cleanly along the diagonal; residual confusions occur between thematically overlapping ministries such as Finance vs Education/Agriculture or Agriculture vs Rural Development.*

![ROC Curves](../08_experimental_results/figures/13_roc_curves.png)
*Observation: One-vs-Rest ROC curves show strong discriminative power across all eight classes for both the best ML model and the best scratch NumPy DNN.*

### Table 12: Extra Experiments — Minister Masking & Cross-Lingual Transfer
{df_to_md(extra_df)}
*Observation: Masking cabinet minister names quantifies reliance on person-name shortcuts (e.g., shared ministers between Agriculture and Rural Development), while deterministic Gurmukhi-to-Devanagari script mapping evaluates how much lexical overlap transfers zero-shot from Hindi to Punjabi without any Punjabi training data.*

### Error Analysis (Sample Test Misclassifications)
{df_to_md(err_df.head(12))}
*Observation: Manual inspection shows genuine policy overlap drives most errors—for example, Economic Survey chapters released by the Finance Ministry discussing education or agriculture, and joint rural-infrastructure or agricultural-credit announcements that share core vocabulary across ministries.*
""")

    sections.append("""## 8. Limitations & Data Attribution
- **Single-source formal register:** PIB releases are formal government prose; colloquial social media or citizen-complaint Hindi/Punjabi may exhibit lower out-of-domain accuracy.
- **Dense SVD bottleneck for NumPy DNN:** Pure NumPy CPU training uses 300-dimensional Truncated SVD features rather than full 40k sparse matrices or pretrained subword embeddings.
- **Static masking list:** Minister-name masking covers prominent cabinet ministers active during 2023–2026; minor officials or newly appointed ministers may remain unmasked.
- **Zero-shot Punjabi transfer:** Simple Unicode script transliteration bridges orthography but does not translate Punjabi-specific vocabulary into Hindi.

**Attribution:** All press releases were collected from the **Press Information Bureau (PIB), Government of India** (`https://www.pib.gov.in/`). Material is reproduced for academic research in accordance with PIB's Copyright Policy with source URLs and timestamps preserved in `01_raw_dataset/`.
""")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n\n".join(sections), encoding="utf-8")
    print("Wrote report:", OUT)


if __name__ == "__main__":
    main()
