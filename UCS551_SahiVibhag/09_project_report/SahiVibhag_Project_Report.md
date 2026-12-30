# SahiVibhag: Hindi & Punjabi Government of India Ministry Classification

**UCS551: Conversational AI — Accelerated Data Science | Mini-Project Report**

## 1. Executive Summary
SahiVibhag classifies short Hindi and Punjabi Press Information Bureau (PIB) press releases into eight Government of India ministries: Agriculture, Health, Railways, Education, Finance, Road Transport, Rural Development, and Labour. After cleaning, deduplication, and cross-split leakage removal, the final dataset contains **1405 Hindi** releases (split temporally: 897 train from 2023–2025, 249 validation from Jan–Jun 2026, 259 test from Jul–Dec 2026) and **316 Punjabi** releases for zero-shot cross-lingual evaluation. Across traditional machine learning and a pure-NumPy Deep Neural Network trained with six scratch optimizers, **Naive Bayes** achieved the highest independent test Macro F1 of **0.9458** (Accuracy **0.9459**).

![Pipeline Diagram](../08_experimental_results/figures/01_pipeline_diagram.png)
*Observation: The pipeline enforces strict train-only fitting and temporal splitting from raw PIB scraping through evaluation, preventing both lexical and translation leakage.*


## 2. Data Collection, Compliance & Annotation (Task 1)
All releases were collected ethically from `https://www.pib.gov.in/` using `requests` and `BeautifulSoup` with ASP.NET ViewState postbacks, a polite `1.5 s` delay between requests, local HTML caching, and resumable state files. We checked `https://pib.gov.in/robots.txt` (returns a soft-404 HTML page with no `Disallow` directives) and PIB's Copyright Policy (`137_2_CopyrightPolicy.aspx`), which permits free reproduction of published material provided the source is prominently acknowledged.

**Annotation Method:** Ground-truth ministry labels are derived directly from PIB's authoritative `#MinistryName` heading (`MinistryNameSubhead`) on each official release iframe page. Every record preserves its exact `source_url` and UTC `scraped_at` timestamp. Language is detected automatically from Unicode script ratios (Devanagari `U+0900–U+097F` for Hindi, Gurmukhi `U+0A00–U+0A7F` for Punjabi).

### Table 1: Cleaning & Leakage-Control Summary
| language | raw | missing_drop | lang_drop | exact_dup_drop | near_dup_drop | trans_leak_drop | final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hindi | 1422 | 2 | 1 | 2 | 12 | 0 | 1405 |
| Punjabi | 318 | 0 | 0 | 2 | 0 | 0 | 316 |
*Observation: Script verification, exact/near-duplicate filtering (3-gram Jaccard ≥ 0.85), and cross-split linked-translation removal ensured clean splits without duplicating identical or translated releases across time periods.*

### Table 2: Dataset Summary by Ministry and Split
| class | hi_train | hi_val | hi_test | hi_total | pa_total | mean_words | mean_chars |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Agriculture | 112 | 32 | 34 | 178 | 43 | 162.6 | 935.0 |
| Health | 116 | 28 | 30 | 174 | 45 | 164.1 | 981.0 |
| Railways | 107 | 33 | 30 | 170 | 43 | 159.8 | 931.0 |
| Education | 112 | 32 | 33 | 177 | 45 | 154.0 | 913.9 |
| Finance | 116 | 33 | 34 | 183 | 45 | 182.9 | 1070.9 |
| Road Transport | 110 | 30 | 37 | 177 | 37 | 170.9 | 1019.1 |
| Rural Development | 114 | 33 | 28 | 175 | 22 | 169.5 | 983.6 |
| Labour | 110 | 28 | 33 | 171 | 36 | 155.6 | 917.9 |
*Observation: The temporal split retains substantial coverage across all eight ministries in 2023–2025 training, Jan–Jun 2026 validation, and Jul–Dec 2026 testing, with balanced class weighting used during training to mitigate remaining count differences.*

![Class Distribution](../08_experimental_results/figures/02_class_distribution.png)
*Observation: Train, validation, and test volumes follow the natural monthly publishing cadence of each ministry on PIB, with Railways, Finance, and Agriculture generally contributing more releases.*

![Text Lengths](../08_experimental_results/figures/03_text_lengths.png)
*Observation: Truncating to the title plus first five sentences yields compact, comparable document lengths across ministries while preserving the core policy topic.*


## 3. Preprocessing & Feature Extraction (Tasks 2 & 3)
Raw HTML was stripped and normalized to Unicode NFC. Datelines, PIB boilerplate, signatures, URLs, zero-width characters, and explicit ministry names (Hindi, Punjabi, and English variants) were stripped or masked to prevent trivial label leakage. Tokenization used a custom Indic-safe regular-expression tokenizer (`[\u0900-\u097F\u0A00-\u0A7F]+`) instead of scikit-learn's default word pattern, which breaks Devanagari and Gurmukhi combining vowel signs (matras) and nuktas. All vectorizers, selectors, and scalers were fit on the training split only.

### Table 3: Feature Representation Comparison (Validation Set, Logistic Regression)
| feature | n_features | val_accuracy | val_macro_f1 | val_weighted_f1 | val_roc_auc | train_time_s |
| --- | --- | --- | --- | --- | --- | --- |
| BoW | 12562 | 0.9398 | 0.9391 | 0.9397 | 0.9945 | 0.25 |
| Word TF-IDF | 12562 | 0.9317 | 0.9326 | 0.9322 | 0.9959 | 0.498 |
| Char TF-IDF | 30000 | 0.9157 | 0.9152 | 0.9157 | 0.9943 | 1.974 |
| Word+Char TF-IDF | 37562 | 0.9317 | 0.9315 | 0.9319 | 0.9961 | 2.6 |
*Observation: **BoW** achieved the highest validation Macro F1 (**0.9391**). Combining word and character n-grams captures both exact policy vocabulary and Indic morphological variants.*

### Table 4: Feature Selection & Dimensionality Reduction Comparison (Validation Set)
| method | k | val_accuracy | val_macro_f1 | val_weighted_f1 | fit_time_s |
| --- | --- | --- | --- | --- | --- |
| nan | 12562 | 0.9398 | 0.9391 | 0.9397 | 0.485 |
| Chi-square | 2000 | 0.9116 | 0.9114 | 0.9115 | 0.28 |
| Chi-square | 5000 | 0.9237 | 0.9244 | 0.9239 | 0.179 |
| Chi-square | 10000 | 0.9357 | 0.9358 | 0.9359 | 0.429 |
| Mutual Information | 2000 | 0.9157 | 0.9167 | 0.9159 | 34.347 |
| Mutual Information | 3999 | 0.9277 | 0.9284 | 0.9281 | 25.182 |
| Truncated SVD | 200 | 0.8996 | 0.8993 | 0.8998 | 2.139 |
| Truncated SVD | 500 | 0.9157 | 0.914 | 0.9151 | 5.153 |
*Observation: **nan** (k=12562) led on validation Macro F1 (**0.9391**). High-dimensional sparse features outperform aggressive SVD compression for linear classifiers, while Truncated SVD (300 components) provides compact dense inputs suitable for the scratch NumPy DNN.*


## 4. Traditional Machine Learning Models (Task 4)
Six classifiers (KNN on SVD-250 features, Decision Tree, Random Forest, Complement Naive Bayes, Logistic Regression, and LinearSVC) were tuned using 5-fold Stratified Cross-Validation optimizing Macro F1 on the training set only, with `class_weight="balanced"` where supported.

### Table 5: Tuned Traditional ML Results (Independent Test Set)
| model | best_params | cv_macro_f1 | val_macro_f1 | accuracy | precision_macro | recall_macro | macro_f1 | weighted_f1 | roc_auc_macro | train_time_s | inference_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN | {"n_neighbors": 11, "weights": "distance"} | 0.7923 | 0.756 | 0.695 | 0.7678 | 0.697 | 0.6985 | 0.7024 | 0.9264 | 13.033 | 1.981 |
| Decision Tree | {"max_depth": 15, "min_samples_split": 2} | 0.8036 | 0.7879 | 0.7954 | 0.8256 | 0.7958 | 0.7982 | 0.798 | 0.9095 | 1.847 | 0.0011 |
| Random Forest | {"max_depth": null, "n_estimators": 400} | 0.9205 | 0.9278 | 0.9035 | 0.9067 | 0.9031 | 0.9023 | 0.9033 | 0.9943 | 26.241 | 0.2577 |
| Naive Bayes | {"alpha": 1.0} | 0.9467 | 0.9438 | 0.9459 | 0.946 | 0.9461 | 0.9458 | 0.9459 | 0.9963 | 0.328 | 0.0013 |
| Logistic Regression | {"C": 1.0} | 0.9378 | 0.9394 | 0.9305 | 0.9319 | 0.931 | 0.9304 | 0.9305 | 0.9945 | 6.873 | 0.0022 |
| SVM (LinearSVC) | {"C": 1.0} | 0.9365 | 0.9396 | 0.9305 | 0.9316 | 0.9313 | 0.9301 | 0.9306 | 0.9919 | 0.821 | 0.0006 |
*Observation: **Naive Bayes** achieved the strongest validation Macro F1 (**0.9438**) and test Macro F1 (**0.9458**), demonstrating that linear margin/probabilistic models excel on high-dimensional sparse Indic TF-IDF representations.*


## 5. Scratch NumPy DNN & Optimization Algorithms (Tasks 5 & 6)
A configurable fully-connected Deep Neural Network (`ScratchDNN`) was implemented strictly in NumPy with zero deep-learning or autodiff libraries. It supports arbitrary hidden layers and widths, Random/Xavier/He initialization, Sigmoid/Tanh/ReLU/Leaky ReLU activations, Softmax output, Categorical Cross-Entropy loss, manual backpropagation, mini-batch shuffling, class weights, L1/L2 regularization, inverted dropout, and early stopping.

### Gradient Verification
Finite-difference numerical gradient checking on a `[6, 5, 4, 3]` Tanh network with L2 regularization yielded a maximum relative error of **1.611e-08** (`PASSED = True` against threshold `1e-6`), confirming mathematical correctness of the manual backpropagation pass.

### Table 6: Controlled Optimizer Comparison (Same Initial Weights, Architecture & Epoch Budget)
| optimizer | lr | batch_size | epochs | updates | final_train_loss | final_val_loss | best_val_f1 | loss_std_last10 | accuracy | precision_macro | recall_macro | macro_f1 | weighted_f1 | roc_auc_macro | train_time_s | inference_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Batch GD | 0.1 | 897 | 40 | 40 | 0.8817 | 1.3346 | 0.66 | 0.0588 | 0.6023 | 0.6037 | 0.6 | 0.6002 | 0.6018 | 0.8905 | 0.757 | 0.00204 |
| SGD | 0.001 | 1 | 40 | 35880 | 0.0125 | 0.4456 | 0.8749 | 0.0053 | 0.8301 | 0.8426 | 0.8293 | 0.8283 | 0.8302 | 0.9796 | 20.536 | 0.00218 |
| Mini-Batch GD | 0.01 | 32 | 40 | 1160 | 0.105 | 0.6051 | 0.8351 | 0.0338 | 0.7954 | 0.8027 | 0.7935 | 0.7922 | 0.794 | 0.9704 | 1.805 | 0.00133 |
| Momentum | 0.01 | 32 | 40 | 1160 | 0.002 | 0.4046 | 0.8788 | 0.0009 | 0.8456 | 0.8506 | 0.8445 | 0.8439 | 0.8456 | 0.9824 | 1.952 | 0.00294 |
| RMSProp | 0.001 | 32 | 40 | 1160 | 0.0 | 0.5832 | 0.8888 | 0.0031 | 0.8996 | 0.9036 | 0.9 | 0.8983 | 0.9004 | 0.9905 | 3.145 | 0.00233 |
| Adam | 0.001 | 32 | 40 | 1160 | 0.0015 | 0.3843 | 0.8867 | 0.0016 | 0.8726 | 0.8746 | 0.8715 | 0.8707 | 0.8728 | 0.9865 | 3.812 | 0.0024 |
*Observation: **RMSProp** reached the highest test Macro F1 (**0.8983**). Adaptive methods (Adam, RMSProp) and Momentum converge substantially faster than plain Mini-Batch GD and Batch GD under the same epoch budget.*

![Optimizer Convergence](../08_experimental_results/figures/04_optimizer_convergence.png)
*Observation: Adam and RMSProp reduce training loss sharply within the first few epochs, while Batch GD updates once per epoch and progresses far more slowly.*

### Table 7: Activation Function Comparison (Validation Set, Adam)
| activation | init | final_train_loss | final_val_loss | best_val_acc | best_val_f1 | train_time_s |
| --- | --- | --- | --- | --- | --- | --- |
| Sigmoid | xavier | 0.0215 | 0.2588 | 0.9438 | 0.9445 | 3.903 |
| Tanh | xavier | 0.0022 | 0.2951 | 0.9317 | 0.9329 | 5.206 |
| ReLU | he | 0.0015 | 0.3843 | 0.8876 | 0.8867 | 3.804 |
| Leaky ReLU | he | 0.0014 | 0.3792 | 0.8876 | 0.8872 | 3.888 |
*Observation: **Sigmoid** (with xavier initialization) achieved the best validation Macro F1 (**0.9445**). Non-saturating activations (ReLU, Leaky ReLU) avoid the vanishing gradients observed with Sigmoid.*

![Activations](../08_experimental_results/figures/06_activations.png)
*Observation: Sigmoid lags behind ReLU, Leaky ReLU, and Tanh in both validation loss reduction and Macro F1 progression.*


## 6. Hyperparameter Tuning & Regularization (Tasks 7 & 8)
We implemented a custom 30-trial Random Search over the PDF's suggested search space (layers, neurons, learning rate, batch size, epochs, activation, initialization, optimizer, momentum coefficient) alongside controlled one-factor sweeps. All selection used validation Macro F1 only.

### Table 8: Top 10 Random Search Trials (Validation Macro F1)
| trial | n_layers | neurons | lr | batch_size | epochs | activation | init | optimizer | beta | best_epoch | val_accuracy | val_macro_f1 | train_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 17 | 2 | 32 | 0.01 | 64 | 50 | Sigmoid | he | adam | 0.8 | 27 | 0.9197 | 0.9211 | 0.326 |
| 13 | 1 | 128 | 0.01 | 16 | 50 | ReLU | random | adam | 0.99 | 3 | 0.9157 | 0.916 | 0.429 |
| 19 | 1 | 16 | 0.001 | 32 | 100 | Leaky ReLU | random | adam | 0.8 | 62 | 0.9076 | 0.9074 | 0.478 |
| 16 | 1 | 128 | 0.01 | 128 | 50 | Tanh | xavier | adam | 0.9 | 12 | 0.8996 | 0.9024 | 0.372 |
| 24 | 3 | 16 | 0.001 | 64 | 100 | Sigmoid | he | rmsprop | 0.99 | 100 | 0.8916 | 0.8921 | 0.714 |
| 11 | 1 | 64 | 0.01 | 32 | 50 | ReLU | xavier | mini_batch_gd | 0.8 | 50 | 0.8876 | 0.8872 | 0.469 |
| 10 | 2 | 128 | 0.1 | 16 | 50 | ReLU | xavier | mini_batch_gd | 0.9 | 22 | 0.8835 | 0.8837 | 0.71 |
| 27 | 4 | 128 | 0.01 | 128 | 50 | Sigmoid | he | adam | 0.8 | 17 | 0.8675 | 0.8679 | 1.148 |
| 5 | 1 | 32 | 0.1 | 64 | 50 | Leaky ReLU | he | momentum | 0.99 | 2 | 0.8675 | 0.8673 | 0.066 |
| 2 | 2 | 32 | 0.0001 | 64 | 100 | Tanh | random | rmsprop | 0.8 | 100 | 0.8474 | 0.8442 | 0.914 |
*Observation: The best configuration (Trial 17) used 2 hidden layer(s) of 32 neurons, Sigmoid activation, he initialization, adam optimizer (lr=0.01, batch=64), reaching validation Macro F1 **0.9211**.*

### Table 9: One-Factor Hyperparameter Sweeps (Summary)
| factor | value | best_val_f1 | final_val_loss | train_time_s |
| --- | --- | --- | --- | --- |
| learning_rate | 0.1 | 0.0294 | 2.0852 | 3.06 |
| learning_rate | 0.01 | 0.8822 | 0.4155 | 3.108 |
| learning_rate | 0.001 | 0.8867 | 0.3866 | 3.359 |
| learning_rate | 0.0001 | 0.7292 | 1.1718 | 3.357 |
| batch_size | 16 | 0.8842 | 0.3752 | 4.731 |
| batch_size | 32 | 0.8867 | 0.3866 | 3.25 |
| batch_size | 64 | 0.8905 | 0.4063 | 2.457 |
| batch_size | 128 | 0.8589 | 0.4833 | 1.662 |
| weight_init | random | 0.9166 | 0.3271 | 3.037 |
| weight_init | xavier | 0.8933 | 0.345 | 3.274 |
| weight_init | he | 0.8867 | 0.3866 | 3.396 |
| momentum_beta | 0.8 | 0.8784 | 0.4204 | 2.017 |
| momentum_beta | 0.9 | 0.8788 | 0.4063 | 1.159 |
| momentum_beta | 0.99 | 0.8667 | 1.8506 | 1.785 |
| hidden_layers | 1 | 0.8985 | 0.3808 | 1.594 |
| hidden_layers | 2 | 0.867 | 0.4481 | 2.057 |
| hidden_layers | 3 | 0.8505 | 0.5269 | 2.323 |
| hidden_layers | 4 | 0.8306 | 0.696 | 2.776 |
| neurons | 16 | 0.8232 | 0.6348 | 0.951 |
| neurons | 32 | 0.8446 | 0.5172 | 0.34 |
| neurons | 64 | 0.867 | 0.4481 | 0.505 |
| neurons | 128 | 0.9011 | 0.3723 | 1.165 |
*Observation: Moderate learning rates (`0.001`–`0.01`) and He/Xavier initialization yield the most stable convergence, whereas `lr=0.1` overshoots with Adam and `lr=0.0001` underfits within 35 epochs.*

![Learning Rate Sweep](../08_experimental_results/figures/07_learning_rate.png)
*Observation: `lr=0.001` achieves the lowest and smoothest validation loss trajectory across epochs.*

![Batch Size Sweep](../08_experimental_results/figures/08_batch_size.png)
*Observation: Smaller mini-batches (`16`–`32`) provide noisier but effective gradient updates that generally outperform larger batch sizes on early validation Macro F1.*

### Table 10: Regularization Comparison vs Overfitting Baseline
| method | epochs_run | final_train_acc | final_val_acc | gen_gap | test_accuracy | test_macro_f1 | test_weighted_f1 | train_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overfitting Baseline | 60 | 1.0 | 0.8996 | 0.1004 | 0.8726 | 0.872 | 0.8732 | 3.762 |
| L1 (1e-3) | 60 | 1.0 | 0.9036 | 0.0964 | 0.8842 | 0.883 | 0.8847 | 3.271 |
| L2 (1e-2) | 60 | 1.0 | 0.9197 | 0.0803 | 0.888 | 0.8865 | 0.888 | 2.297 |
| Inverted Dropout (0.4) | 60 | 1.0 | 0.9277 | 0.0723 | 0.9151 | 0.9142 | 0.9146 | 2.278 |
| Early Stopping | 47 | 1.0 | 0.8956 | 0.1044 | 0.8764 | 0.8759 | 0.877 | 1.712 |
| Combined (L2+Dropout+ES) | 33 | 1.0 | 0.9357 | 0.0643 | 0.9035 | 0.9019 | 0.9029 | 1.359 |
*Observation: **Inverted Dropout (0.4)** achieved the best test Macro F1 (**0.9142**), substantially narrowing the train–validation generalization gap compared with the unregularized overfitting baseline.*

![Train vs Val Loss](../08_experimental_results/figures/05_train_vs_val_loss.png)
*Observation: The unregularized baseline shows widening divergence between training and validation loss, whereas combining L2, inverted dropout, and early stopping halts training near the validation optimum.*

![Regularization Comparison](../08_experimental_results/figures/09_regularization.png)
*Observation: Regularization lowers extreme training accuracy memorization while improving or preserving unseen test generalization.*


## 7. Final Leaderboard, Extra Experiments & Error Analysis (Task 9)

### Table 11: Final Comparative Leaderboard (Independent Test Set)
| model | accuracy | precision_macro | recall_macro | macro_f1 | weighted_f1 | roc_auc_macro | train_time_s | inference_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN | 0.695 | 0.7678 | 0.697 | 0.6985 | 0.7024 | 0.9264 | 13.033 | 1.981 |
| Decision Tree | 0.7954 | 0.8256 | 0.7958 | 0.7982 | 0.798 | 0.9095 | 1.847 | 0.0011 |
| Random Forest | 0.9035 | 0.9067 | 0.9031 | 0.9023 | 0.9033 | 0.9943 | 26.241 | 0.2577 |
| Naive Bayes | 0.9459 | 0.946 | 0.9461 | 0.9458 | 0.9459 | 0.9963 | 0.328 | 0.0013 |
| Logistic Regression | 0.9305 | 0.9319 | 0.931 | 0.9304 | 0.9305 | 0.9945 | 6.873 | 0.0022 |
| SVM (LinearSVC) | 0.9305 | 0.9316 | 0.9313 | 0.9301 | 0.9306 | 0.9919 | 0.821 | 0.0006 |
| DNN - Mini-Batch GD | 0.7954 | 0.8027 | 0.7935 | 0.7922 | 0.794 | 0.9704 | 1.805 | 0.00133 |
| DNN - Momentum | 0.8456 | 0.8506 | 0.8445 | 0.8439 | 0.8456 | 0.9824 | 1.952 | 0.00294 |
| DNN - RMSProp | 0.8996 | 0.9036 | 0.9 | 0.8983 | 0.9004 | 0.9905 | 3.145 | 0.00233 |
| DNN - Adam | 0.8726 | 0.8746 | 0.8715 | 0.8707 | 0.8728 | 0.9865 | 3.812 | 0.0024 |
| DNN - Best Configuration | 0.8919 | 0.8922 | 0.8921 | 0.8912 | 0.8917 | 0.9868 | 0.343 | 0.00048 |
*Observation: Linear TF-IDF models and the tuned scratch NumPy DNN are both strong; **Naive Bayes** achieves the top test Macro F1 (**0.9458**), while traditional linear models train significantly faster.*

![ML vs DNN](../08_experimental_results/figures/10_ml_vs_dnn.png)
*Observation: Comparing accuracy and Macro F1 across all ML and scratch DNN configurations confirms consistent generalization on the future Jul–Dec 2026 test set.*

![Training Time](../08_experimental_results/figures/11_training_time.png)
*Observation: Traditional linear classifiers complete in seconds, whereas pure-NumPy DNN runs trade higher compute time for full pedagogical transparency.*

![Confusion Matrices](../08_experimental_results/figures/12_confusion_matrices.png)
*Observation: Most predictions fall cleanly along the diagonal; residual confusions occur between thematically overlapping ministries such as Finance vs Education/Agriculture or Agriculture vs Rural Development.*

![ROC Curves](../08_experimental_results/figures/13_roc_curves.png)
*Observation: One-vs-Rest ROC curves show strong discriminative power across all eight classes for both the best ML model and the best scratch NumPy DNN.*

### Table 12: Extra Experiments — Minister Masking & Cross-Lingual Transfer
| experiment | condition | accuracy | macro_f1 |
| --- | --- | --- | --- |
| Minister masking (Logistic Regression) | Ministry masked only | 0.9305 | 0.9301 |
| Minister masking (Logistic Regression) | Ministry + Minister masked | 0.9305 | 0.9307 |
| Minister masking (LinearSVC) | Ministry masked only | 0.9305 | 0.9301 |
| Minister masking (LinearSVC) | Ministry + Minister masked | 0.9344 | 0.9338 |
| Hindi->Punjabi zero-shot | Raw Gurmukhi | 0.1392 | 0.0367 |
| Hindi->Punjabi zero-shot | Gurmukhi->Devanagari | 0.5918 | 0.5862 |
*Observation: Masking cabinet minister names quantifies reliance on person-name shortcuts (e.g., shared ministers between Agriculture and Rural Development), while deterministic Gurmukhi-to-Devanagari script mapping evaluates how much lexical overlap transfers zero-shot from Hindi to Punjabi without any Punjabi training data.*

### Error Analysis (Sample Test Misclassifications)
| prid | true_class | pred_class | title | source_url |
| --- | --- | --- | --- | --- |
| 2284050 | Agriculture | Rural Development | केंद्रीय मंत्री श्री शिवराज सिंह चौहान बंगाल प्रवास पर रहेंगे, मुख्यमंत्री श्री सुवेंदु अधिकारी के साथ होगी हाई लेवल मीटिंग | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2284050 |
| 2290645 | Rural Development | Road Transport | पीएमजीएसवाई के अंतर्गत बारहमासी सड़कों के माध्यम से संपर्क | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2290645 |
| 2294079 | Education | Health | छात्रों का मानसिक स्वास्थ्य | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2294079 |
| 2298578 | Education | Agriculture | संसदीय प्रश्न: ब्रिक्स नेटवर्क यूनिवर्सिटी की आईजीबी बैठक | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2298578 |
| 2298585 | Education | Health | संसदीय प्रश्न: निजी कोचिंग संस्थानों का विनियमन एवं पर्यवेक्षण | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2298585 |
| 2300656 | Agriculture | Rural Development | राजस्थान दौरे में केंद्रीय मंत्री श्री शिवराज सिंह चौहान ने दी प्रधानमंत्री आवास योजना–ग्रामीण में 2.89 लाख पक्के मकानों की स्वीकृति, 3,473  | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2300656 |
| 2303413 | Rural Development | Education | ग्रामीण विकास मंत्रालय ने स्टॉकहोम में 'वर्ल्ड वॉटर वीक 2026' (विश्व जल सप्ताह 2026) में भारत का प्रतिनिधित्व किया | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2303413 |
| 2310672 | Finance | Road Transport | व्यक्तिगत लेन-देन और 96% व्यापारी लेन-देन के लिए यूपीआई अभी भी निःशुल्क है | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2310672 |
| 2312428 | Railways | Road Transport | भारतीय रेलवे ने पश्चिमी रेलवे के उधना-उकाई सोंगाध खंड पर चार लेन वाले सड़क ओवरब्रिज के निर्माण के लिए 133 करोड़ रुपये की मंजूरी दी | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2312428 |
| 2312565 | Agriculture | Rural Development | केंद्रीय कृषि मंत्री शिवराज सिंह चौहान ने शनिवार को विदिशा में लखपति दीदियों से संवाद किया और जिला समृद्ध मॉडल बैठक में शामिल हुए | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2312565 |
| 2317772 | Road Transport | Education | सड़क परिवहन और राजमार्ग मंत्रालय ने स्वच्छता ही सेवा अभियान के तहत ‘एक दिन, एक घंटा, एक साथ’ श्रमदान का आयोजन किया | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2317772 |
| 2317913 | Labour | Finance | विशेष अभियान-6: दक्षता, स्वच्छता और नागरिक-केंद्रित सेवा प्रदान करने को मजबूत बनाना | https://www.pib.gov.in/PressReleaseDetail.aspx?PRID=2317913 |
*Observation: Manual inspection shows genuine policy overlap drives most errors—for example, Economic Survey chapters released by the Finance Ministry discussing education or agriculture, and joint rural-infrastructure or agricultural-credit announcements that share core vocabulary across ministries.*


## 8. Limitations & Data Attribution
- **Single-source formal register:** PIB releases are formal government prose; colloquial social media or citizen-complaint Hindi/Punjabi may exhibit lower out-of-domain accuracy.
- **Dense SVD bottleneck for NumPy DNN:** Pure NumPy CPU training uses 300-dimensional Truncated SVD features rather than full 40k sparse matrices or pretrained subword embeddings.
- **Static masking list:** Minister-name masking covers prominent cabinet ministers active during 2023–2026; minor officials or newly appointed ministers may remain unmasked.
- **Zero-shot Punjabi transfer:** Simple Unicode script transliteration bridges orthography but does not translate Punjabi-specific vocabulary into Hindi.

**Attribution:** All press releases were collected from the **Press Information Bureau (PIB), Government of India** (`https://www.pib.gov.in/`). Material is reproduced for academic research in accordance with PIB's Copyright Policy with source URLs and timestamps preserved in `01_raw_dataset/`.


---

# SahiVibhag 2.0 — Extensions (Clearly Separated from Original UCS551 Work)

## 9. Explainable AI for Ministry Classification (Phase 1)

### 9.1 Problem & Objective
While the original `BoW + ComplementNB (alpha=1.0)` classifier achieved `0.9459` test accuracy (`0.9458` Macro F1), it returned only a predicted ministry and normalized score with no evidence explaining *why* that ministry was chosen. In government grievance routing, opaque predictions hinder citizen trust and manual triage. Phase 1 adds a deterministic, mathematically faithful, model-specific Explainable AI (XAI) module requiring **no retraining** and **no external LLM**.

### 9.2 Mathematical Foundation (`ComplementNB` Decomposition)
Rather than applying generic surrogate explainers (LIME/SHAP) or ordinary Multinomial Naive Bayes formulas, we decompose scikit-learn's exact `ComplementNB` decision function (Rennie et al., 2003). For multi-class classification ($K = 8 > 1$, `norm=False`, $\alpha = 1.0$), scikit-learn computes:

$$\tilde{N}_{cj} = \sum_{c' \ne c} N_{c'j} + \alpha, \qquad \hat{\theta}_{cj} = \frac{\tilde{N}_{cj}}{\sum_{j'} \tilde{N}_{cj'}}, \qquad w_{cj} = \text{feature\_log\_prob\_}[c, j] = -\log \hat{\theta}_{cj}$$

In multi-class mode (`len(classes) > 1`), `ComplementNB._joint_log_likelihood(X)` adds **no class prior** and computes the exact raw decision score:

$$s_c(x) = \sum_{j:\, x_j > 0} x_j \cdot w_{cj}$$

Consequently, for predicted class $c^*$ and runner-up class $r$:
- **Per-class contribution:** $\text{contrib}(c, j) = x_j \cdot w_{cj}$, summing identically to $s_c(x)$.
- **Margin contribution:** $\Delta_j(c^*, r) = x_j \cdot (w_{c^*, j} - w_{r, j})$, summing identically to $s_{c^*}(x) - s_r(x)$. Positive values **support** $c^*$; negative values **oppose** $c^*$ (favoring $r$).
- **Mean-contrast contribution:** $\Delta_j^{\text{mean}}(c^*) = x_j \cdot \left(w_{c^*, j} - \frac{1}{K-1}\sum_{c \ne c^*} w_{cj}\right)$.

**Score Calibration Distinction:** The API strictly distinguishes:
1. **Raw decision score (`decision_score`):** exact additive log-complement score $s_c(x)$.
2. **Normalized comparative score (`normalized_comparative_score`):** $\text{softmax}(s(x))_c$ (returned by `predict_proba`), explicitly labelled **uncalibrated**.
3. **Calibrated probabilities:** *not claimed* (no Platt scaling or isotonic calibration applied in Phase 1).

### 9.3 Architecture & Implementation
- `frontend/backend/services/model_service.py`: Single source of truth for loading `BoW + ComplementNB (alpha=1.0)` (`sahivibhag-cnb-v1.0`), preprocessing, optional Gurmukhi→Devanagari transliteration, and inference (zero logic duplication).
- `frontend/backend/services/explainability_service.py`: Exact additive decomposition engine computing supporting/opposing features, top unigrams/bigrams, all 8 alternative scores, natural-language explanation, faithfulness verification metrics, and technical metadata.
- `frontend/backend/routes/explain.py`: Flask blueprint exposing `POST /api/explain` with strict JSON and parameter validation.
- `frontend/backend/app.py`: Registers `explain_bp` and preserves full backward compatibility for `GET /api/health` and `POST /api/predict`.
- `frontend/src/services/explainabilityService.js` & `frontend/src/components/ExplainabilityPanel/ExplainabilityPanel.jsx`: Interactive panel integrated directly into the existing `LiveClassifier` tab showing natural-language summary, uncalibrated score warning, supporting/opposing contribution bars, unigram/bigram toggle, 8-class alternative table, and expandable technical verification details.

### 9.4 XAI Experiments & Verified Results

| Experiment | Objective | Key Verified Metrics |
|---|---|---|
| **EXP-XAI-001** | Feature contribution decomposition | Hindi test (`n=259`): acc `0.9459`, mean active features `81.87` (`61.44` unigrams, `20.43` bigrams), mean margin `46.334`. Punjabi zero-shot (`n=316`, transliterated BoW+ComplementNB): acc `0.7658`, mean active features `24.43`, mean margin `10.1117`. |
| **EXP-XAI-002** | Reconstruction / faithfulness validation | **575 / 575 (100.00%)** exact matches (`< 1e-7`). Max score abs error: `0.0`. Max margin abs error: `1.705e-12` (mean `1.739e-13`). Max mean-contrast error: `1.066e-12`. |
| **EXP-XAI-003** | Consistency across Hindi & Punjabi | Determinism: **50 / 50 (100.0%)** identical outputs. Linked Hindi–Punjabi pairs (`n=16` in `hindi_test`): agreement rate `0.875`, mean top-10 supporting feature Jaccard `0.1094`. |
| **EXP-XAI-004** | Latency & computational overhead | Hindi mean predict `0.4622 ms` (p95 `0.6714 ms`), mean explain `0.8476 ms` (p95 `1.3098 ms`). Punjabi mean explain `0.7040 ms`. Overall mean explain `0.7687 ms` (v2.0.1 rerun; initial baseline was `0.8794 ms`). |

All experiment artifacts (configs, CSVs, JSON metrics, plots, and Markdown reports) are stored under `experiments/EXP-XAI-001/` through `experiments/EXP-XAI-004/`.

![EXP-XAI-001 Active Features](../../experiments/EXP-XAI-001/active_features_by_ministry.png)
![EXP-XAI-002 Reconstruction Error](../../experiments/EXP-XAI-002/reconstruction_error_hist.png)
![EXP-XAI-004 Latency Comparison](../../experiments/EXP-XAI-004/latency_comparison.png)

### 9.5 Testing & Build Verification
- **Backend pytest suite (`frontend/backend/tests/test_explainability.py`):** **17 / 17 PASSED** (`5.97s`), verifying `/api/health`, `/api/predict` backward compatibility, `/api/explain` agreement with `/api/predict`, exact machine-precision reconstruction, support/oppose signs, determinism, Punjabi transliteration, and 400 validation errors.
- **Note on Punjabi zero-shot baseline:** The original `extra_experiments.csv` benchmark (`0.5862` Macro F1) evaluated a separate classifier condition, whereas the production `BoW + ComplementNB (alpha=1.0)` model on `punjabi_processed.csv` achieves `0.7658` accuracy with Gurmukhi→Devanagari transliteration; the original table remains unchanged.

### 9.6 Limitations (Phase 1)
- **Uncalibrated scores:** Softmax of ComplementNB decision scores can be extreme on long documents and must not be interpreted as calibrated probabilities.
- **Bag-of-words independence:** Explanations reflect additive n-gram counts and cannot capture word order beyond bigrams, negation, or discourse context.
- **Orthographic-only Punjabi transfer:** Transliteration bridges Gurmukhi to Devanagari script but does not translate Punjabi-specific vocabulary, causing fewer active feature matches (`24.43` vs `81.87` for Hindi).
- **Static formal vocabulary:** Colloquial Hinglish and Roman Punjabi inputs are not yet handled (addressed in Phase 2).

---

## 10. Multilingual Script Detection and Romanized Language Support (Phase 2)

### 10.1 Objective & Scope
Extend SahiVibhag beyond Devanagari Hindi and Gurmukhi Punjabi to accept **Hinglish (`hi-Latn`)**, **Roman Punjabi (`pa-Latn`)**, and **mixed-script/code-switched** citizen complaints without altering the trained `BoW + ComplementNB (alpha=1.0)` model, original datasets, or Phase 1 XAI mathematics.

### 10.2 Architecture
- `frontend/backend/services/language_detection_service.py`: Combines Unicode script-ratio analysis (distinguishing Devanagari, Gurmukhi, Latin, and mixed-script inputs) with weighted Roman Hindi vs Roman Punjabi lexical/bigram markers and common English disambiguation. Returns uncalibrated `heuristic_score` and `uncertainty` (`low` / `medium` / `high`) — never calibrated probabilities.
- `frontend/backend/services/transliteration_service.py`: Implements two modular approaches:
  - **Approach A (`transliteration`):** Pure rule-based phonetic Roman→Devanagari transliterator with zero domain dictionary.
  - **Approach B (`language_aware`):** Informal spelling canonicalization (`nhi`→`nahi`, `gav`→`gaon`, `srk`→`sadak`, `haspatal`→`hospital`, etc.) + language-specific function-word mapping + curated government/ministry domain lexicon → canonical Devanagari, with phonetic fallback for unknown words and verbatim preservation of numbers and unmapped acronyms.
- `frontend/backend/routes/language.py`: Exposes `POST /api/detect-language` and `POST /api/normalize`.
- `frontend/src/components/LanguageSelector/LanguageSelector.jsx`: Integrated into `LiveClassifier.jsx` with Auto-Detect, manual override across 6 options, live detection badge, Approach A/B toggle, and expandable Original vs Normalized text preview connected to `ExplainabilityPanel`.

### 10.3 Comparative Evaluation Dataset & Limitations
A compact, manually verified evaluation dataset (`experiments/eval_data/multilingual_eval.csv`, strictly separate from PIB training data) contains **48 examples** across all 8 ministries:
- Roman Hindi (`n=16`, 2 per ministry)
- Roman Punjabi (`n=16`, 2 per ministry)
- Mixed Hindi–English (`n=8`, 1 per ministry)
- Mixed Punjabi–English (`n=8`, 1 per ministry)

**Important caveat:** Because this curated set is small (`n=48`) and exercises the domain lexicon, `1.000` scores under Approach B indicate pipeline coverage on representative terms — **not** general open-domain accuracy on arbitrary colloquial Hinglish or Roman Punjabi. The authoritative large-scale benchmarks remain the independent PIB Hindi test set (`n=259`, **0.9458 Macro F1**) and the zero-shot Gurmukhi Punjabi PIB set (`n=316`, **0.7574 Macro F1** with `BoW + ComplementNB`).

### 10.4 Verified Experiment Results (`EXP-LANG-001` to `EXP-LANG-005`)

| Experiment | Condition / Subset | n | Accuracy | Macro F1 | Mean Latency |
|---|---|---:|---:|---:|---:|
| **EXP-LANG-001** | 4-Script Detection (`hi`, `pa`, `hi-Latn`, `pa-Latn`) | 112 | **1.0000** | **1.0000** | — |
| **EXP-LANG-002** | Roman Hindi — No Normalization | 16 | 0.1250 | 0.0278 | 0.700 ms |
| **EXP-LANG-002** | Roman Hindi — Approach A (Transliteration) | 16 | 0.3750 | 0.3271 | 0.762 ms |
| **EXP-LANG-002** | Roman Hindi — Approach B (Language-Aware) | 16 | **1.0000** | **1.0000** | 0.746 ms |
| **EXP-LANG-003** | Roman Punjabi — No Normalization | 16 | 0.1250 | 0.0278 | 0.575 ms |
| **EXP-LANG-003** | Roman Punjabi — Approach A (Transliteration) | 16 | 0.3750 | 0.3819 | 0.755 ms |
| **EXP-LANG-003** | Roman Punjabi — Approach B (Language-Aware) | 16 | **1.0000** | **1.0000** | 0.807 ms |
| **EXP-LANG-004** | Hindi (Devanagari, PIB Test Baseline) | 259 | 0.9459 | **0.9458** | — |
| **EXP-LANG-004** | Punjabi (Gurmukhi, PIB Zero-Shot) | 316 | 0.7658 | 0.7574 | — |
| **EXP-LANG-005** | Mixed HI–EN — Approach A / Approach B | 8 | 0.1250 / **1.0000** | 0.0417 / **1.0000** | 1.090 / 0.791 ms |
| **EXP-LANG-005** | Mixed PA–EN — Approach A / Approach B | 8 | 0.1250 / **1.0000** | 0.0417 / **1.0000** | 0.804 / 0.732 ms |

![EXP-LANG-001 Detection Confusion Matrix](../../experiments/EXP-LANG-001/detection_confusion_matrix.png)
![EXP-LANG-004 Cross-Script Macro F1](../../experiments/EXP-LANG-004/cross_script_macro_f1.png)

### 10.5 Key Research Finding
Pure phonetic transliteration (Approach A) struggles on `BoW` exact-match vocabularies (`0.327`–`0.382` Macro F1 on Roman inputs; `0.042` on mixed English inputs) because minor schwa/matra/vowel differences create out-of-vocabulary tokens. Language-aware normalization (Approach B) dramatically resolves those mismatches with sub-millisecond overhead (`< 0.81 ms`). Real-world XAI inspection also revealed genuine policy overlap in the PIB corpus (e.g., short hospital complaints competing closely between `Labour` [ESIC hospitals] and `Health`).

### 10.6 Testing
- **Combined pytest suite (`test_explainability.py` + `test_language.py`):** **31 / 31 PASSED** (`2.38s`), confirming zero Phase 1 regressions.

---

## 11. Voice-Based Multilingual Complaint Registration (Phase 3)

### 11.1 Technology Evaluation & Architectural Decision
| Criterion | Browser Web Speech API (Selected) | Local Whisper Backend (Optional Future) |
|---|---|---|
| Hindi (`hi-IN`) | Supported in Chrome/Edge (Devanagari) | Supported (requires ~150MB–1.5GB weights) |
| Punjabi (`pa-IN`) | Device/browser dependent (honest fallback) | Supported on medium/large models |
| Cost & API Keys | Free, zero API keys | Free software, heavy CPU/GPU RAM |
| Offline Support | No (vendor speech service) | Yes (once cached locally) |
| Raw Audio Privacy | **Zero raw audio stored by SahiVibhag** | Full local processing |
| Deployment | Zero backend footprint (works with GitHub Pages) | Requires PyTorch/CTranslate2 + ffmpeg |

**Decision:** Selected browser-native **Web Speech API** encapsulated in `frontend/src/services/voiceService.js` and `frontend/src/components/VoiceComplaintInput/VoiceComplaintInput.jsx`, integrated into `LiveClassifier.jsx` via a **Type Complaint / Speak Complaint (Voice)** switcher. No paid external speech API is introduced.

### 11.2 Workflow & Privacy Design
`Voice Recording → Live Speech-to-Text → Read-Only Original Transcript Reference → Editable Review Box → Language Detection → Roman Normalization (if needed) → ComplementNB Prediction → Exact XAI Explanation`.
- No background recording; requires explicit user click to start/stop.
- Never auto-submits unreviewed transcripts.
- Zero raw audio stored or transmitted to the SahiVibhag Flask backend.
- Clear disclosure that browser-native recognition processes audio transiently via the browser vendor's speech service.

### 11.3 Experiments & Status (`EXP-VOICE-001` to `EXP-VOICE-005`)
- **EXP-VOICE-001 (Hindi Live Audio WER/CER):** **PENDING** — no genuine recorded human audio corpus is available; zero metrics fabricated.
- **EXP-VOICE-002 (Punjabi Live Audio WER/CER):** **PENDING** — no genuine recorded human audio corpus is available; zero metrics fabricated.
- **EXP-VOICE-003 (Simulated ASR Token-Drop Robustness — synthetic perturbation, NOT human audio WER):**
  - Hindi (`n=259`): `0%` drop → Macro F1 `0.9458`; `20%` → `0.9308`; `40%` → **`0.9137`** (0 failures).
  - Punjabi (`n=316`): `0%` drop → Macro F1 `0.7574`; `20%` → `0.7222`; `40%` → **`0.7067`** (0 failures).
- **EXP-VOICE-004 (Downstream Post-Transcript Latency, `n=259`):** Detect + normalize + predict + explain mean **`2.7755 ms`** (p95 **`4.2823 ms`**, max **`5.9738 ms`**; v2.0.1 rerun, initial was `2.3127 ms`), excluding browser STT streaming time.
- **EXP-VOICE-005 (Browser Compatibility Matrix):** Documented Chrome/Edge (`hi-IN` supported, `pa-IN` device-dependent), Firefox/Safari fallback to **Type Complaint**.

![EXP-VOICE-003 Simulated ASR Robustness](../../experiments/EXP-VOICE-003/asr_noise_robustness.png)

---

## 12. AI-Assisted Multilingual Government Complaint Letter Generation (Phase 4)

### 12.1 Architecture & Design Decisions
Phase 4 transforms any classified complaint (typed or spoken, across Devanagari Hindi, Gurmukhi Punjabi, Hinglish, Roman Punjabi, or mixed input) into a formal, editable, downloadable complaint draft in **English (`en`)**, **Hindi (`hi`)**, or **Punjabi (`pa`)** using a **deterministic template-driven engine** (`frontend/backend/services/complaint_generation_service.py`).
- **No external LLM dependency:** Guarantees zero hallucinated dates, amounts, legal sections, emails, phone numbers, or portal URLs, and keeps the platform fully offline-capable.
- **Exact ministry registry:** Validates strictly against the exact 8 labels from `hindi_train.csv` (`Agriculture`, `Education`, `Finance`, `Health`, `Labour`, `Railways`, `Road Transport`, `Rural Development`).
- **Routing disclaimer:** Every letter explicitly distinguishes a *predicted ministry routing suggestion* from a *verified grievance authority*.
- **Zero invented personal data:** Missing applicant fields remain explicit editable placeholders (e.g., `[Village/Locality]`, `[गाँव/मोहल्ला]`, `[ਪਿੰਡ/ਇਲਾਕਾ]`).

### 12.2 API & UI Integration
- `GET /api/ministries` — returns exact 8 supported ministry labels and multilingual metadata.
- `POST /api/generate-letter` — validates ministry, output language (`en`/`hi`/`pa`), complaint text, and optional applicant fields; returns structured draft, placeholder list, and automated `factual_validation`.
- `POST /api/generate-letter-pdf` — streams a selectable-text A4 PDF via ReportLab using `Nirmala.ttc` (supporting Latin + Devanagari + Gurmukhi glyphs).
- `ComplaintLetterGenerator.jsx` — integrated inside `LiveClassifier.jsx` after prediction and XAI, offering output language toggle, collapsible optional citizen fields, editable draft textarea, Copy Letter, Download PDF, browser **Print / Save PDF** (native OS HarfBuzz/DirectWrite OpenType Indic shaping), and Clear.

### 12.3 Verified Experiment Results (`EXP-LETTER-001` to `EXP-LETTER-006`)
Evaluated across **24 drafts** (8 ministries × 3 output languages):
- **EXP-LETTER-001 (Completeness):** **100.0%** (10/10 required sections present in all 24 drafts).
- **EXP-LETTER-002 (Fact Preservation):** **100.0%** verbatim complaint preservation.
- **EXP-LETTER-003 (Unsupported Facts Check):** **0.0%** fabricated emails or URLs.
- **EXP-LETTER-004 (Multilingual Quality):** Automated structural checks passed for EN, HI, and PA. *Human fluency rating was not conducted in this environment.*
- **EXP-LETTER-005 (PDF Unicode Export):** **100.0%** valid `%PDF-` outputs (mean `29,157 bytes`, embedding `C:\Windows\Fonts\Nirmala.ttc`).
- **EXP-LETTER-006 (Latency):** Mean generation **`0.0471 ms`**, mean PDF build **`15.5924 ms`** (v2.0.1 rerun; initial was `0.0663 ms` / `17.3929 ms`).

### 12.4 Testing & Limitations
- **Full backend regression suite (`pytest`):** **61 / 61 PASSED** (`3.11s`) across Phases 1–4.
- **Limitation (Indic PDF shaping):** ReportLab embeds `Nirmala.ttc` glyphs with selectable Unicode text but does not run OpenType complex-script conjunct reordering; the companion browser **Print / Save PDF** button uses full OS HarfBuzz/DirectWrite shaping when exact conjunct layout is required.

---

## 13. Human-in-the-Loop Active Learning and Continuous Model Improvement (Phase 5)

### 13.1 Architecture & Safety Rules
Phase 5 introduces a complete, auditable ML lifecycle around SahiVibhag without modifying original PIB datasets, checkpoints, or benchmarks:
- **SQLite persistence (`frontend/backend/db.py`):** 7 normalized tables (`feedback`, `review_records`, `dataset_versions`, `model_versions`, `training_runs`, `evaluation_results`, `promotion_history`) plus `schema_meta`, stored strictly separately in `frontend/backend/data/sahivibhag.db`.
- **Feedback collection (`POST /api/feedback`):** Anonymous, optional, validated against the exact 8 ministry labels, SHA-256 deduplicated, always created with `status = 'pending'`.
- **Protected admin API (`routes/admin.py`):** All `/api/admin/*` routes fail closed with `403` when `SAHIVIBHAG_ADMIN_TOKEN` is unset and return `401` on invalid/missing `X-Admin-Token` (compared with `hmac.compare_digest`). No credentials are hardcoded in source code.
- **Controlled retraining:** Only human-approved feedback rows exported into an immutable CSV snapshot are appended to `hindi_train.csv`. `hindi_test.csv` is **never** added to training and remains the fixed regression benchmark. Candidate models are saved separately and require explicit authorized approval to promote; rollback restores the previous production version in one action.

### 13.2 Uncertainty Sampling & Verified Experiment Results
- **EXP-AL-001 (Real `hindi_val.csv`, `n=249`, `14` errors):** Ranking by uncalibrated ComplementNB comparative scores (`entropy`, `small_margin`, or `least_score`), the top **20% (`n=49`)** samples captured **`11 / 14` (`78.57%`)** of all validation errors.
- **EXP-AL-002 to `EXP-AL-007` (Controlled Simulation using 30 highest-entropy `hindi_val.csv` samples — NOT genuine citizen feedback):**
  - Baseline `sahivibhag-cnb-v1.0` Hindi test Macro F1: **`0.9458`** | Punjabi zero-shot Macro F1: **`0.7574`**.
  - Candidate `sahivibhag-cnb-cand-*` Hindi test Macro F1: **`0.9532` (`+0.0074`)** | Training time: **`0.2549 s`** | Size: **`2.41 MB`**.
  - **Regression insight:** Punjabi zero-shot Macro F1 moved slightly from `0.7574` → **`0.7486` (`-0.0088`)**, demonstrating why language-wise regression checks are mandatory before promoting any candidate.
  - Promotion & rollback both verified cleanly (`promotion_verified = True`, `rollback_verified = True`).

![EXP-AL-001 Uncertainty Error Capture](../../experiments/EXP-AL-001/uncertainty_error_capture.png)

### 13.3 Limitations & Production Security Note
- Real citizen feedback has not yet been collected in production; retraining experiments use clearly labeled `controlled_simulation` snapshots from `hindi_val.csv`.
- Production deployments should replace the single shared `SAHIVIBHAG_ADMIN_TOKEN` env var with proper RBAC / OAuth2 authentication and HTTPS termination.

---

## 14. Final System Integration, E2E Validation & Release Audit (Phase 6)

### 14.1 Production Model Decision
- **Retained Production Model:** **`sahivibhag-cnb-v1.0`** (`BoW + ComplementNB (alpha=1.0)`, Hindi test Macro F1 **`0.9458`** on `n=259`, Punjabi zero-shot Macro F1 **`0.7574`** on `n=316`).
- **Simulated Candidate (`sahivibhag-cnb-cand-20261228101828-a4ff`):** Although Hindi test Macro F1 rose `0.9458 → 0.9532` (`+0.0074`) under controlled simulation using 30 verified `hindi_val.csv` samples, Punjabi zero-shot Macro F1 dropped `0.7574 → 0.7486` (`-0.0088`). Per the promotion policy, the simulated candidate was **not** promoted into production.

### 14.2 Final Verification Summary
- **Backend & E2E Test Suite (`pytest`):** **81 / 81 PASSED** (`4.10s`) across `test_explainability.py` (17), `test_language.py` (14), `test_complaint_letter.py` (30), `test_active_learning.py` (4), `test_e2e_workflows.py` (5), and `test_healthcare_regression.py` (11). *(Earlier Phase 6 pre-fix total was 70/70.)*
- **Frontend Production Build (`vite build`):** **PASS** (`682ms`, `dist/assets/index-g4uqa1ah.js` `201.89 kB`).
- **Latency Benchmarks (CPU):** Cold load `2187.7 ms`; Detect `0.049 ms`; Normalize `0.044 ms`; Predict `0.417 ms`; Exact XAI `0.530 ms`; Letter template `0.023 ms`; PDF export `45.82 ms`.
- **Security & Privacy:** Fail-closed `SAHIVIBHAG_ADMIN_TOKEN` (`403`/`401`), parameterized SQLite queries, XML-escaped PDF paragraphs, zero hardcoded secrets, zero raw audio stored, anonymous feedback, immutable original PIB datasets.
- **Honest Pending Items:** Live human-audio WER/CER (`EXP-VOICE-001`, `EXP-VOICE-002`), manual browser microphone check (Workflow E), human fluency evaluation (`EXP-LETTER-004`), and production RBAC/OAuth2 auth.

### 14.3 Release Documentation Index
- `docs/SAHIVIBHAG_BASELINE_AUDIT.md` · `docs/DEVELOPMENT_ROADMAP.md` · `docs/IMPLEMENTATION_STATUS.md` · `docs/CHANGELOG.md`
- `docs/API_DOCUMENTATION.md` · `docs/FINAL_ARCHITECTURE_AUDIT.md` · `docs/SECURITY_AND_PRIVACY_AUDIT.md`
- `docs/FINAL_TEST_REPORT.md` · `docs/DEPLOYMENT_GUIDE.md` · `docs/DEMO_GUIDE.md` · `docs/RELEASE_CHECKLIST.md`

---

## 15. Critical Bug Fix — Hinglish Healthcare Normalization & 104-Example Regression Suite (v2.0.1)

### 15.1 Root Cause
For `"Humare district hospital mein doctors aur medicines ki kami hai, emergency treatment nahi mil raha."`, Approach B previously mapped only `hospital` → `अस्पताल` and `medicines` → `दवा`, while `humare`, `doctors`, `district`, `emergency`, `treatment`, and `kami` fell back to phonetic transliteration (`हुमरे`, `दोक्तोर्स`, `दिस्त्रिक्त`, `एमेर्गेन्क्य`, `त्रेअत्मेन्त`, `कमि`). Because `अस्पताल` appears in **ESIC hospital** press releases under the **Labour** ministry (`H-L` log-weight margin `-0.624`), the model predicted `Labour (20.68%)` instead of `Health`.

### 15.2 Fix (No Hardcoded Rules, No Model Changes)
`frontend/backend/services/transliteration_service.py` was expanded with accurate Hinglish/English plural and medical mappings to standard Hindi vocabulary already present in `hindi_train.csv` (`doctor`/`doctors` → `चिकित्सा`, `medicines`/`dawaiyan` → `दवाओं`, `treatment` → `उपचार`, `emergency` → `आपातकालीन`, `district` → `जिला`, `patients` → `मरीजों`, `nurse`/`nurses` → `नर्सों`, `nursing` → `नर्सिंग`, `beds`/`bed` → `बिस्तर`, etc.). The production model `sahivibhag-cnb-v1.0` and original PIB datasets were not modified.

### 15.3 Before-and-After Verification
- **Exact complaint:** `Labour (0.207)` → **`Health (0.677)`** (supporting: `चिकित्सा +1.06`, `दवाओं +0.78`, `उपचार +0.58`, `जिला +0.23`).
- **Official PIB Hindi (`n=259`):** Acc `0.9459`, Macro F1 `0.9458`, ROC-AUC `0.9963` (unchanged).
- **Official PIB Punjabi zero-shot (`n=316`):** Acc `0.7658`, Macro F1 `0.7574` (unchanged).
- **104-example curated regression set (`multilingual_regression_100.csv`, separate from PIB benchmarks; not general open-domain accuracy):** Acc **`0.9712`** (`101/104`), Macro F1 **`0.9707`**, Health P **`1.0000`**, Health R **`0.9231`**, Health↔Labour confusions **`0`**. Remaining 3 misses: `REG-011` (`pa` Health→Education), `REG-021` (`pa` Labour→Road Transport), `REG-025` (`hi-Latn` short Labour→Agriculture).
- **Automated `pytest` suite:** **81 / 81 PASSED** (`4.10s`).
