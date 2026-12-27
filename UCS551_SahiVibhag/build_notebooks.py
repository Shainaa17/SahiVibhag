from pathlib import Path
import nbformat as nbf

ROOT = Path("UCS551_SahiVibhag")


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(src):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def make_preprocessing_nb():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# UCS551 SahiVibhag — Preprocessing, EDA & Feature Exploration\nThis notebook loads the raw PIB Hindi and Punjabi press releases, applies Unicode NFC normalization, HTML/dateline/signature/ministry-name stripping, custom Indic-safe tokenization, deduplication, cross-split translation leakage removal, and temporal splitting (`2023-2025` train, `Jan-Jun 2026` val, `Jul-Dec 2026` test)."),
        code("""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display, Image

ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT / "04_preprocessing_notebook"))
from text_utils import clean_text, indic_tokenize, detect_language, gurmukhi_to_devanagari

PROC = ROOT / "02_processed_dataset"
TABLES = ROOT / "08_experimental_results" / "tables"
FIGS = ROOT / "08_experimental_results" / "figures"
"""),
        code("""
clean_df = pd.read_csv(TABLES / "cleaning_summary.csv")
dist_df = pd.read_csv(TABLES / "dataset_summary.csv")
display(clean_df)
display(dist_df)
"""),
        code("""
hi_df = pd.read_csv(PROC / "hindi_processed.csv")
print("Hindi shape:", hi_df.shape)
print("Splits:\\n", hi_df["split"].value_counts())
print("Detected langs:\\n", hi_df["detected_lang"].value_counts())
sample_row = hi_df.iloc[0]
print("\\nSample cleaned text:", sample_row["text"][:220])
print("Indic tokens (first 20):", indic_tokenize(sample_row["text"])[:20])
"""),
        code("""
pa_path = PROC / "punjabi_processed.csv"
if pa_path.exists():
    pa_df = pd.read_csv(pa_path)
    print("Punjabi shape:", pa_df.shape)
    print("Punjabi classes:\\n", pa_df["ministry"].value_counts())
    s_pa = pa_df.iloc[0]["text"][:160]
    print("\\nGurmukhi:", s_pa)
    print("Mapped Devanagari:", gurmukhi_to_devanagari(s_pa))
"""),
        code("""
print("Missing values in Hindi processed:")
print(hi_df[["title", "text", "ministry", "split"]].isna().sum())
display(Image(filename=str(FIGS / "02_class_distribution.png")))
display(Image(filename=str(FIGS / "03_text_lengths.png")))
"""),
        code("""
feat_df = pd.read_csv(TABLES / "feature_comparison.csv")
sel_df = pd.read_csv(TABLES / "selection_comparison.csv")
display(feat_df)
display(sel_df)
"""),
    ]
    out = ROOT / "04_preprocessing_notebook" / "01_preprocessing_eda.ipynb"
    nbf.write(nb, out)
    return out


def make_ml_nb():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# UCS551 SahiVibhag — Traditional ML Models & Extra Experiments\nCompares BoW, word TF-IDF, character TF-IDF, and combined word+char TF-IDF; feature selection/reduction (None, Chi-square, Mutual Information, Truncated SVD); six tuned ML classifiers (KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, LinearSVC) with 5-fold Stratified CV on training data only; minister-name masking ablation; and zero-shot Hindi→Punjabi transfer."),
        code("""
from pathlib import Path
import pandas as pd
from IPython.display import display, Image

ROOT = Path("..").resolve()
TABLES = ROOT / "08_experimental_results" / "tables"
FIGS = ROOT / "08_experimental_results" / "figures"
"""),
        code("""
display(pd.read_csv(TABLES / "feature_comparison.csv"))
display(pd.read_csv(TABLES / "selection_comparison.csv"))
"""),
        code("""
ml_df = pd.read_csv(TABLES / "ml_models_results.csv")
display(ml_df)
"""),
        code("""
extra_df = pd.read_csv(TABLES / "extra_experiments.csv")
display(extra_df)
"""),
        code("""
err_df = pd.read_csv(TABLES / "error_analysis_ml.csv")
print("Sample misclassified test releases:", len(err_df))
display(err_df.head(15))
"""),
        code("""
display(Image(filename=str(FIGS / "12_confusion_matrices.png")))
display(Image(filename=str(FIGS / "13_roc_curves.png")))
"""),
    ]
    out = ROOT / "05_ml_notebook" / "02_ml_models.ipynb"
    nbf.write(nb, out)
    return out


def make_dnn_nb():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# UCS551 SahiVibhag — Deep Neural Network from Scratch (NumPy Only)\nComplete pure-NumPy implementation of a configurable fully-connected DNN: Random/Xavier/He weight initialization, Sigmoid/Tanh/ReLU/Leaky ReLU activations, Softmax output, Categorical Cross-Entropy loss, manual backpropagation, mini-batch training, L1/L2 regularization, inverted dropout, early stopping, class weights, and numerical gradient checking. Uses the 6 scratch optimizers in `07_optimization_module`."),
        code("""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, Image

ROOT = Path("..").resolve()
sys.path.insert(0, str(ROOT))
from _opt_import_helper import get_optimizer_fn

RES = ROOT / "08_experimental_results"
TABLES = RES / "tables"
FIGS = RES / "figures"
"""),
        code("""
def relu(z):
    return np.maximum(0.0, z)

def d_relu(z):
    return (z > 0.0).astype(np.float64)

def leaky_relu(z, alpha=0.01):
    return np.where(z > 0.0, z, alpha * z)

def d_leaky_relu(z, alpha=0.01):
    return np.where(z > 0.0, 1.0, alpha)

def sigmoid(z):
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))

def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def tanh_fn(z):
    return np.tanh(z)

def d_tanh_fn(z):
    t = np.tanh(z)
    return 1.0 - t * t

def softmax(z):
    zs = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(zs)
    return e / np.sum(e, axis=1, keepdims=True)

def get_activation(name):
    k = name.strip().lower().replace(" ", "_")
    if k == "relu":
        return relu, d_relu
    if k in ("leaky_relu", "leakyrelu"):
        return leaky_relu, d_leaky_relu
    if k == "sigmoid":
        return sigmoid, d_sigmoid
    if k == "tanh":
        return tanh_fn, d_tanh_fn
    raise ValueError(f"Unknown activation: {name}")

class ScratchDNN:
    def __init__(self, layer_sizes, activation="relu", init="he", l1_lambda=0.0, l2_lambda=0.0, dropout_rate=0.0, seed=42):
        self.layer_sizes = list(layer_sizes)
        self.n_layers = len(self.layer_sizes) - 1
        self.activation_name = activation
        self.act, self.d_act = get_activation(activation)
        self.init_name = init
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(dropout_rate)
        self.rng = np.random.default_rng(seed)
        self.params = {}
        self._init_weights(init)

    def _init_weights(self, init):
        k = init.strip().lower()
        for i in range(self.n_layers):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            if k == "he":
                scale = np.sqrt(2.0 / fan_in)
            elif k == "xavier":
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            elif k == "random":
                scale = 0.05
            else:
                raise ValueError(f"Unknown init: {init}")
            self.params[f"W{i}"] = self.rng.normal(0.0, scale, size=(fan_in, fan_out))
            self.params[f"b{i}"] = np.zeros((1, fan_out), dtype=np.float64)

    def get_params_copy(self):
        return {k: v.copy() for k, v in self.params.items()}

    def set_params(self, params):
        self.params = {k: v.copy() for k, v in params.items()}

    def forward(self, X, training=False):
        cache = {"A0": X}
        A = X
        for i in range(self.n_layers - 1):
            Z = A @ self.params[f"W{i}"] + self.params[f"b{i}"]
            A = self.act(Z)
            cache[f"Z{i}"] = Z
            if training and self.dropout_rate > 0.0:
                keep = 1.0 - self.dropout_rate
                mask = (self.rng.random(A.shape) < keep).astype(np.float64) / keep
                A = A * mask
                cache[f"M{i}"] = mask
            cache[f"A{i + 1}"] = A
        ZL = A @ self.params[f"W{self.n_layers - 1}"] + self.params[f"b{self.n_layers - 1}"]
        probs = softmax(ZL)
        cache[f"Z{self.n_layers - 1}"] = ZL
        cache[f"A{self.n_layers}"] = probs
        return probs, cache

    def compute_loss(self, probs, y_onehot, sample_weights=None):
        m = y_onehot.shape[0]
        p = np.clip(probs, 1e-12, 1.0 - 1e-12)
        ce_vec = -np.sum(y_onehot * np.log(p), axis=1)
        data_loss = float(np.sum(ce_vec * sample_weights) / (np.sum(sample_weights) + 1e-12)) if sample_weights is not None else float(np.mean(ce_vec))
        reg = 0.0
        if self.l1_lambda > 0.0:
            for i in range(self.n_layers):
                reg += self.l1_lambda * np.sum(np.abs(self.params[f"W{i}"])) / m
        if self.l2_lambda > 0.0:
            for i in range(self.n_layers):
                reg += 0.5 * self.l2_lambda * np.sum(self.params[f"W{i}"] ** 2) / m
        return data_loss + float(reg)

    def backward(self, cache, y_onehot, sample_weights=None):
        m = y_onehot.shape[0]
        grads = {}
        probs = cache[f"A{self.n_layers}"]
        dZ = ((probs - y_onehot) * sample_weights[:, None] / (np.sum(sample_weights) + 1e-12)) if sample_weights is not None else ((probs - y_onehot) / m)
        for i in range(self.n_layers - 1, -1, -1):
            A_prev = cache[f"A{i}"]
            dW = A_prev.T @ dZ
            if self.l1_lambda > 0.0:
                dW += (self.l1_lambda / m) * np.sign(self.params[f"W{i}"])
            if self.l2_lambda > 0.0:
                dW += (self.l2_lambda / m) * self.params[f"W{i}"]
            db = np.sum(dZ, axis=0, keepdims=True)
            grads[f"W{i}"] = dW
            grads[f"b{i}"] = db
            if i > 0:
                dA = dZ @ self.params[f"W{i}"].T
                if f"M{i - 1}" in cache:
                    dA = dA * cache[f"M{i - 1}"]
                dZ = dA * self.d_act(cache[f"Z{i - 1}"])
        return grads

    def predict_proba(self, X):
        probs, _ = self.forward(X, training=False)
        return probs

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def fit(self, X_train, y_train, X_val, y_val, optimizer, epochs=40, batch_size=32, early_stopping=False, patience=8, class_weights=None, seed=42):
        n_classes = self.layer_sizes[-1]
        y_tr_oh = np.eye(n_classes, dtype=np.float64)[y_train]
        y_va_oh = np.eye(n_classes, dtype=np.float64)[y_val]
        sw_all = np.array([class_weights[y] for y in y_train], dtype=np.float64) if class_weights is not None else None
        n = X_train.shape[0]
        rng = np.random.default_rng(seed)
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_loss = float("inf")
        best_params = self.get_params_copy()
        no_imp = 0
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            Xs, ys = X_train[perm], y_tr_oh[perm]
            sws = sw_all[perm] if sw_all is not None else None
            bs = n if batch_size is None or batch_size >= n else max(1, int(batch_size))
            for start in range(0, n, bs):
                end = min(start + bs, n)
                probs, cache = self.forward(Xs[start:end], training=True)
                grads = self.backward(cache, ys[start:end], sample_weights=(sws[start:end] if sws is not None else None))
                optimizer.step(self.params, grads)
            tr_p, _ = self.forward(X_train, training=False)
            va_p, _ = self.forward(X_val, training=False)
            tr_l = self.compute_loss(tr_p, y_tr_oh, sample_weights=sw_all)
            va_l = self.compute_loss(va_p, y_va_oh)
            history["train_loss"].append(tr_l)
            history["val_loss"].append(va_l)
            history["train_acc"].append(float(np.mean(np.argmax(tr_p, axis=1) == y_train)))
            history["val_acc"].append(float(np.mean(np.argmax(va_p, axis=1) == y_val)))
            if va_l < best_val_loss - 1e-5:
                best_val_loss = va_l
                best_params = self.get_params_copy()
                no_imp = 0
            else:
                no_imp += 1
                if early_stopping and no_imp >= patience:
                    break
        if early_stopping:
            self.set_params(best_params)
        return history, time.perf_counter() - t0
"""),
        code("""
rng = np.random.default_rng(123)
Xg = rng.normal(0.0, 1.0, size=(5, 6))
yg = np.array([0, 2, 1, 2, 0])
yg_oh = np.eye(3)[yg]
net_g = ScratchDNN([6, 5, 4, 3], activation="tanh", init="xavier", l2_lambda=0.01, seed=7)
pg, cg = net_g.forward(Xg, training=False)
grads = net_g.backward(cg, yg_oh)
eps = 1e-6
max_rel = 0.0
for k in net_g.params:
    p, g = net_g.params[k], grads[k]
    it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = p[idx]
        p[idx] = orig + eps
        lp = net_g.compute_loss(net_g.forward(Xg, training=False)[0], yg_oh)
        p[idx] = orig - eps
        lm = net_g.compute_loss(net_g.forward(Xg, training=False)[0], yg_oh)
        p[idx] = orig
        num_g = (lp - lm) / (2.0 * eps)
        rel = abs(num_g - g[idx]) / max(1e-8, abs(num_g) + abs(g[idx]))
        max_rel = max(max_rel, rel)
        it.iternext()
print(f"Gradient check max relative error: {max_rel:.3e} | PASSED: {max_rel < 1e-6}")
"""),
        code("""
display(pd.read_csv(TABLES / "optimizer_comparison.csv"))
display(pd.read_csv(TABLES / "activation_comparison.csv"))
display(pd.read_csv(TABLES / "hyperparam_sweeps.csv").head(20))
display(pd.read_csv(TABLES / "random_search_30_trials.csv").head(10))
display(pd.read_csv(TABLES / "regularization_comparison.csv"))
display(pd.read_csv(TABLES / "final_leaderboard.csv"))
"""),
        code("""
for fig_name in [
    "04_optimizer_convergence.png",
    "05_train_vs_val_loss.png",
    "06_activations.png",
    "07_learning_rate.png",
    "08_batch_size.png",
    "09_regularization.png",
    "10_ml_vs_dnn.png",
    "11_training_time.png",
]:
    display(Image(filename=str(FIGS / fig_name)))
"""),
    ]
    out = ROOT / "06_dnn_notebook" / "03_dnn_from_scratch.ipynb"
    nbf.write(nb, out)
    return out


def main():
    p1 = make_preprocessing_nb()
    p2 = make_ml_nb()
    p3 = make_dnn_nb()
    print("Built notebooks:", p1, p2, p3)


if __name__ == "__main__":
    main()
