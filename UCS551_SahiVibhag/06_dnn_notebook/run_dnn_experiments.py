import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

ROOT = Path("UCS551_SahiVibhag")
sys.path.insert(0, str(ROOT))

from _opt_import_helper import get_optimizer_fn

RES_DIR = ROOT / "08_experimental_results"
TABLES_DIR = RES_DIR / "tables"
SEED = 42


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
    def __init__(
        self,
        layer_sizes,
        activation="relu",
        init="he",
        l1_lambda=0.0,
        l2_lambda=0.0,
        dropout_rate=0.0,
        seed=42,
    ):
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
        if sample_weights is not None:
            data_loss = float(np.sum(ce_vec * sample_weights) / (np.sum(sample_weights) + 1e-12))
        else:
            data_loss = float(np.mean(ce_vec))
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
        if sample_weights is not None:
            w = sample_weights[:, None]
            dZ = (probs - y_onehot) * w / (np.sum(sample_weights) + 1e-12)
        else:
            dZ = (probs - y_onehot) / m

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

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        optimizer,
        epochs=50,
        batch_size=32,
        early_stopping=False,
        patience=10,
        class_weights=None,
        seed=42,
    ):
        n_classes = self.layer_sizes[-1]
        y_tr_oh = np.eye(n_classes, dtype=np.float64)[y_train]
        y_va_oh = np.eye(n_classes, dtype=np.float64)[y_val]
        sw_all = None
        if class_weights is not None:
            sw_all = np.array([class_weights[y] for y in y_train], dtype=np.float64)

        n = X_train.shape[0]
        rng = np.random.default_rng(seed)
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}

        best_val_loss = float("inf")
        best_params = self.get_params_copy()
        best_epoch = 0
        no_imp = 0
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            Xs = X_train[perm]
            ys = y_tr_oh[perm]
            sws = sw_all[perm] if sw_all is not None else None
            bs = n if batch_size is None or batch_size >= n else max(1, int(batch_size))

            for start in range(0, n, bs):
                end = min(start + bs, n)
                Xb = Xs[start:end]
                yb = ys[start:end]
                swb = sws[start:end] if sws is not None else None
                probs, cache = self.forward(Xb, training=True)
                grads = self.backward(cache, yb, sample_weights=swb)
                optimizer.step(self.params, grads)

            tr_p, _ = self.forward(X_train, training=False)
            va_p, _ = self.forward(X_val, training=False)
            tr_loss = self.compute_loss(tr_p, y_tr_oh, sample_weights=sw_all)
            va_loss = self.compute_loss(va_p, y_va_oh)
            tr_pred = np.argmax(tr_p, axis=1)
            va_pred = np.argmax(va_p, axis=1)
            tr_acc = float(np.mean(tr_pred == y_train))
            va_acc = float(np.mean(va_pred == y_val))
            va_f1 = float(f1_score(y_val, va_pred, average="macro", zero_division=0))

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)
            history["val_f1"].append(va_f1)

            if va_loss < best_val_loss - 1e-5:
                best_val_loss = va_loss
                best_params = self.get_params_copy()
                best_epoch = ep
                no_imp = 0
            else:
                no_imp += 1
                if early_stopping and no_imp >= patience:
                    break

        elapsed = time.perf_counter() - t0
        if early_stopping:
            self.set_params(best_params)
        return history, elapsed, int(optimizer.updates), best_epoch


def gradient_check():
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(5, 6))
    y = np.array([0, 2, 1, 2, 0])
    y_oh = np.eye(3)[y]
    net = ScratchDNN([6, 5, 4, 3], activation="tanh", init="xavier", l2_lambda=0.01, seed=7)
    probs, cache = net.forward(X, training=False)
    grads = net.backward(cache, y_oh)
    eps = 1e-6
    max_rel = 0.0
    for k in net.params:
        p = net.params[k]
        g = grads[k]
        it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = p[idx]
            p[idx] = orig + eps
            lp = net.compute_loss(net.forward(X, training=False)[0], y_oh)
            p[idx] = orig - eps
            lm = net.compute_loss(net.forward(X, training=False)[0], y_oh)
            p[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = g[idx]
            rel = abs(num_g - ana_g) / max(1e-8, abs(num_g) + abs(ana_g))
            if rel > max_rel:
                max_rel = rel
            it.iternext()
    return float(max_rel), bool(max_rel < 1e-6)


def compute_class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    total = np.sum(counts)
    weights = {}
    for i in range(n_classes):
        weights[i] = total / (n_classes * max(1.0, counts[i]))
    return weights


def full_metrics(y_true, y_pred, y_score, n_classes):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    yb = label_binarize(y_true, classes=list(range(n_classes)))
    auc = roc_auc_score(yb, y_score, average="macro", multi_class="ovr")
    return acc, prec, rec, f1m, f1w, auc


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    max_rel, passed = gradient_check()
    pd.DataFrame([{"max_rel_error": max_rel, "passed": passed, "threshold": 1e-6}]).to_csv(
        TABLES_DIR / "gradient_check.csv", index=False
    )
    print(f"GRADIENT CHECK: max_rel_error={max_rel:.3e} passed={passed}")

    data = np.load(RES_DIR / "dnn_features.npz", allow_pickle=True)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    classes = list(data["classes"])
    n_in = X_tr.shape[1]
    n_classes = len(classes)
    cw = compute_class_weights(y_tr, n_classes)

    base_net = ScratchDNN([n_in, 128, 64, n_classes], activation="relu", init="he", seed=SEED)
    init_params = base_net.get_params_copy()

    opt_configs = [
        ("Batch GD", "batch_gd", 0.1, X_tr.shape[0], 0.9),
        ("SGD", "sgd", 0.001, 1, 0.9),
        ("Mini-Batch GD", "mini_batch_gd", 0.01, 32, 0.9),
        ("Momentum", "momentum", 0.01, 32, 0.9),
        ("RMSProp", "rmsprop", 0.001, 32, 0.9),
        ("Adam", "adam", 0.001, 32, 0.9),
    ]
    opt_epochs = 40
    opt_rows = []
    opt_histories = {}
    opt_test_evals = {}
    for label, key, lr, bs, beta in opt_configs:
        net = ScratchDNN([n_in, 128, 64, n_classes], activation="relu", init="he", seed=SEED)
        net.set_params(init_params)
        opt = get_optimizer_fn(key, lr=lr, beta=beta)
        hist, elapsed, updates, _ = net.fit(
            X_tr, y_tr, X_va, y_va, opt, epochs=opt_epochs, batch_size=bs, class_weights=cw, seed=SEED
        )
        t1 = time.perf_counter()
        pte = net.predict(X_te)
        inf_t = time.perf_counter() - t1
        ste = net.predict_proba(X_te)
        acc, prec, rec, f1m, f1w, auc = full_metrics(y_te, pte, ste, n_classes)
        opt_histories[label] = hist
        opt_rows.append({
            "optimizer": label,
            "lr": lr,
            "batch_size": bs,
            "epochs": opt_epochs,
            "updates": updates,
            "final_train_loss": round(hist["train_loss"][-1], 4),
            "final_val_loss": round(hist["val_loss"][-1], 4),
            "best_val_f1": round(max(hist["val_f1"]), 4),
            "loss_std_last10": round(float(np.std(hist["val_loss"][-10:])), 4),
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "macro_f1": round(f1m, 4),
            "weighted_f1": round(f1w, 4),
            "roc_auc_macro": round(auc, 4),
            "train_time_s": round(elapsed, 3),
            "inference_time_s": round(inf_t, 5),
        })
        opt_test_evals[label] = opt_rows[-1]
    opt_df = pd.DataFrame(opt_rows)
    opt_df.to_csv(TABLES_DIR / "optimizer_comparison.csv", index=False)
    (RES_DIR / "optimizer_histories.json").write_text(json.dumps(opt_histories), encoding="utf-8")
    print("\nOPTIMIZER COMPARISON:")
    print(opt_df[["optimizer", "lr", "batch_size", "updates", "final_val_loss", "accuracy", "macro_f1", "train_time_s"]].to_string(index=False))

    act_rows = []
    act_histories = {}
    for act_name in ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"]:
        init_m = "xavier" if act_name in ("Sigmoid", "Tanh") else "he"
        net = ScratchDNN([n_in, 128, 64, n_classes], activation=act_name, init=init_m, seed=SEED)
        opt = get_optimizer_fn("adam", lr=0.001)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=40, batch_size=32, class_weights=cw, seed=SEED)
        act_histories[act_name] = hist
        act_rows.append({
            "activation": act_name,
            "init": init_m,
            "final_train_loss": round(hist["train_loss"][-1], 4),
            "final_val_loss": round(hist["val_loss"][-1], 4),
            "best_val_acc": round(max(hist["val_acc"]), 4),
            "best_val_f1": round(max(hist["val_f1"]), 4),
            "train_time_s": round(elapsed, 3),
        })
    pd.DataFrame(act_rows).to_csv(TABLES_DIR / "activation_comparison.csv", index=False)
    (RES_DIR / "activation_histories.json").write_text(json.dumps(act_histories), encoding="utf-8")

    sweep_rows = []
    lr_hist = {}
    for lr in [0.1, 0.01, 0.001, 0.0001]:
        net = ScratchDNN([n_in, 128, 64, n_classes], activation="relu", init="he", seed=SEED)
        net.set_params(init_params)
        opt = get_optimizer_fn("adam", lr=lr)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=35, batch_size=32, class_weights=cw, seed=SEED)
        lr_hist[str(lr)] = hist
        sweep_rows.append({"factor": "learning_rate", "value": str(lr), "best_val_f1": round(max(hist["val_f1"]), 4), "final_val_loss": round(hist["val_loss"][-1], 4), "train_time_s": round(elapsed, 3)})
    (RES_DIR / "lr_histories.json").write_text(json.dumps(lr_hist), encoding="utf-8")

    bs_hist = {}
    for bs in [16, 32, 64, 128]:
        net = ScratchDNN([n_in, 128, 64, n_classes], activation="relu", init="he", seed=SEED)
        net.set_params(init_params)
        opt = get_optimizer_fn("adam", lr=0.001)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=35, batch_size=bs, class_weights=cw, seed=SEED)
        bs_hist[str(bs)] = hist
        sweep_rows.append({"factor": "batch_size", "value": str(bs), "best_val_f1": round(max(hist["val_f1"]), 4), "final_val_loss": round(hist["val_loss"][-1], 4), "train_time_s": round(elapsed, 3)})
    (RES_DIR / "bs_histories.json").write_text(json.dumps(bs_hist), encoding="utf-8")

    for init_m in ["random", "xavier", "he"]:
        net = ScratchDNN([n_in, 128, 64, n_classes], activation="relu", init=init_m, seed=SEED)
        opt = get_optimizer_fn("adam", lr=0.001)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=35, batch_size=32, class_weights=cw, seed=SEED)
        sweep_rows.append({"factor": "weight_init", "value": init_m, "best_val_f1": round(max(hist["val_f1"]), 4), "final_val_loss": round(hist["val_loss"][-1], 4), "train_time_s": round(elapsed, 3)})

    for beta in [0.8, 0.9, 0.99]:
        net = ScratchDNN([n_in, 128, 64, n_classes], activation="relu", init="he", seed=SEED)
        net.set_params(init_params)
        opt = get_optimizer_fn("momentum", lr=0.01, beta=beta)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=35, batch_size=32, class_weights=cw, seed=SEED)
        sweep_rows.append({"factor": "momentum_beta", "value": str(beta), "best_val_f1": round(max(hist["val_f1"]), 4), "final_val_loss": round(hist["val_loss"][-1], 4), "train_time_s": round(elapsed, 3)})

    for nh in [1, 2, 3, 4]:
        net = ScratchDNN([n_in] + [64] * nh + [n_classes], activation="relu", init="he", seed=SEED)
        opt = get_optimizer_fn("adam", lr=0.001)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=35, batch_size=32, class_weights=cw, seed=SEED)
        sweep_rows.append({"factor": "hidden_layers", "value": str(nh), "best_val_f1": round(max(hist["val_f1"]), 4), "final_val_loss": round(hist["val_loss"][-1], 4), "train_time_s": round(elapsed, 3)})

    for nu in [16, 32, 64, 128]:
        net = ScratchDNN([n_in, nu, nu, n_classes], activation="relu", init="he", seed=SEED)
        opt = get_optimizer_fn("adam", lr=0.001)
        hist, elapsed, _, _ = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=35, batch_size=32, class_weights=cw, seed=SEED)
        sweep_rows.append({"factor": "neurons", "value": str(nu), "best_val_f1": round(max(hist["val_f1"]), 4), "final_val_loss": round(hist["val_loss"][-1], 4), "train_time_s": round(elapsed, 3)})

    pd.DataFrame(sweep_rows).to_csv(TABLES_DIR / "hyperparam_sweeps.csv", index=False)

    rng = np.random.default_rng(SEED)
    space = {
        "n_layers": [1, 2, 3, 4],
        "neurons": [16, 32, 64, 128],
        "lr": [0.1, 0.01, 0.001, 0.0001],
        "batch_size": [16, 32, 64, 128],
        "epochs": [50, 100],
        "activation": ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU"],
        "init": ["random", "xavier", "he"],
        "optimizer": ["mini_batch_gd", "momentum", "rmsprop", "adam"],
        "beta": [0.8, 0.9, 0.99],
    }
    rs_rows = []
    best_cfg = None
    best_val_f1 = -1.0
    for trial in range(1, 31):
        cfg = {k: rng.choice(v).item() if hasattr(rng.choice(v), "item") else rng.choice(v) for k, v in space.items()}
        layers = [n_in] + [int(cfg["neurons"])] * int(cfg["n_layers"]) + [n_classes]
        net = ScratchDNN(layers, activation=str(cfg["activation"]), init=str(cfg["init"]), seed=SEED + trial)
        opt = get_optimizer_fn(str(cfg["optimizer"]), lr=float(cfg["lr"]), beta=float(cfg["beta"]))
        hist, elapsed, _, best_ep = net.fit(
            X_tr, y_tr, X_va, y_va, opt,
            epochs=int(cfg["epochs"]),
            batch_size=int(cfg["batch_size"]),
            early_stopping=True,
            patience=8,
            class_weights=cw,
            seed=SEED + trial,
        )
        va_p = net.predict(X_va)
        va_f1 = float(f1_score(y_va, va_p, average="macro", zero_division=0))
        va_acc = float(accuracy_score(y_va, va_p))
        row = {
            "trial": trial,
            **{k: (str(v) if isinstance(v, (np.str_, str)) else v) for k, v in cfg.items()},
            "best_epoch": best_ep,
            "val_accuracy": round(va_acc, 4),
            "val_macro_f1": round(va_f1, 4),
            "train_time_s": round(elapsed, 3),
        }
        rs_rows.append(row)
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_cfg = row
    rs_df = pd.DataFrame(rs_rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    rs_df.to_csv(TABLES_DIR / "random_search_30_trials.csv", index=False)
    print("\nBEST RANDOM SEARCH TRIAL:")
    print(best_cfg)

    reg_specs = [
        ("Overfitting Baseline", 0.0, 0.0, 0.0, False),
        ("L1 (1e-3)", 1e-3, 0.0, 0.0, False),
        ("L2 (1e-2)", 0.0, 1e-2, 0.0, False),
        ("Inverted Dropout (0.4)", 0.0, 0.0, 0.4, False),
        ("Early Stopping", 0.0, 0.0, 0.0, True),
        ("Combined (L2+Dropout+ES)", 0.0, 1e-2, 0.3, True),
    ]
    reg_rows = []
    reg_histories = {}
    for rname, l1, l2, dr, es in reg_specs:
        net = ScratchDNN([n_in, 128, 128, n_classes], activation="relu", init="he", l1_lambda=l1, l2_lambda=l2, dropout_rate=dr, seed=SEED)
        opt = get_optimizer_fn("adam", lr=0.001)
        hist, elapsed, _, best_ep = net.fit(X_tr, y_tr, X_va, y_va, opt, epochs=60, batch_size=32, early_stopping=es, patience=8, class_weights=cw, seed=SEED)
        reg_histories[rname] = hist
        pte = net.predict(X_te)
        ste = net.predict_proba(X_te)
        acc, prec, rec, f1m, f1w, auc = full_metrics(y_te, pte, ste, n_classes)
        gap = hist["train_acc"][-1] - hist["val_acc"][-1]
        reg_rows.append({
            "method": rname,
            "epochs_run": len(hist["train_loss"]),
            "final_train_acc": round(hist["train_acc"][-1], 4),
            "final_val_acc": round(hist["val_acc"][-1], 4),
            "gen_gap": round(float(gap), 4),
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(f1m, 4),
            "test_weighted_f1": round(f1w, 4),
            "train_time_s": round(elapsed, 3),
        })
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(TABLES_DIR / "regularization_comparison.csv", index=False)
    (RES_DIR / "regularization_histories.json").write_text(json.dumps(reg_histories), encoding="utf-8")
    print("\nREGULARIZATION COMPARISON:")
    print(reg_df.to_string(index=False))

    b_layers = [n_in] + [int(best_cfg["neurons"])] * int(best_cfg["n_layers"]) + [n_classes]
    best_net = ScratchDNN(b_layers, activation=str(best_cfg["activation"]), init=str(best_cfg["init"]), l2_lambda=0.01, dropout_rate=0.25, seed=SEED)
    best_opt = get_optimizer_fn(str(best_cfg["optimizer"]), lr=float(best_cfg["lr"]), beta=float(best_cfg["beta"]))
    b_hist, b_elapsed, b_updates, b_ep = best_net.fit(
        X_tr, y_tr, X_va, y_va, best_opt, epochs=int(best_cfg["epochs"]), batch_size=int(best_cfg["batch_size"]),
        early_stopping=True, patience=10, class_weights=cw, seed=SEED
    )
    t1 = time.perf_counter()
    b_pte = best_net.predict(X_te)
    b_inf = time.perf_counter() - t1
    b_ste = best_net.predict_proba(X_te)
    b_acc, b_prec, b_rec, b_f1m, b_f1w, b_auc = full_metrics(y_te, b_pte, b_ste, n_classes)

    cm_dnn = confusion_matrix(y_te, b_pte, labels=list(range(n_classes)))
    pd.DataFrame(cm_dnn, index=classes, columns=classes).to_csv(TABLES_DIR / "cm_best_dnn.csv")
    np.savez(
        RES_DIR / "best_dnn_eval.npz",
        y_true=y_te,
        y_pred=b_pte,
        y_score=b_ste,
        classes=np.array(classes),
    )

    ml_df = pd.read_csv(TABLES_DIR / "ml_models_results.csv")
    lb_rows = []
    for _, r in ml_df.iterrows():
        lb_rows.append({
            "model": r["model"],
            "accuracy": r["accuracy"],
            "precision_macro": r["precision_macro"],
            "recall_macro": r["recall_macro"],
            "macro_f1": r["macro_f1"],
            "weighted_f1": r["weighted_f1"],
            "roc_auc_macro": r["roc_auc_macro"],
            "train_time_s": r["train_time_s"],
            "inference_time_s": r["inference_time_s"],
        })
    for lbl in ["Mini-Batch GD", "Momentum", "RMSProp", "Adam"]:
        rr = opt_test_evals[lbl]
        lb_rows.append({
            "model": f"DNN - {lbl}",
            "accuracy": rr["accuracy"],
            "precision_macro": rr["precision_macro"],
            "recall_macro": rr["recall_macro"],
            "macro_f1": rr["macro_f1"],
            "weighted_f1": rr["weighted_f1"],
            "roc_auc_macro": rr["roc_auc_macro"],
            "train_time_s": rr["train_time_s"],
            "inference_time_s": rr["inference_time_s"],
        })
    lb_rows.append({
        "model": "DNN - Best Configuration",
        "accuracy": round(b_acc, 4),
        "precision_macro": round(b_prec, 4),
        "recall_macro": round(b_rec, 4),
        "macro_f1": round(b_f1m, 4),
        "weighted_f1": round(b_f1w, 4),
        "roc_auc_macro": round(b_auc, 4),
        "train_time_s": round(b_elapsed, 3),
        "inference_time_s": round(b_inf, 5),
    })
    lb_df = pd.DataFrame(lb_rows)
    lb_df.to_csv(TABLES_DIR / "final_leaderboard.csv", index=False)
    print("\nFINAL LEADERBOARD:")
    print(lb_df.to_string(index=False))


if __name__ == "__main__":
    main()
