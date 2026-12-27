import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path("UCS551_SahiVibhag")
sys.path.insert(0, str(ROOT / "04_preprocessing_notebook"))

from text_utils import indic_tokenize

PROC_DIR = ROOT / "02_processed_dataset"
RES_DIR = ROOT / "08_experimental_results"
TABLES_DIR = RES_DIR / "tables"
SEED = 42


def tokenizer_fn(text):
    return indic_tokenize(text, remove_stopwords=True, min_len=2)


def build_features(name, tr_txt, va_txt, te_txt, extra_txt=None):
    if name == "BoW":
        vec = CountVectorizer(tokenizer=tokenizer_fn, token_pattern=None, ngram_range=(1, 2), min_df=2, max_features=20000)
        Xtr = vec.fit_transform(tr_txt)
        Xva = vec.transform(va_txt)
        Xte = vec.transform(te_txt)
        Xex = vec.transform(extra_txt) if extra_txt is not None else None
        return Xtr, Xva, Xte, Xex, vec
    if name == "Word TF-IDF":
        vec = TfidfVectorizer(tokenizer=tokenizer_fn, token_pattern=None, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)
        Xtr = vec.fit_transform(tr_txt)
        Xva = vec.transform(va_txt)
        Xte = vec.transform(te_txt)
        Xex = vec.transform(extra_txt) if extra_txt is not None else None
        return Xtr, Xva, Xte, Xex, vec
    if name == "Char TF-IDF":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000)
        Xtr = vec.fit_transform(tr_txt)
        Xva = vec.transform(va_txt)
        Xte = vec.transform(te_txt)
        Xex = vec.transform(extra_txt) if extra_txt is not None else None
        return Xtr, Xva, Xte, Xex, vec
    if name == "Word+Char TF-IDF":
        vw = TfidfVectorizer(tokenizer=tokenizer_fn, token_pattern=None, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=15000)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=25000)
        Xtr = hstack([vw.fit_transform(tr_txt), vc.fit_transform(tr_txt)]).tocsr()
        Xva = hstack([vw.transform(va_txt), vc.transform(va_txt)]).tocsr()
        Xte = hstack([vw.transform(te_txt), vc.transform(te_txt)]).tocsr()
        Xex = hstack([vw.transform(extra_txt), vc.transform(extra_txt)]).tocsr() if extra_txt is not None else None
        return Xtr, Xva, Xte, Xex, (vw, vc)
    raise ValueError(name)


def apply_selector(method, k, Xtr, ytr, Xva, Xte, Xex=None):
    if method == "None":
        return Xtr, Xva, Xte, Xex, None
    k_eff = min(k, Xtr.shape[1] - 1) if method != "Truncated SVD" else min(k, Xtr.shape[1] - 1, Xtr.shape[0] - 1)
    if method == "Chi-square":
        sel = SelectKBest(chi2, k=k_eff)
        return sel.fit_transform(Xtr, ytr), sel.transform(Xva), sel.transform(Xte), (sel.transform(Xex) if Xex is not None else None), sel
    if method == "Mutual Information":
        rng_k = min(k_eff, Xtr.shape[1])
        sel = SelectKBest(lambda X, y: mutual_info_classif(X.toarray() if hasattr(X, "toarray") else X, y, random_state=SEED, discrete_features=False), k=rng_k)
        return sel.fit_transform(Xtr, ytr), sel.transform(Xva), sel.transform(Xte), (sel.transform(Xex) if Xex is not None else None), sel
    if method == "Truncated SVD":
        svd = TruncatedSVD(n_components=k_eff, random_state=SEED)
        return svd.fit_transform(Xtr), svd.transform(Xva), svd.transform(Xte), (svd.transform(Xex) if Xex is not None else None), svd
    raise ValueError(method)


def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    if hasattr(model, "decision_function"):
        df = model.decision_function(X)
        df = df - df.max(axis=1, keepdims=True)
        e = np.exp(df)
        return e / e.sum(axis=1, keepdims=True)
    return None


def eval_metrics(y_true, y_pred, y_score, n_classes):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc = np.nan
    if y_score is not None:
        try:
            yb = label_binarize(y_true, classes=list(range(n_classes)))
            auc = roc_auc_score(yb, y_score, average="macro", multi_class="ovr")
        except Exception:
            auc = np.nan
    return acc, prec, rec, f1m, f1w, auc


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tr_df = pd.read_csv(PROC_DIR / "hindi_train.csv")
    va_df = pd.read_csv(PROC_DIR / "hindi_val.csv")
    te_df = pd.read_csv(PROC_DIR / "hindi_test.csv")
    pa_path = PROC_DIR / "punjabi_processed.csv"
    pa_df = pd.read_csv(pa_path) if pa_path.exists() else pd.DataFrame()

    classes = sorted(tr_df["ministry"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    ytr = tr_df["ministry"].map(c2i).values
    yva = va_df["ministry"].map(c2i).values
    yte = te_df["ministry"].map(c2i).values

    feat_names = ["BoW", "Word TF-IDF", "Char TF-IDF", "Word+Char TF-IDF"]
    feat_rows = []
    best_feat = None
    best_feat_f1 = -1.0
    for fn in feat_names:
        Xtr, Xva, Xte, _, _ = build_features(fn, tr_df["text"].fillna(""), va_df["text"].fillna(""), te_df["text"].fillna(""))
        t0 = time.perf_counter()
        clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(Xtr, ytr)
        tr_t = time.perf_counter() - t0
        pva = clf.predict(Xva)
        sva = get_scores(clf, Xva)
        acc, prec, rec, f1m, f1w, auc = eval_metrics(yva, pva, sva, n_classes)
        feat_rows.append({
            "feature": fn,
            "n_features": int(Xtr.shape[1]),
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(f1m, 4),
            "val_weighted_f1": round(f1w, 4),
            "val_roc_auc": round(auc, 4) if not np.isnan(auc) else np.nan,
            "train_time_s": round(tr_t, 3),
        })
        if f1m > best_feat_f1:
            best_feat_f1 = f1m
            best_feat = fn

    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(TABLES_DIR / "feature_comparison.csv", index=False)
    print("FEATURE COMPARISON (best=", best_feat, "):")
    print(feat_df.to_string(index=False))

    Xtr_b, Xva_b, Xte_b, _, _ = build_features(best_feat, tr_df["text"].fillna(""), va_df["text"].fillna(""), te_df["text"].fillna(""))
    sel_configs = [
        ("None", Xtr_b.shape[1]),
        ("Chi-square", 2000),
        ("Chi-square", 5000),
        ("Chi-square", 10000),
        ("Mutual Information", 2000),
        ("Mutual Information", 5000),
        ("Truncated SVD", 200),
        ("Truncated SVD", 500),
    ]
    sel_rows = []
    best_sel = ("None", Xtr_b.shape[1])
    best_sel_f1 = -1.0
    for m, k in sel_configs:
        t0 = time.perf_counter()
        if m == "Mutual Information" and Xtr_b.shape[1] > 4000:
            pre = SelectKBest(chi2, k=min(4000, Xtr_b.shape[1] - 1))
            Xtr_p = pre.fit_transform(Xtr_b, ytr)
            Xva_p = pre.transform(Xva_b)
            Xte_p = pre.transform(Xte_b)
            Xtr_s, Xva_s, Xte_s, _, _ = apply_selector(m, min(k, Xtr_p.shape[1]), Xtr_p, ytr, Xva_p, Xte_p)
        else:
            Xtr_s, Xva_s, Xte_s, _, _ = apply_selector(m, k, Xtr_b, ytr, Xva_b, Xte_b)
        clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(Xtr_s, ytr)
        dt = time.perf_counter() - t0
        pva = clf.predict(Xva_s)
        sva = get_scores(clf, Xva_s)
        acc, prec, rec, f1m, f1w, auc = eval_metrics(yva, pva, sva, n_classes)
        sel_rows.append({
            "method": m,
            "k": int(Xtr_s.shape[1]),
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(f1m, 4),
            "val_weighted_f1": round(f1w, 4),
            "fit_time_s": round(dt, 3),
        })
        if f1m > best_sel_f1:
            best_sel_f1 = f1m
            best_sel = (m, k)

    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(TABLES_DIR / "selection_comparison.csv", index=False)
    print("\nSELECTION COMPARISON (best=", best_sel, "):")
    print(sel_df.to_string(index=False))

    Xtr_ml, Xva_ml, Xte_ml, _, _ = build_features(best_feat, tr_df["text"].fillna(""), va_df["text"].fillna(""), te_df["text"].fillna(""))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    svd_knn = TruncatedSVD(n_components=min(250, Xtr_ml.shape[1] - 1, Xtr_ml.shape[0] - 1), random_state=SEED)
    Xtr_dense = svd_knn.fit_transform(Xtr_ml)
    Xva_dense = svd_knn.transform(Xva_ml)
    Xte_dense = svd_knn.transform(Xte_ml)

    model_specs = [
        ("KNN", KNeighborsClassifier(), {"n_neighbors": [3, 5, 7, 11], "weights": ["distance", "uniform"]}, Xtr_dense, Xva_dense, Xte_dense),
        ("Decision Tree", DecisionTreeClassifier(class_weight="balanced", random_state=SEED), {"max_depth": [15, 30, None], "min_samples_split": [2, 5]}, Xtr_ml, Xva_ml, Xte_ml),
        ("Random Forest", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1), {"n_estimators": [200, 400], "max_depth": [None, 30]}, Xtr_ml, Xva_ml, Xte_ml),
        ("Naive Bayes", ComplementNB(), {"alpha": [0.1, 0.3, 0.5, 1.0]}, Xtr_ml, Xva_ml, Xte_ml),
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), {"C": [0.5, 1.0, 2.0, 5.0]}, Xtr_ml, Xva_ml, Xte_ml),
        ("SVM (LinearSVC)", LinearSVC(class_weight="balanced", random_state=SEED, max_iter=3000), {"C": [0.25, 0.5, 1.0, 2.0]}, Xtr_ml, Xva_ml, Xte_ml),
    ]

    ml_rows = []
    best_ml_name = None
    best_ml_model = None
    best_ml_val_f1 = -1.0
    ml_preds = {}
    ml_scores = {}

    for mname, est, grid, Xtr_u, Xva_u, Xte_u in model_specs:
        t0 = time.perf_counter()
        gs = GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        gs.fit(Xtr_u, ytr)
        best_est = gs.best_estimator_
        tr_t = time.perf_counter() - t0

        t1 = time.perf_counter()
        pte = best_est.predict(Xte_u)
        inf_t = time.perf_counter() - t1

        ste = get_scores(best_est, Xte_u)
        pva = best_est.predict(Xva_u)
        val_f1 = f1_score(yva, pva, average="macro", zero_division=0)
        acc, prec, rec, f1m, f1w, auc = eval_metrics(yte, pte, ste, n_classes)

        ml_preds[mname] = pte
        if ste is not None:
            ml_scores[mname] = ste

        ml_rows.append({
            "model": mname,
            "best_params": json.dumps(gs.best_params_),
            "cv_macro_f1": round(float(gs.best_score_), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "macro_f1": round(f1m, 4),
            "weighted_f1": round(f1w, 4),
            "roc_auc_macro": round(auc, 4) if not np.isnan(auc) else np.nan,
            "train_time_s": round(tr_t, 3),
            "inference_time_s": round(inf_t, 4),
        })
        if val_f1 > best_ml_val_f1:
            best_ml_val_f1 = val_f1
            best_ml_name = mname
            best_ml_model = best_est

    ml_df = pd.DataFrame(ml_rows)
    ml_df.to_csv(TABLES_DIR / "ml_models_results.csv", index=False)
    print("\nML MODELS RESULTS (best on val=", best_ml_name, "):")
    print(ml_df[["model", "cv_macro_f1", "val_macro_f1", "accuracy", "macro_f1", "weighted_f1", "roc_auc_macro", "train_time_s"]].to_string(index=False))

    cm_best = confusion_matrix(yte, ml_preds[best_ml_name], labels=list(range(n_classes)))
    pd.DataFrame(cm_best, index=classes, columns=classes).to_csv(TABLES_DIR / "cm_best_ml.csv")

    if best_ml_name in ml_scores:
        np.savez(
            RES_DIR / "best_ml_eval.npz",
            y_true=yte,
            y_pred=ml_preds[best_ml_name],
            y_score=ml_scores[best_ml_name],
            classes=np.array(classes),
            model_name=np.array([best_ml_name]),
        )

    err_rows = []
    pte_b = ml_preds[best_ml_name]
    for idx in range(len(te_df)):
        if pte_b[idx] != yte[idx]:
            err_rows.append({
                "prid": te_df.iloc[idx]["prid"],
                "true_class": classes[yte[idx]],
                "pred_class": classes[pte_b[idx]],
                "title": str(te_df.iloc[idx]["title"])[:140],
                "source_url": te_df.iloc[idx]["source_url"],
            })
    pd.DataFrame(err_rows[:40]).to_csv(TABLES_DIR / "error_analysis_ml.csv", index=False)

    extra_rows = []
    Xtr_m, Xva_m, Xte_m, _, _ = build_features(best_feat, tr_df["text_masked_minister"].fillna(""), va_df["text_masked_minister"].fillna(""), te_df["text_masked_minister"].fillna(""))
    for tag, clf in [
        ("Logistic Regression", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ("LinearSVC", LinearSVC(C=0.5, class_weight="balanced", random_state=SEED, max_iter=3000)),
    ]:
        clf.fit(Xtr_ml, ytr)
        p_base = clf.predict(Xte_ml)
        clf_m = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED) if tag == "Logistic Regression" else LinearSVC(C=0.5, class_weight="balanced", random_state=SEED, max_iter=3000)
        clf_m.fit(Xtr_m, ytr)
        p_mask = clf_m.predict(Xte_m)
        extra_rows.append({
            "experiment": f"Minister masking ({tag})",
            "condition": "Ministry masked only",
            "accuracy": round(accuracy_score(yte, p_base), 4),
            "macro_f1": round(f1_score(yte, p_base, average="macro", zero_division=0), 4),
        })
        extra_rows.append({
            "experiment": f"Minister masking ({tag})",
            "condition": "Ministry + Minister masked",
            "accuracy": round(accuracy_score(yte, p_mask), 4),
            "macro_f1": round(f1_score(yte, p_mask, average="macro", zero_division=0), 4),
        })

    if len(pa_df) > 0:
        pa_valid = pa_df[pa_df["ministry"].isin(c2i)].reset_index(drop=True)
        ypa = pa_valid["ministry"].map(c2i).values
        Xtr_p, _, _, Xpa_raw, _ = build_features(best_feat, tr_df["text"].fillna(""), va_df["text"].fillna(""), te_df["text"].fillna(""), pa_valid["text"].fillna(""))
        _, _, _, Xpa_dev, _ = build_features(best_feat, tr_df["text"].fillna(""), va_df["text"].fillna(""), te_df["text"].fillna(""), pa_valid["text_devanagari"].fillna(""))
        clf_pa = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf_pa.fit(Xtr_p, ytr)
        p_raw = clf_pa.predict(Xpa_raw)
        p_dev = clf_pa.predict(Xpa_dev)
        extra_rows.append({
            "experiment": "Hindi->Punjabi zero-shot",
            "condition": "Raw Gurmukhi",
            "accuracy": round(accuracy_score(ypa, p_raw), 4),
            "macro_f1": round(f1_score(ypa, p_raw, average="macro", zero_division=0), 4),
        })
        extra_rows.append({
            "experiment": "Hindi->Punjabi zero-shot",
            "condition": "Gurmukhi->Devanagari",
            "accuracy": round(accuracy_score(ypa, p_dev), 4),
            "macro_f1": round(f1_score(ypa, p_dev, average="macro", zero_division=0), 4),
        })

    extra_df = pd.DataFrame(extra_rows)
    extra_df.to_csv(TABLES_DIR / "extra_experiments.csv", index=False)
    print("\nEXTRA EXPERIMENTS:")
    print(extra_df.to_string(index=False))

    k_dnn = min(300, Xtr_ml.shape[1] - 1, Xtr_ml.shape[0] - 1)
    svd_dnn = TruncatedSVD(n_components=k_dnn, random_state=SEED)
    Xd_tr = svd_dnn.fit_transform(Xtr_ml).astype(np.float64)
    Xd_va = svd_dnn.transform(Xva_ml).astype(np.float64)
    Xd_te = svd_dnn.transform(Xte_ml).astype(np.float64)
    mu = Xd_tr.mean(axis=0, keepdims=True)
    sd = Xd_tr.std(axis=0, keepdims=True) + 1e-8
    Xd_tr = (Xd_tr - mu) / sd
    Xd_va = (Xd_va - mu) / sd
    Xd_te = (Xd_te - mu) / sd

    np.savez(
        RES_DIR / "dnn_features.npz",
        X_train=Xd_tr,
        y_train=ytr,
        X_val=Xd_va,
        y_val=yva,
        X_test=Xd_te,
        y_test=yte,
        classes=np.array(classes),
        best_feature=np.array([best_feat]),
        best_selection=np.array([f"{best_sel[0]}:{best_sel[1]}"]),
    )


if __name__ == "__main__":
    main()
