"""Versioned feedback datasets, controlled candidate retraining, model registry & rollback.

STRICT SAFETY RULES:
  - Never modifies original PIB CSVs (`hindi_train.csv`, `hindi_val.csv`, `hindi_test.csv`).
  - Never includes `hindi_test.csv` or unapproved feedback in candidate training.
  - Never overwrites the production model checkpoint automatically.
  - Every promotion or rollback requires explicit admin action and is logged.
"""

from __future__ import annotations

import json
import pickle
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import ComplementNB

from db import DATA_DIR, get_connection, init_db
from services.model_service import MODEL_NAME, MODEL_VERSION, PROJECT_ROOT, tokenize_fn

PROC_DIR = PROJECT_ROOT / "02_processed_dataset"
TRAIN_CSV = PROC_DIR / "hindi_train.csv"
TEST_CSV = PROC_DIR / "hindi_test.csv"
PA_CSV = PROC_DIR / "punjabi_processed.csv"

ARTIFACTS_DIR = DATA_DIR / "artifacts"
DATASETS_DIR = DATA_DIR / "datasets"

BASELINE_HINDI_MACRO_F1 = 0.9458
MAX_ALLOWED_OVERALL_REGRESSION = 0.005  # block promotion if Macro F1 drops > 0.5%


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_baseline_registered(db_path: Path | None = None) -> None:
    """Register the original SahiVibhag 1.0 production model in the registry once."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM model_versions WHERE version = ?",
            (MODEL_VERSION,),
        ).fetchone()
        if existing:
            return
        conn.execute(
            """
            INSERT INTO model_versions (
                id, version, algorithm, dataset_version, hyperparams_json,
                artifact_path, status, promotion_status, previous_production_version,
                metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"mdl-{uuid.uuid4().hex[:10]}",
                MODEL_VERSION,
                MODEL_NAME,
                "pib-hindi-train-v1.0",
                json.dumps({"ngram_range": [1, 2], "min_df": 2, "max_features": 20000, "alpha": 1.0}),
                "fitted_from_hindi_train_csv",
                "production",
                "promoted",
                None,
                json.dumps({"hindi_test_accuracy": 0.9459, "hindi_test_macro_f1": BASELINE_HINDI_MACRO_F1}),
                _now_iso(),
            ),
        )
        conn.commit()


def create_feedback_dataset_version(
    description: str = "Approved feedback snapshot",
    db_path: Path | None = None,
    datasets_dir: Path | None = None,
) -> dict[str, Any]:
    """Export human-approved feedback rows into an immutable versioned CSV."""
    init_db(db_path)
    out_dir = Path(datasets_dir) if datasets_dir else DATASETS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.id, f.original_text, f.normalized_text, f.input_language,
                   f.predicted_ministry, f.user_corrected_ministry, f.source_type,
                   COALESCE(
                     (SELECT r.final_label FROM review_records r
                      WHERE r.feedback_id = f.id AND r.action IN ('approve', 'correct')
                      ORDER BY r.reviewed_at DESC LIMIT 1),
                     f.user_corrected_ministry,
                     f.predicted_ministry
                   ) AS verified_ministry
            FROM feedback f
            WHERE f.status = 'approved'
            ORDER BY f.created_at ASC
            """
        ).fetchall()

        version = f"fb-ds-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}"
        export_path = out_dir / f"{version}.csv"
        df = pd.DataFrame([dict(r) for r in rows])
        if df.empty:
            df = pd.DataFrame(columns=[
                "id", "original_text", "normalized_text", "input_language",
                "predicted_ministry", "user_corrected_ministry", "source_type", "verified_ministry"
            ])
        df.to_csv(export_path, index=False, encoding="utf-8")

        did = f"ds-{uuid.uuid4().hex[:10]}"
        created = _now_iso()
        conn.execute(
            """
            INSERT INTO dataset_versions (
                id, version, parent_dataset, approved_feedback_count,
                export_path, description, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (did, version, "pib-hindi-train-v1.0", int(len(df)), str(export_path), description, created),
        )
        conn.commit()

    return {
        "id": did,
        "version": version,
        "parent_dataset": "pib-hindi-train-v1.0",
        "approved_feedback_count": int(len(df)),
        "export_path": str(export_path),
        "created_at": created,
    }


def _evaluate_model(vec, clf, classes: list[str], texts: list[str], y_true: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    X = vec.transform(texts)
    y_idx = clf.predict(X)
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1)
    y_pred = [classes[int(i)] for i in y_idx]

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    f1m = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    per_cls_f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    per_ministry = {c: round(float(v), 4) for c, v in zip(classes, per_cls_f1)}
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "macro_f1": round(f1m, 4),
        "per_ministry_f1": per_ministry,
        "confusion_matrix": cm,
        "inference_latency_ms": round(lat_ms, 4),
    }


def train_and_evaluate_candidate(
    dataset_version: str,
    alpha: float = 1.0,
    db_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Train a candidate ComplementNB on hindi_train.csv + approved feedback snapshot.

    Never touches hindi_test.csv during training; evaluates on fixed hindi_test.csv
    and punjabi_processed.csv benchmarks.
    """
    ensure_baseline_registered(db_path)
    art_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    art_dir.mkdir(parents=True, exist_ok=True)

    with get_connection(db_path) as conn:
        ds = conn.execute(
            "SELECT * FROM dataset_versions WHERE version = ?",
            (dataset_version,),
        ).fetchone()
        if not ds:
            raise ValueError(f"Dataset version '{dataset_version}' not found.")

    base_train = pd.read_csv(TRAIN_CSV)
    classes = sorted(base_train["ministry"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}

    train_texts = base_train["text"].fillna("").astype(str).tolist()
    train_labels = base_train["ministry"].tolist()

    fb_path = Path(ds["export_path"])
    fb_used = 0
    if fb_path.exists():
        fb_df = pd.read_csv(fb_path)
        if not fb_df.empty:
            for _, r in fb_df.iterrows():
                lbl = str(r["verified_ministry"])
                if lbl in c2i:
                    train_texts.append(str(r["normalized_text"] or r["original_text"]))
                    train_labels.append(lbl)
                    fb_used += 1

    t0 = time.perf_counter()
    vec = CountVectorizer(
        tokenizer=tokenize_fn,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000,
    )
    X_tr = vec.fit_transform(train_texts)
    y_tr = np.array([c2i[lbl] for lbl in train_labels])
    clf = ComplementNB(alpha=float(alpha))
    clf.fit(X_tr, y_tr)
    train_time_s = time.perf_counter() - t0

    cand_version = f"sahivibhag-cnb-cand-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}"
    art_path = art_dir / f"{cand_version}.pkl"
    with art_path.open("wb") as f:
        pickle.dump({"vectorizer": vec, "classifier": clf, "classes": classes}, f)
    size_bytes = art_path.stat().st_size

    # Evaluate on fixed regression benchmarks
    hi_test = pd.read_csv(TEST_CSV)
    pa_df = pd.read_csv(PA_CSV)
    hi_eval = _evaluate_model(vec, clf, classes, hi_test["text"].fillna("").tolist(), hi_test["ministry"].tolist())
    pa_eval = _evaluate_model(vec, clf, classes, pa_df["text_devanagari"].fillna("").tolist(), pa_df["ministry"].tolist())

    delta_f1 = hi_eval["macro_f1"] - BASELINE_HINDI_MACRO_F1
    recommend = delta_f1 >= -MAX_ALLOWED_OVERALL_REGRESSION
    metrics_payload = {
        "hindi_test": hi_eval,
        "punjabi_zero_shot": pa_eval,
        "delta_hindi_macro_f1_vs_baseline": round(delta_f1, 4),
        "feedback_samples_added": fb_used,
        "train_time_s": round(train_time_s, 4),
        "model_size_bytes": size_bytes,
        "promotion_recommendation": "eligible_for_review" if recommend else "blocked_regression",
    }

    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_versions (
                id, version, algorithm, dataset_version, hyperparams_json,
                artifact_path, status, promotion_status, previous_production_version,
                metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"mdl-{uuid.uuid4().hex[:10]}",
                cand_version,
                f"BoW + ComplementNB (alpha={alpha})",
                dataset_version,
                json.dumps({"ngram_range": [1, 2], "min_df": 2, "max_features": 20000, "alpha": alpha}),
                str(art_path),
                "evaluated",
                "pending_approval",
                None,
                json.dumps(metrics_payload),
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO training_runs (id, model_version, dataset_version, config_json, train_time_s, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"run-{uuid.uuid4().hex[:10]}",
                cand_version,
                dataset_version,
                json.dumps({"alpha": alpha, "feedback_samples_added": fb_used}),
                round(train_time_s, 4),
                "completed",
                now,
            ),
        )
        for bench_name, res in [("hindi_test_fixed", hi_eval), ("punjabi_zero_shot_fixed", pa_eval)]:
            conn.execute(
                """
                INSERT INTO evaluation_results (
                    id, model_version, benchmark_name, accuracy, macro_precision,
                    macro_recall, macro_f1, per_ministry_json, confusion_matrix_json,
                    inference_latency_ms, model_size_bytes, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"eval-{uuid.uuid4().hex[:10]}",
                    cand_version,
                    bench_name,
                    res["accuracy"],
                    res["macro_precision"],
                    res["macro_recall"],
                    res["macro_f1"],
                    json.dumps(res["per_ministry_f1"]),
                    json.dumps(res["confusion_matrix"]),
                    res["inference_latency_ms"],
                    size_bytes,
                    now,
                ),
            )
        conn.commit()

    return {
        "model_version": cand_version,
        "dataset_version": dataset_version,
        "status": "evaluated",
        "metrics": metrics_payload,
        "artifact_path": str(art_path),
    }


def list_models(db_path: Path | None = None) -> list[dict[str, Any]]:
    ensure_baseline_registered(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_versions ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["metrics"] = json.loads(d["metrics_json"]) if d.get("metrics_json") else {}
        out.append(d)
    return out


def promote_model(
    target_version: str,
    reviewer_id: str,
    reason: str = "",
    db_path: Path | None = None,
) -> dict[str, Any]:
    ensure_baseline_registered(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        target = conn.execute("SELECT * FROM model_versions WHERE version = ?", (target_version,)).fetchone()
        if not target:
            raise KeyError(f"Model version '{target_version}' not found.")
        curr = conn.execute("SELECT * FROM model_versions WHERE status = 'production' LIMIT 1").fetchone()
        prev_ver = curr["version"] if curr else None

        if curr and curr["version"] != target_version:
            conn.execute(
                "UPDATE model_versions SET status = 'archived', promotion_status = 'superseded' WHERE version = ?",
                (curr["version"],),
            )
        conn.execute(
            """
            UPDATE model_versions
            SET status = 'production', promotion_status = 'promoted', previous_production_version = ?
            WHERE version = ?
            """,
            (prev_ver, target_version),
        )
        conn.execute(
            """
            INSERT INTO promotion_history (id, action, from_version, to_version, reviewer_id, reason, created_at)
            VALUES (?, 'promote', ?, ?, ?, ?, ?)
            """,
            (f"prm-{uuid.uuid4().hex[:10]}", prev_ver, target_version, reviewer_id, reason, now),
        )
        conn.commit()
    return {"action": "promote", "from_version": prev_ver, "to_version": target_version, "reviewer_id": reviewer_id, "at": now}


def rollback_model(reviewer_id: str, reason: str = "manual rollback", db_path: Path | None = None) -> dict[str, Any]:
    ensure_baseline_registered(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        curr = conn.execute("SELECT * FROM model_versions WHERE status = 'production' LIMIT 1").fetchone()
        if not curr or not curr["previous_production_version"]:
            raise ValueError("No previous production model version available for rollback.")
        prev_ver = curr["previous_production_version"]
        conn.execute(
            "UPDATE model_versions SET status = 'archived', promotion_status = 'rolled_back' WHERE version = ?",
            (curr["version"],),
        )
        conn.execute(
            "UPDATE model_versions SET status = 'production', promotion_status = 'promoted' WHERE version = ?",
            (prev_ver,),
        )
        conn.execute(
            """
            INSERT INTO promotion_history (id, action, from_version, to_version, reviewer_id, reason, created_at)
            VALUES (?, 'rollback', ?, ?, ?, ?, ?)
            """,
            (f"prm-{uuid.uuid4().hex[:10]}", curr["version"], prev_ver, reviewer_id, reason, now),
        )
        conn.commit()
    return {"action": "rollback", "from_version": curr["version"], "to_version": prev_ver, "reviewer_id": reviewer_id, "at": now}
