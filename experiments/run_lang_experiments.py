"""Reproducible Phase 2 experiments for Hinglish & Roman Punjabi support.

Runs:
  - EXP-LANG-001: Script and language detection evaluation
  - EXP-LANG-002: Roman Hindi normalization comparison (None vs Approach A vs Approach B)
  - EXP-LANG-003: Roman Punjabi normalization comparison (None vs Approach A vs Approach B)
  - EXP-LANG-004: Cross-script classification summary (incl. Hindi & Gurmukhi baselines)
  - EXP-LANG-005: Mixed-language input evaluation (HI-EN & PA-EN)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "frontend" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.language_detection_service import detect_script_and_language
from services.model_service import get_model_bundle

EVAL_CSV = REPO_ROOT / "experiments" / "eval_data" / "multilingual_eval.csv"
HI_TEST_CSV = REPO_ROOT / "UCS551_SahiVibhag" / "02_processed_dataset" / "hindi_test.csv"
PA_CSV = REPO_ROOT / "UCS551_SahiVibhag" / "02_processed_dataset" / "punjabi_processed.csv"
EXP_DIR = REPO_ROOT / "experiments"

plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 10})


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def eval_subset(bundle, df: pd.DataFrame, lang: str, method: str) -> dict:
    y_true = []
    y_pred = []
    failures = 0
    latencies = []

    for _, row in df.iterrows():
        y_true.append(row["ministry"])
        t0 = time.perf_counter()
        try:
            prep = bundle.prepare_input(str(row["text"]), language=lang, normalization_method=method)
            pred = bundle.predict(prep)["predicted_ministry"]
        except ValueError:
            pred = "__FAILED__"
            failures += 1
        latencies.append((time.perf_counter() - t0) * 1000.0)
        y_pred.append(pred)

    valid_labels = sorted(df["ministry"].unique().tolist())
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, labels=valid_labels, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=valid_labels, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=valid_labels, average="macro", zero_division=0)
    return {
        "n": int(len(df)),
        "method": method,
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "failures": int(failures),
        "failure_rate": round(failures / max(len(df), 1), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 4),
        "y_true": y_true,
        "y_pred": y_pred,
        "labels": valid_labels,
    }


def strip_lists(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in {"y_true", "y_pred", "labels"}}


def main() -> None:
    bundle = get_model_bundle()
    eval_df = pd.read_csv(EVAL_CSV)
    hi_test = pd.read_csv(HI_TEST_CSV)
    pa_df = pd.read_csv(PA_CSV)

    # ------------------------------------------------------------------
    # EXP-LANG-001: Script & language detection evaluation
    # ------------------------------------------------------------------
    d1 = EXP_DIR / "EXP-LANG-001"
    d1.mkdir(parents=True, exist_ok=True)
    det_rows = []
    # Include 40 Hindi test + 40 Punjabi + all 32 Roman (HI+PA)
    for _, r in hi_test.head(40).iterrows():
        out = detect_script_and_language(str(r["text"]))
        det_rows.append({"true": "hi", "pred": out["detected_language"], "uncertainty": out["uncertainty"]})
    for _, r in pa_df.head(40).iterrows():
        out = detect_script_and_language(str(r["text"]))
        det_rows.append({"true": "pa", "pred": out["detected_language"], "uncertainty": out["uncertainty"]})
    for _, r in eval_df[eval_df["subset"].isin(["roman_hindi", "roman_punjabi"])].iterrows():
        out = detect_script_and_language(str(r["text"]))
        det_rows.append({"true": r["true_language"], "pred": out["detected_language"], "uncertainty": out["uncertainty"]})

    det_df = pd.DataFrame(det_rows)
    det_acc = float((det_df["true"] == det_df["pred"]).mean())
    det_f1 = float(f1_score(det_df["true"], det_df["pred"], labels=["hi", "pa", "hi-Latn", "pa-Latn"], average="macro", zero_division=0))
    det_df.to_csv(d1 / "detection_predictions.csv", index=False)

    cm = confusion_matrix(det_df["true"], det_df["pred"], labels=["hi", "pa", "hi-Latn", "pa-Latn"])
    pd.DataFrame(cm, index=["hi", "pa", "hi-Latn", "pa-Latn"], columns=["hi", "pa", "hi-Latn", "pa-Latn"]).to_csv(d1 / "detection_cm.csv")

    fig, ax = plt.subplots(figsize=(6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(["hi", "pa", "hi-Latn", "pa-Latn"])
    ax.set_yticklabels(["hi", "pa", "hi-Latn", "pa-Latn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"EXP-LANG-001: 4-Script Detection CM (Acc={det_acc:.3f})")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#0f2942")
    fig.tight_layout()
    fig.savefig(d1 / "detection_confusion_matrix.png")
    plt.close(fig)

    e1 = {
        "experiment_id": "EXP-LANG-001",
        "n_samples": int(len(det_df)),
        "detection_accuracy": round(det_acc, 4),
        "detection_macro_f1": round(det_f1, 4),
        "per_script_accuracy": {
            lang: round(float((det_df[det_df["true"] == lang]["pred"] == lang).mean()), 4)
            for lang in ["hi", "pa", "hi-Latn", "pa-Latn"]
        },
    }
    save_json(d1 / "metrics.json", e1)
    (d1 / "report.md").write_text(
        f"# EXP-LANG-001 — 4-Script Language Detection\n\n"
        f"- **Samples:** {e1['n_samples']} (40 `hi`, 40 `pa`, 16 `hi-Latn`, 16 `pa-Latn`)\n"
        f"- **Overall Accuracy:** **{e1['detection_accuracy']:.4f}** | **Macro F1:** **{e1['detection_macro_f1']:.4f}**\n"
        f"- **Per-script Accuracy:** `{json.dumps(e1['per_script_accuracy'])}`\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # EXP-LANG-002: Roman Hindi comparison (None vs Approach A vs Approach B)
    # ------------------------------------------------------------------
    d2 = EXP_DIR / "EXP-LANG-002"
    d2.mkdir(parents=True, exist_ok=True)
    rh = eval_df[eval_df["subset"] == "roman_hindi"]
    rh_res = [strip_lists(eval_subset(bundle, rh, "hi-Latn", m)) for m in ["none", "transliteration", "language_aware"]]
    pd.DataFrame(rh_res).to_csv(d2 / "roman_hindi_comparison.csv", index=False)
    save_json(d2 / "metrics.json", {"experiment_id": "EXP-LANG-002", "results": rh_res})
    (d2 / "report.md").write_text(
        "# EXP-LANG-002 — Roman Hindi Normalization Comparison\n\n"
        + df_to_md(pd.DataFrame(rh_res)) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # EXP-LANG-003: Roman Punjabi comparison (None vs Approach A vs Approach B)
    # ------------------------------------------------------------------
    d3 = EXP_DIR / "EXP-LANG-003"
    d3.mkdir(parents=True, exist_ok=True)
    rp = eval_df[eval_df["subset"] == "roman_punjabi"]
    rp_res = [strip_lists(eval_subset(bundle, rp, "pa-Latn", m)) for m in ["none", "transliteration", "language_aware"]]
    pd.DataFrame(rp_res).to_csv(d3 / "roman_punjabi_comparison.csv", index=False)
    save_json(d3 / "metrics.json", {"experiment_id": "EXP-LANG-003", "results": rp_res})
    (d3 / "report.md").write_text(
        "# EXP-LANG-003 — Roman Punjabi Normalization Comparison\n\n"
        + df_to_md(pd.DataFrame(rp_res)) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # EXP-LANG-004: Cross-script classification summary
    # ------------------------------------------------------------------
    d4 = EXP_DIR / "EXP-LANG-004"
    d4.mkdir(parents=True, exist_ok=True)
    hi_b = strip_lists(eval_subset(bundle, hi_test, "hi", "language_aware"))
    pa_b = strip_lists(eval_subset(bundle, pa_df, "pa", "language_aware"))
    cross_rows = [
        {"script": "Hindi (Devanagari, PIB test)", "n": hi_b["n"], "accuracy": hi_b["accuracy"], "macro_f1": hi_b["macro_f1"], "method": "native_devanagari"},
        {"script": "Punjabi (Gurmukhi, PIB zero-shot)", "n": pa_b["n"], "accuracy": pa_b["accuracy"], "macro_f1": pa_b["macro_f1"], "method": "gurmukhi_to_devanagari"},
        {"script": "Roman Hindi (Approach A)", "n": rh_res[1]["n"], "accuracy": rh_res[1]["accuracy"], "macro_f1": rh_res[1]["macro_f1"], "method": "transliteration"},
        {"script": "Roman Hindi (Approach B)", "n": rh_res[2]["n"], "accuracy": rh_res[2]["accuracy"], "macro_f1": rh_res[2]["macro_f1"], "method": "language_aware"},
        {"script": "Roman Punjabi (Approach A)", "n": rp_res[1]["n"], "accuracy": rp_res[1]["accuracy"], "macro_f1": rp_res[1]["macro_f1"], "method": "transliteration"},
        {"script": "Roman Punjabi (Approach B)", "n": rp_res[2]["n"], "accuracy": rp_res[2]["accuracy"], "macro_f1": rp_res[2]["macro_f1"], "method": "language_aware"},
    ]
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(d4 / "cross_script_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    colors = ["#0f2942", "#0f766e", "#a5b4fc", "#4f46e5", "#fcd34d", "#d97706"]
    ax.barh(cross_df["script"][::-1], cross_df["macro_f1"][::-1], color=colors[::-1])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Macro F1 Score")
    ax.set_title("EXP-LANG-004: Cross-Script Classification Comparison (Distinct Eval Sets)")
    for i, val in enumerate(cross_df["macro_f1"][::-1]):
        ax.text(val + 0.015, i, f"{val:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(d4 / "cross_script_macro_f1.png")
    plt.close(fig)
    save_json(d4 / "metrics.json", {"experiment_id": "EXP-LANG-004", "summary": cross_rows})
    (d4 / "report.md").write_text(
        "# EXP-LANG-004 — Cross-Script Classification Performance\n\n"
        + df_to_md(cross_df) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # EXP-LANG-005: Mixed-language input evaluation
    # ------------------------------------------------------------------
    d5 = EXP_DIR / "EXP-LANG-005"
    d5.mkdir(parents=True, exist_ok=True)
    mh = eval_df[eval_df["subset"] == "mixed_hi_en"]
    mp = eval_df[eval_df["subset"] == "mixed_pa_en"]
    mixed_rows = [
        {"subset": "Mixed HI-EN", **strip_lists(eval_subset(bundle, mh, "mixed", "transliteration"))},
        {"subset": "Mixed HI-EN", **strip_lists(eval_subset(bundle, mh, "mixed", "language_aware"))},
        {"subset": "Mixed PA-EN", **strip_lists(eval_subset(bundle, mp, "mixed", "transliteration"))},
        {"subset": "Mixed PA-EN", **strip_lists(eval_subset(bundle, mp, "mixed", "language_aware"))},
    ]
    mixed_df = pd.DataFrame(mixed_rows)
    mixed_df.to_csv(d5 / "mixed_language_results.csv", index=False)
    save_json(d5 / "metrics.json", {"experiment_id": "EXP-LANG-005", "results": mixed_rows})
    (d5 / "report.md").write_text(
        "# EXP-LANG-005 — Mixed-Language Input Evaluation\n\n"
        + df_to_md(mixed_df) + "\n",
        encoding="utf-8",
    )

    print("=== PHASE 2 EXPERIMENT SUMMARY ===")
    print("EXP-LANG-001:", json.dumps(e1))
    print("EXP-LANG-002 (Roman HI):", json.dumps(rh_res))
    print("EXP-LANG-003 (Roman PA):", json.dumps(rp_res))
    print("EXP-LANG-004 (Cross-Script):", json.dumps(cross_rows))
    print("EXP-LANG-005 (Mixed):", json.dumps(mixed_rows))


if __name__ == "__main__":
    main()
