"""Phase 3 Voice Experiment Suite (strictly honest — zero fabricated audio metrics).

Status:
  - EXP-VOICE-001 (Hindi live audio WER/CER): PENDING — requires recorded human audio corpus.
  - EXP-VOICE-002 (Punjabi live audio WER/CER): PENDING — requires recorded human audio corpus.
  - EXP-VOICE-003 (Simulated ASR token-drop impact on classification): EXECUTED on real PIB sets.
  - EXP-VOICE-004 (Downstream transcript -> predict + explain latency): EXECUTED on real PIB sets.
  - EXP-VOICE-005 (Browser compatibility & failure-mode matrix): DOCUMENTED.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "frontend" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.explainability_service import explain_prediction
from services.model_service import get_model_bundle

HI_TEST = REPO_ROOT / "UCS551_SahiVibhag" / "02_processed_dataset" / "hindi_test.csv"
PA_CSV = REPO_ROOT / "UCS551_SahiVibhag" / "02_processed_dataset" / "punjabi_processed.csv"
EXP_DIR = REPO_ROOT / "experiments"

plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 10})


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def drop_tokens(text: str, drop_rate: float, rng: random.Random) -> str:
    if drop_rate <= 0:
        return text
    toks = text.split()
    if len(toks) <= 4:
        return text
    kept = [t for t in toks if rng.random() >= drop_rate]
    return " ".join(kept) if len(kept) >= 2 else " ".join(toks[:2])


def main() -> None:
    bundle = get_model_bundle()
    hi_df = pd.read_csv(HI_TEST)
    pa_df = pd.read_csv(PA_CSV)

    # EXP-VOICE-001 & 002: Explicitly PENDING (no real audio recordings)
    for eid, lang_name, bcp47 in [
        ("EXP-VOICE-001", "Hindi", "hi-IN"),
        ("EXP-VOICE-002", "Punjabi", "pa-IN"),
    ]:
        d = EXP_DIR / eid
        d.mkdir(parents=True, exist_ok=True)
        save_json(d / "metrics.json", {
            "experiment_id": eid,
            "status": "pending_human_audio_corpus",
            "language": lang_name,
            "bcp47": bcp47,
            "wer": None,
            "cer": None,
            "note": "No genuine recorded human speech audio corpus is available in this environment. No metrics were fabricated.",
        })
        (d / "report.md").write_text(
            f"# {eid} — {lang_name} Speech Recognition Evaluation\n\n"
            f"- **Status:** **PENDING** (requires genuine recorded {lang_name} human audio samples and live browser/Whisper STT).\n"
            f"- **Planned Metrics:** Word Error Rate (WER), Character Error Rate (CER), downstream ministry Macro F1, user edit rate.\n"
            f"- **Policy:** No synthetic or fabricated speech metrics are reported.\n",
            encoding="utf-8",
        )

    # EXP-VOICE-003: Simulated ASR token-drop robustness on real PIB text
    d3 = EXP_DIR / "EXP-VOICE-003"
    d3.mkdir(parents=True, exist_ok=True)
    rates = [0.0, 0.1, 0.2, 0.3, 0.4]
    rows = []
    for lang, df in [("hi", hi_df), ("pa", pa_df)]:
        for rate in rates:
            rng = random.Random(42)
            y_true, y_pred = [], []
            fails = 0
            for _, r in df.iterrows():
                noisy = drop_tokens(str(r["text"]), rate, rng)
                y_true.append(r["ministry"])
                try:
                    prep = bundle.prepare_input(noisy, language=lang)
                    y_pred.append(bundle.predict(prep)["predicted_ministry"])
                except ValueError:
                    y_pred.append("__FAILED__")
                    fails += 1
            labels = sorted(df["ministry"].unique().tolist())
            rows.append({
                "language": lang,
                "simulated_token_drop_rate": rate,
                "n": int(len(df)),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
                "failures": fails,
            })

    rob_df = pd.DataFrame(rows)
    rob_df.to_csv(d3 / "simulated_asr_noise_robustness.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for lang, label, color in [("hi", "Hindi Test (n=259)", "#4f46e5"), ("pa", "Punjabi Zero-Shot (n=316)", "#0f766e")]:
        sub = rob_df[rob_df["language"] == lang]
        ax.plot(sub["simulated_token_drop_rate"] * 100, sub["macro_f1"], marker="o", linewidth=2, label=label, color=color)
    ax.set_xlabel("Simulated ASR Token-Drop Rate (%)")
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("EXP-VOICE-003: Simulated Transcription-Loss Robustness (Not Live Audio WER)")
    ax.set_ylim(0.55, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(d3 / "asr_noise_robustness.png")
    plt.close(fig)

    save_json(d3 / "metrics.json", {"experiment_id": "EXP-VOICE-003", "note": "Synthetic token-drop simulation on real PIB texts (not human audio).", "results": rows})
    (d3 / "report.md").write_text(
        "# EXP-VOICE-003 — Simulated Transcription-Error Impact on Ministry Classification\n\n"
        "> **Disclosure:** Synthetic token-drop perturbation on real PIB text — NOT human audio WER.\n\n"
        + "\n".join(f"- `{r['language']}` drop={r['simulated_token_drop_rate']*100:.0f}%: acc={r['accuracy']:.4f}, Macro F1={r['macro_f1']:.4f}, failures={r['failures']}" for r in rows)
        + "\n",
        encoding="utf-8",
    )

    # EXP-VOICE-004: Downstream transcript -> detect + normalize + predict + explain latency
    d4 = EXP_DIR / "EXP-VOICE-004"
    d4.mkdir(parents=True, exist_ok=True)
    e2e_lat = []
    for _, r in hi_df.iterrows():
        t0 = time.perf_counter()
        prep = bundle.prepare_input(str(r["text"]), language="auto")
        _ = bundle.predict(prep)
        _ = explain_prediction(bundle, prep, top_k=10)
        e2e_lat.append((time.perf_counter() - t0) * 1000.0)

    e4 = {
        "experiment_id": "EXP-VOICE-004",
        "scope": "downstream_post_transcript_only",
        "n_hindi_test": int(len(hi_df)),
        "mean_ms": round(float(np.mean(e2e_lat)), 4),
        "p95_ms": round(float(np.percentile(e2e_lat, 95)), 4),
        "max_ms": round(float(np.max(e2e_lat)), 4),
        "note": "Excludes browser Web Speech API network/streaming duration.",
    }
    save_json(d4 / "metrics.json", e4)
    (d4 / "report.md").write_text(
        f"# EXP-VOICE-004 — Downstream Voice-to-Ministry Latency\n\n"
        f"- **Scope:** Post-transcript pipeline (detect + normalize + predict + explain), excluding browser STT streaming time.\n"
        f"- **Results (`n={e4['n_hindi_test']}`):** Mean = **{e4['mean_ms']:.4f} ms**, p95 = **{e4['p95_ms']:.4f} ms**, Max = **{e4['max_ms']:.4f} ms**.\n",
        encoding="utf-8",
    )

    # EXP-VOICE-005: Browser compatibility matrix
    d5 = EXP_DIR / "EXP-VOICE-005"
    d5.mkdir(parents=True, exist_ok=True)
    matrix = [
        {"browser": "Google Chrome (Desktop/Android)", "web_speech_api": "Supported (webkitSpeechRecognition)", "hi_IN": "Supported", "pa_IN": "Device/OS dependent", "fallback": "N/A"},
        {"browser": "Microsoft Edge (Desktop)", "web_speech_api": "Supported (webkitSpeechRecognition)", "hi_IN": "Supported", "pa_IN": "Device/OS dependent", "fallback": "N/A"},
        {"browser": "Mozilla Firefox", "web_speech_api": "Limited / Disabled by default", "hi_IN": "Unavailable", "pa_IN": "Unavailable", "fallback": "Type Complaint mode"},
        {"browser": "Safari (macOS/iOS)", "web_speech_api": "Partial", "hi_IN": "Partial", "pa_IN": "Unverified", "fallback": "Type Complaint mode"},
    ]
    save_json(d5 / "metrics.json", {"experiment_id": "EXP-VOICE-005", "status": "documented_matrix", "browsers": matrix})
    (d5 / "report.md").write_text(
        "# EXP-VOICE-005 — Browser Compatibility & Failure Analysis\n\n"
        "| Browser | Web Speech API | hi-IN | pa-IN | Fallback |\n|---|---|---|---|---|\n"
        + "\n".join(f"| {m['browser']} | {m['web_speech_api']} | {m['hi_IN']} | {m['pa_IN']} | {m['fallback']} |" for m in matrix)
        + "\n",
        encoding="utf-8",
    )

    print("=== PHASE 3 EXPERIMENT SUMMARY ===")
    print("EXP-VOICE-001/002: PENDING (no human audio corpus)")
    print("EXP-VOICE-003:", json.dumps(rows))
    print("EXP-VOICE-004:", json.dumps(e4))


if __name__ == "__main__":
    main()
