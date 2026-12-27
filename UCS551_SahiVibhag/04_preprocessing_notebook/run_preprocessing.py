import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("UCS551_SahiVibhag")
sys.path.insert(0, str(ROOT / "04_preprocessing_notebook"))

from text_utils import (
    clean_text,
    detect_language,
    gurmukhi_to_devanagari,
    indic_tokenize,
    jaccard_sim,
    token_shingles,
)

RAW_DIR = ROOT / "01_raw_dataset"
PROC_DIR = ROOT / "02_processed_dataset"
TABLES_DIR = ROOT / "08_experimental_results" / "tables"

CLASSES = [
    "Agriculture",
    "Health",
    "Railways",
    "Education",
    "Finance",
    "Road Transport",
    "Rural Development",
    "Labour",
]


def load_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def assign_split(row):
    pub = str(row.get("pub_date") or "").strip()
    if len(pub) >= 7 and pub[:4].isdigit() and pub[5:7].isdigit():
        yr = int(pub[:4])
        mo = int(pub[5:7])
    else:
        yr = int(row.get("year") or 2025)
        mo = int(row.get("month") or 1)
    if yr <= 2025:
        return "train"
    if mo <= 6:
        return "val"
    return "test"


def deduplicate_near(df, threshold=0.85):
    shingles_list = []
    keep_idx = []
    bucket_map = {}
    removed = 0
    for idx, row in df.iterrows():
        toks = indic_tokenize(row["text"], remove_stopwords=True, min_len=2)
        sh = token_shingles(toks[:120], k=3)
        prefix_keys = sorted(sh)[:5] if sh else []
        candidates = set()
        for pk in prefix_keys:
            candidates.update(bucket_map.get(pk, []))
        is_dup = False
        for c_pos in candidates:
            if jaccard_sim(sh, shingles_list[c_pos]) >= threshold:
                is_dup = True
                break
        if is_dup:
            removed += 1
            continue
        pos = len(shingles_list)
        shingles_list.append(sh)
        keep_idx.append(idx)
        for pk in prefix_keys:
            bucket_map.setdefault(pk, []).append(pos)
    return df.loc[keep_idx].reset_index(drop=True), removed


def remove_cross_split_translations(df):
    prid_split = dict(zip(df["prid"].astype(str), df["split"]))
    keep = []
    removed = 0
    for _, row in df.iterrows():
        sp = row["split"]
        if sp == "train":
            keep.append(True)
            continue
        linked = row.get("linked_prids", [])
        if isinstance(linked, str):
            try:
                linked = json.loads(linked)
            except Exception:
                linked = []
        leak = False
        for lp in linked:
            lp_s = str(lp)
            if lp_s in prid_split and prid_split[lp_s] == "train":
                leak = True
                break
        if leak:
            removed += 1
            keep.append(False)
        else:
            keep.append(True)
    return df[keep].reset_index(drop=True), removed


def process_language(raw_path, lang_expected, is_punjabi=False):
    rows = load_jsonl(raw_path)
    raw_count = len(rows)
    if raw_count == 0:
        return pd.DataFrame(), {"raw": 0, "missing_drop": 0, "lang_drop": 0, "exact_dup_drop": 0, "near_dup_drop": 0, "trans_leak_drop": 0, "final": 0}

    df = pd.DataFrame(rows)
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["body"] = df["body"].fillna("").astype(str).str.strip()
    df["ministry"] = df["ministry"].fillna("").astype(str).str.strip()
    df["prid"] = df["prid"].astype(str)

    valid_mask = (df["title"].str.len() >= 10) & (df["body"].str.len() >= 40) & (df["ministry"].isin(CLASSES))
    missing_drop = int((~valid_mask).sum())
    df = df[valid_mask].reset_index(drop=True)

    df["detected_lang"] = (df["title"] + " " + df["body"]).apply(detect_language)
    lang_mask = df["detected_lang"] == lang_expected
    lang_drop = int((~lang_mask).sum())
    df = df[lang_mask].reset_index(drop=True)

    df["split"] = df.apply(assign_split, axis=1)
    df["text"] = [
        clean_text(t, b, mask_ministry=True, mask_minister=False, max_sentences=5)
        for t, b in zip(df["title"], df["body"])
    ]
    df["text_masked_minister"] = [
        clean_text(t, b, mask_ministry=True, mask_minister=True, max_sentences=5)
        for t, b in zip(df["title"], df["body"])
    ]
    if is_punjabi:
        df["text_devanagari"] = df["text"].apply(gurmukhi_to_devanagari)
    else:
        df["text_devanagari"] = df["text"]

    len_mask = df["text"].str.len() >= 30
    missing_drop += int((~len_mask).sum())
    df = df[len_mask].reset_index(drop=True)

    before_exact = len(df)
    split_order = {"train": 0, "val": 1, "test": 2}
    df["_sord"] = df["split"].map(split_order)
    df = df.sort_values(["_sord", "prid"]).drop_duplicates(subset=["prid"], keep="first")
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    exact_dup_drop = before_exact - len(df)

    df, near_dup_drop = deduplicate_near(df, threshold=0.85)
    df, trans_leak_drop = remove_cross_split_translations(df)
    df = df.drop(columns=["_sord"], errors="ignore")

    df["char_len"] = df["text"].str.len()
    df["word_len"] = df["text"].apply(lambda x: len(indic_tokenize(x, remove_stopwords=False, min_len=1)))
    df["tok_len_nostop"] = df["text"].apply(lambda x: len(indic_tokenize(x, remove_stopwords=True, min_len=2)))
    df["linked_prids"] = df["linked_prids"].apply(lambda x: json.dumps(x) if isinstance(x, list) else "[]")

    keep_cols = [
        "prid", "ministry", "ministry_heading", "year", "month", "pub_date",
        "split", "detected_lang", "title", "text", "text_masked_minister",
        "text_devanagari", "char_len", "word_len", "tok_len_nostop",
        "linked_prids", "source_url", "scraped_at",
    ]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = ""
    df = df[keep_cols].reset_index(drop=True)

    stats = {
        "raw": raw_count,
        "missing_drop": missing_drop,
        "lang_drop": lang_drop,
        "exact_dup_drop": exact_dup_drop,
        "near_dup_drop": near_dup_drop,
        "trans_leak_drop": trans_leak_drop,
        "final": len(df),
    }
    return df, stats


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    hi_df, hi_stats = process_language(RAW_DIR / "raw_hindi.jsonl", "hi", is_punjabi=False)
    pa_df, pa_stats = process_language(RAW_DIR / "raw_punjabi.jsonl", "pa", is_punjabi=True)

    hi_df.to_csv(PROC_DIR / "hindi_processed.csv", index=False, encoding="utf-8")
    hi_df[hi_df["split"] == "train"].to_csv(PROC_DIR / "hindi_train.csv", index=False, encoding="utf-8")
    hi_df[hi_df["split"] == "val"].to_csv(PROC_DIR / "hindi_val.csv", index=False, encoding="utf-8")
    hi_df[hi_df["split"] == "test"].to_csv(PROC_DIR / "hindi_test.csv", index=False, encoding="utf-8")
    if len(pa_df) > 0:
        pa_df.to_csv(PROC_DIR / "punjabi_processed.csv", index=False, encoding="utf-8")

    clean_summary = pd.DataFrame([
        {"language": "Hindi", **hi_stats},
        {"language": "Punjabi", **pa_stats},
    ])
    clean_summary.to_csv(TABLES_DIR / "cleaning_summary.csv", index=False)

    dist_rows = []
    for cls in CLASSES:
        sub = hi_df[hi_df["ministry"] == cls]
        row = {
            "class": cls,
            "hi_train": int((sub["split"] == "train").sum()),
            "hi_val": int((sub["split"] == "val").sum()),
            "hi_test": int((sub["split"] == "test").sum()),
            "hi_total": int(len(sub)),
            "pa_total": int((pa_df["ministry"] == cls).sum()) if len(pa_df) > 0 else 0,
            "mean_words": round(float(sub["word_len"].mean()), 1) if len(sub) > 0 else 0.0,
            "mean_chars": round(float(sub["char_len"].mean()), 1) if len(sub) > 0 else 0.0,
        }
        dist_rows.append(row)
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)

    print("CLEANING SUMMARY:")
    print(clean_summary.to_string(index=False))
    print("\nDATASET SUMMARY:")
    print(dist_df.to_string(index=False))


if __name__ == "__main__":
    main()
