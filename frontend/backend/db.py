"""SQLite persistence layer for SahiVibhag 2.0 Active Learning & Model Registry.

Strictly separated from UCS551_SahiVibhag/02_processed_dataset/ (original PIB data
is never modified or overwritten).
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "sahivibhag.db"
SCHEMA_VERSION = 1


def get_db_path() -> Path:
    override = os.environ.get("SAHIVIBHAG_DB_PATH")
    if override:
        return Path(override)
    return DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path) if db_path else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> Path:
    """Create schema tables idempotently and record schema version."""
    path = Path(db_path) if db_path else get_db_path()
    with get_connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                text_hash TEXT NOT NULL,
                original_text TEXT NOT NULL,
                normalized_text TEXT NOT NULL,
                input_language TEXT NOT NULL,
                predicted_ministry TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                user_corrected_ministry TEXT,
                decision_score REAL,
                comparative_score REAL,
                score_margin REAL,
                predictive_entropy REAL,
                scores_json TEXT,
                model_version TEXT NOT NULL,
                user_note TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                sampled_reason TEXT,
                source_type TEXT NOT NULL DEFAULT 'citizen',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback(status);
            CREATE INDEX IF NOT EXISTS idx_feedback_hash ON feedback(text_hash);

            CREATE TABLE IF NOT EXISTS review_records (
                id TEXT PRIMARY KEY,
                feedback_id TEXT NOT NULL,
                action TEXT NOT NULL,
                original_predicted_ministry TEXT NOT NULL,
                proposed_label TEXT,
                final_label TEXT,
                reviewer_id TEXT NOT NULL,
                review_notes TEXT,
                reviewed_at TEXT NOT NULL,
                FOREIGN KEY (feedback_id) REFERENCES feedback(id)
            );

            CREATE TABLE IF NOT EXISTS dataset_versions (
                id TEXT PRIMARY KEY,
                version TEXT UNIQUE NOT NULL,
                parent_dataset TEXT NOT NULL,
                approved_feedback_count INTEGER NOT NULL,
                export_path TEXT,
                description TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id TEXT PRIMARY KEY,
                version TEXT UNIQUE NOT NULL,
                algorithm TEXT NOT NULL,
                dataset_version TEXT NOT NULL,
                hyperparams_json TEXT,
                artifact_path TEXT,
                status TEXT NOT NULL,
                promotion_status TEXT NOT NULL,
                previous_production_version TEXT,
                metrics_json TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                dataset_version TEXT NOT NULL,
                config_json TEXT,
                train_time_s REAL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_results (
                id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                benchmark_name TEXT NOT NULL,
                accuracy REAL,
                macro_precision REAL,
                macro_recall REAL,
                macro_f1 REAL,
                per_ministry_json TEXT,
                confusion_matrix_json TEXT,
                inference_latency_ms REAL,
                model_size_bytes INTEGER,
                evaluated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS promotion_history (
                id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                from_version TEXT,
                to_version TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_meta (version, applied_at) VALUES (?, datetime('now'))",
            (SCHEMA_VERSION,),
        )
        conn.commit()
    return path
