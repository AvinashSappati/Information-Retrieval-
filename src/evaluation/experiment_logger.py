"""Experiment tracking to CSV and JSON for reproducible ablation tables."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.config import get_artifact_dir
from src.utils.io import atomic_write_json, read_json

EXPERIMENT_COLUMNS = [
    "experiment_id",
    "timestamp_utc",
    "architecture",
    "models",
    "hyperparameters",
    "train_time_sec",
    "inference_time_sec",
    "mrr_at_1",
    "mrr_at_5",
    "accuracy",
    "true_f1",
    "false_f1",
    "conflicting_f1",
    "macro_f1",
    "notes",
]


def log_experiment(
    cfg: Dict[str, Any],
    record: Dict[str, Any],
    filename_stem: str = "experiment_results",
) -> Path:
    """Upsert an experiment record by experiment_id into JSON and CSV logs."""
    exp_dir = get_artifact_dir(cfg, "experiments_dir", create=True)
    json_path = exp_dir / f"{filename_stem}.json"
    csv_path = exp_dir / f"{filename_stem}.csv"

    existing: List[Dict[str, Any]] = read_json(json_path) if json_path.exists() else []

    row = {col: record.get(col) for col in EXPERIMENT_COLUMNS}
    if not row["timestamp_utc"]:
        row["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(row.get("hyperparameters"), (dict, list)):
        row["hyperparameters"] = json.dumps(row["hyperparameters"], ensure_ascii=False)

    # Upsert by experiment_id so re-runs overwrite stale entries cleanly
    updated = [r for r in existing if r.get("experiment_id") != row["experiment_id"]]
    updated.append(row)
    updated.sort(key=lambda r: str(r.get("experiment_id", "")))

    atomic_write_json(json_path, updated, indent=2)

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENT_COLUMNS)
        writer.writeheader()
        for r in updated:
            writer.writerow({col: r.get(col, "") for col in EXPERIMENT_COLUMNS})
    import os
    os.replace(tmp_csv, csv_path)
    return csv_path


def load_experiments(cfg: Dict[str, Any], filename_stem: str = "experiment_results") -> List[Dict[str, Any]]:
    """Load recorded experiments if present."""
    exp_dir = get_artifact_dir(cfg, "experiments_dir", create=True)
    json_path = exp_dir / f"{filename_stem}.json"
    return read_json(json_path) if json_path.exists() else []
