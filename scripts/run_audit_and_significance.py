"""Run codebase leakage audit, paired significance tests, and optional multi-seed checks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import (
    audit_codebase_for_leakage,
    mcnemar_test,
    paired_bootstrap_macro_f1,
)
from src.preprocessing import load_claims
from src.utils import get_artifact_dir, load_config


def _read_pred_csv(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(r["index"]))
    return [r["verdict"] for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit leakage and compute paired significance tests.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    audit = audit_codebase_for_leakage(ROOT)
    print("=== Codebase Anti-Leakage Audit ===")
    print(json.dumps(audit, indent=2))
    assert audit["clean"], f"Unexpected doc references found: {audit['unexpected_doc_references']}"

    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=False)
    val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
    y_val = [c["label"] for c in val_claims]

    pairs = [
        ("EXP-01", "exp01_val_predictions.csv", "EXP-08", "exp08_val_predictions.csv"),
        ("EXP-08", "exp08_val_predictions.csv", "EXP-09", "exp09_val_predictions.csv"),
        ("EXP-09", "exp09_val_predictions.csv", "EXP-10", "exp10_val_predictions.csv"),
        ("EXP-01", "exp01_val_predictions.csv", "EXP-10", "exp10_val_predictions.csv"),
    ]
    print("\n=== Paired Statistical Significance on Val ===")
    results: Dict[str, dict] = {}
    for name_a, file_a, name_b, file_b in pairs:
        pa, pb = pred_dir / file_a, pred_dir / file_b
        if not (pa.exists() and pb.exists()):
            print(f"Skipping {name_a} vs {name_b}: prediction CSV(s) not found in {pred_dir}")
            continue
        preds_a = _read_pred_csv(pa)
        preds_b = _read_pred_csv(pb)
        boot = paired_bootstrap_macro_f1(y_val, preds_a, preds_b, n_bootstrap=args.n_bootstrap, seed=cfg["seed"])
        mcn = mcnemar_test(y_val, preds_a, preds_b)
        results[f"{name_a}_vs_{name_b}"] = {"bootstrap": boot, "mcnemar": mcn}

    if results:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
