"""CLI script to validate dataset alignment, labels, and corpus loading."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import inspect_all_splits
from src.utils import ensure_project_dirs, get_gpu_info, load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and validate FactChecker datasets.")
    parser.add_argument("--config", default="configs/default.json", help="Path to config JSON.")
    parser.add_argument("--skip-corpus", action="store_true", help="Skip loading the 426k corpus.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ensure_project_dirs(cfg)

    report = {
        "environment": {
            "is_colab": cfg["runtime"]["is_colab"],
            "resolved_paths": cfg["resolved"],
            "gpu": get_gpu_info(),
        },
        "dataset_summary": inspect_all_splits(cfg, include_corpus=not args.skip_corpus),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
