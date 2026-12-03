"""Run Phase 7: Generate validated predictions/test_predictions.csv and score once."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import (
    predict_claim_only_fallback,
    predict_deberta_split,
    predict_with_saved_pipeline,
)
from src.evaluation import save_predictions_csv, validate_predictions_csv
from src.preprocessing import VALID_LABELS, load_claims
from src.utils import ensure_project_dirs, get_artifact_dir, get_data_file, load_config, set_seed
from src.utils.io import load_jsonl, read_json


def _load_by_idx(path: Path):
    assert path.exists(), f"Missing cached file: {path}"
    by_idx = {r["claim_idx"]: r for r in load_jsonl(path)}
    return [by_idx[i] for i in sorted(by_idx)]


def generate_test_predictions(
    cfg,
    output_filename: str = "test_predictions.csv",
) -> Path:
    """Run frozen best pipeline on test_set_english_claim.json and validate output CSV."""
    import numpy as np

    ckpt_dir = get_artifact_dir(cfg, "checkpoints_dir", create=True)
    rerank_dir = get_artifact_dir(cfg, "rerank_dir", create=True)
    nli_dir = get_artifact_dir(cfg, "nli_dir", create=True)
    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=True)

    ens_cfg_path = ckpt_dir / "final_ensemble_config.json"
    assert ens_cfg_path.exists(), f"Missing {ens_cfg_path}. Run Phase 6 optimization first!"
    ens_cfg = read_json(ens_cfg_path)

    test_claims = load_claims(cfg, "test", strip_forbidden_doc=True)
    pool_size = int(ens_cfg["pool_size"])
    top_k = int(ens_cfg["top_k"])

    te_rerank = _load_by_idx(rerank_dir / f"test_reranked_pool{pool_size}_top10.jsonl")
    te_nli = _load_by_idx(nli_dir / f"test_nli_top{top_k}.jsonl")
    assert len(te_rerank) == len(test_claims) and len(te_nli) == len(test_claims)

    _, te_xgb_probs = predict_with_saved_pipeline(
        ens_cfg["xgb_ckpt_path"],
        test_claims,
        te_rerank,
        nli_rows=te_nli,
        use_multipliers=False,
    )
    te_deb_probs = predict_deberta_split(
        cfg,
        "test",
        test_claims,
        te_rerank,
        ckpt_dir=ens_cfg["deberta_ckpt_dir"],
        top_k=top_k,
    )

    w_deb = float(ens_cfg["w_deberta"])
    blended = w_deb * np.asarray(te_deb_probs, dtype=np.float32) + (1.0 - w_deb) * np.asarray(
        te_xgb_probs, dtype=np.float32
    )
    mult = np.asarray(ens_cfg["multipliers"], dtype=np.float32)
    preds = [VALID_LABELS[int(i)] for i in np.argmax(blended * mult, axis=1)]

    # Empty-evidence fallback safety
    fb_path = ckpt_dir / "exp01_claim_only.pkl"
    if fb_path.exists():
        empty_idx = [i for i, r in enumerate(te_rerank) if not (r.get("hits") or [])]
        if empty_idx:
            fb_preds = predict_claim_only_fallback(str(fb_path), [test_claims[i] for i in empty_idx])
            for idx, p in zip(empty_idx, fb_preds):
                preds[idx] = p

    out_path = pred_dir / output_filename
    save_predictions_csv(out_path, test_claims, preds)
    validation = validate_predictions_csv(
        out_path,
        expected_rows=len(test_claims),
        expected_claims=[c["claim"] for c in test_claims],
    )
    print("Validated test predictions:", json.dumps(validation, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: Generate final test predictions and optionally score once.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument(
        "--run-final-scorer",
        action="store_true",
        help="Run evaluate_t3.py ONCE against english_test_gold_labels.json after freezing.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    set_seed(cfg["seed"])
    ensure_project_dirs(cfg)

    out_path = generate_test_predictions(cfg, output_filename="test_predictions.csv")

    if args.run_final_scorer:
        gold_path = str(get_data_file(cfg, "test_gold"))
        subprocess.run(
            [sys.executable, "evaluate_t3.py", "--gold", gold_path, "--pred", str(out_path)],
            check=True,
        )


if __name__ == "__main__":
    main()
