"""Run Phase 6: EXP-09 (Fine-tuned DeBERTa-v3 Verifier) & EXP-10 (DeBERTa + XGBoost Ensemble)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import (
    find_best_ensemble_config,
    predict_with_saved_pipeline,
    train_or_load_deberta_verifier,
)
from src.evaluation import (
    compute_classification_metrics,
    compute_retrieval_mrr,
    compute_taxonomy_breakdown,
    log_experiment,
    save_predictions_csv,
)
from src.preprocessing import load_claims
from src.utils import ensure_project_dirs, get_artifact_dir, get_data_file, get_gpu_info, load_config, set_seed
from src.utils.io import atomic_write_json, load_jsonl, read_json


def _load_by_idx(path: Path):
    assert path.exists(), f"Missing cached file: {path}"
    by_idx = {r["claim_idx"]: r for r in load_jsonl(path)}
    return [by_idx[i] for i in sorted(by_idx)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 optimization (EXP-09 & EXP-10).")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    set_seed(cfg["seed"])
    ensure_project_dirs(cfg)
    print("GPU Info:", json.dumps(get_gpu_info(), indent=2))

    train_claims = load_claims(cfg, "train", strip_forbidden_doc=True)
    val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
    y_val = [c["label"] for c in val_claims]
    tax_val = [c.get("taxonomy_label") for c in val_claims]

    rerank_dir = get_artifact_dir(cfg, "rerank_dir", create=True)
    nli_dir = get_artifact_dir(cfg, "nli_dir", create=True)
    ckpt_dir = get_artifact_dir(cfg, "checkpoints_dir", create=True)
    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=True)

    pool_size = cfg["retrieval"]["rerank_pool_size"]
    top_k = cfg["retrieval"]["final_top_k"]

    tr_rerank = _load_by_idx(rerank_dir / f"train_reranked_pool{pool_size}_top10.jsonl")
    va_rerank = _load_by_idx(rerank_dir / f"val_reranked_pool{pool_size}_top10.jsonl")
    va_nli = _load_by_idx(nli_dir / f"val_nli_top{top_k}.jsonl")

    val_ref_rows = read_json(get_data_file(cfg, "val_claims"))
    m_ret = compute_retrieval_mrr([[h["text"] for h in r["hits"]] for r in va_rerank], val_ref_rows, ks=(1, 5))

    # --- EXP-09: Fine-Tuned DeBERTa-v3 Cross-Encoder Verifier ---
    print("\n=== Running EXP-09: Fine-Tuned DeBERTa-v3 Cross-Encoder Verifier ===")
    deb_out = train_or_load_deberta_verifier(
        cfg,
        train_claims,
        tr_rerank,
        val_claims,
        va_rerank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        top_k=top_k,
        force_retrain=args.force_retrain,
    )
    m9 = compute_classification_metrics(y_val, deb_out["val_preds"])
    tax9 = compute_taxonomy_breakdown(y_val, deb_out["val_preds"], tax_val)
    save_predictions_csv(pred_dir / "exp09_val_predictions.csv", val_claims, deb_out["val_preds"])
    log_experiment(
        cfg,
        {
            "experiment_id": "EXP-09",
            "architecture": "Fine-tuned DeBERTa-v3 Cross-Encoder over top-5 reranked evidence",
            "models": f"bm25s + RRF + CrossEncoder + {cfg['models']['nli']}(finetuned)",
            "hyperparameters": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "top_k": top_k,
            },
            "train_time_sec": deb_out["train_time_sec"],
            "inference_time_sec": deb_out["inference_time_sec"],
            "mrr_at_1": m_ret["mrr_at_1"],
            "mrr_at_5": m_ret["mrr_at_5"],
            "accuracy": m9["accuracy"],
            "true_f1": m9["true_f1"],
            "false_f1": m9["false_f1"],
            "conflicting_f1": m9["conflicting_f1"],
            "macro_f1": m9["macro_f1"],
            "notes": "Class-weighted CrossEntropyLoss",
        },
    )
    print("EXP-09 Val Metrics:", json.dumps(m9, indent=2))
    print("EXP-09 Taxonomy Breakdown:", json.dumps(tax9, indent=2))

    # --- EXP-10: Ensemble (Fine-tuned DeBERTa + EXP-08 XGBoost) + Macro-F1 Calibration ---
    xgb_ckpt = ckpt_dir / "exp08_full_xgboost.pkl"
    assert xgb_ckpt.exists(), f"Missing {xgb_ckpt}. Run Notebook 07 / EXP-08 first!"
    _, xgb_val_probs = predict_with_saved_pipeline(
        str(xgb_ckpt), val_claims, va_rerank, nli_rows=va_nli, use_multipliers=False
    )

    ens = find_best_ensemble_config(val_claims, xgb_val_probs, deb_out["val_probs"])
    m10 = ens["metrics"]
    tax10 = compute_taxonomy_breakdown(y_val, ens["val_preds"], tax_val)
    save_predictions_csv(pred_dir / "exp10_val_predictions.csv", val_claims, ens["val_preds"])
    save_predictions_csv(pred_dir / "dev_predictions.csv", val_claims, ens["val_preds"])

    frozen_cfg = {
        "w_deberta": ens["w_deberta"],
        "w_xgb": ens["w_xgb"],
        "mode": ens["mode"],
        "multipliers": ens["multipliers"],
        "val_macro_f1": ens["macro_f1"],
        "deberta_ckpt_dir": deb_out["checkpoint_dir"],
        "xgb_ckpt_path": str(xgb_ckpt),
        "top_k": top_k,
        "pool_size": pool_size,
    }
    atomic_write_json(ckpt_dir / "final_ensemble_config.json", frozen_cfg, indent=2)

    log_experiment(
        cfg,
        {
            "experiment_id": "EXP-10",
            "architecture": "Ensemble (Fine-tuned DeBERTa + EXP-08 XGBoost) + Macro-F1 Calibration",
            "models": f"{cfg['models']['nli']}(finetuned) + XGBoost(EXP-08)",
            "hyperparameters": {
                "w_deberta": ens["w_deberta"],
                "w_xgb": ens["w_xgb"],
                "mode": ens["mode"],
                "multipliers": ens["multipliers"],
            },
            "train_time_sec": deb_out["train_time_sec"],
            "inference_time_sec": deb_out["inference_time_sec"],
            "mrr_at_1": m_ret["mrr_at_1"],
            "mrr_at_5": m_ret["mrr_at_5"],
            "accuracy": m10["accuracy"],
            "true_f1": m10["true_f1"],
            "false_f1": m10["false_f1"],
            "conflicting_f1": m10["conflicting_f1"],
            "macro_f1": m10["macro_f1"],
            "notes": f"Frozen config saved to checkpoints/final_ensemble_config.json",
        },
    )
    print("EXP-10 Ensemble Val Metrics:", json.dumps(m10, indent=2))
    print("EXP-10 Taxonomy Breakdown:", json.dumps(tax10, indent=2))


if __name__ == "__main__":
    main()
