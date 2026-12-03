"""Run Phase 5: EXP-06 (Numerical), EXP-07 (NLI), and EXP-08 (Full Architecture + XGBoost/Comparison)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import train_aggregated_classifier
from src.evaluation import (
    compute_classification_metrics,
    compute_retrieval_mrr,
    compute_taxonomy_breakdown,
    log_experiment,
    save_predictions_csv,
)
from src.preprocessing import load_claims
from src.reasoning import run_nli_for_split
from src.utils import ensure_project_dirs, get_artifact_dir, get_data_file, get_gpu_info, load_config, set_seed
from src.utils.io import load_jsonl, read_json


def _load_reranked_or_rrf(cfg, split: str):
    rerank_dir = get_artifact_dir(cfg, "rerank_dir", create=True)
    pool_size = cfg["retrieval"]["rerank_pool_size"]
    rerank_path = rerank_dir / f"{split}_reranked_pool{pool_size}_top10.jsonl"
    if rerank_path.exists():
        rows = load_jsonl(rerank_path)
        by_idx = {r["claim_idx"]: r for r in rows}
        return [by_idx[i] for i in sorted(by_idx)], "reranked"

    ret_dir = get_artifact_dir(cfg, "retrieval_dir", create=True)
    claim_k = cfg["retrieval"]["claim_top_k"]
    rrf_path = ret_dir / f"{split}_hybrid_rrf_top{claim_k}.jsonl"
    assert rrf_path.exists(), f"Missing both {rerank_path} and {rrf_path}. Run Phase 4 first!"
    rows = load_jsonl(rrf_path)
    by_idx = {r["claim_idx"]: r for r in rows}
    return [by_idx[i] for i in sorted(by_idx)], "hybrid_rrf"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 reasoning & classification experiments.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--stage", choices=["numerical", "nli", "full", "all"], default="all")
    parser.add_argument("--benchmark-nli", type=int, default=0)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    set_seed(cfg["seed"])
    ensure_project_dirs(cfg)
    print("GPU Info:", json.dumps(get_gpu_info(), indent=2))

    train_claims = load_claims(cfg, "train", strip_forbidden_doc=True)
    val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
    test_claims = [] if args.skip_test else load_claims(cfg, "test", strip_forbidden_doc=True)
    y_val = [c["label"] for c in val_claims]
    tax_val = [c.get("taxonomy_label") for c in val_claims]

    tr_ret, ret_src = _load_reranked_or_rrf(cfg, "train")
    va_ret, _ = _load_reranked_or_rrf(cfg, "val")
    te_ret, _ = _load_reranked_or_rrf(cfg, "test") if test_claims else ([], "")

    val_ref_rows = read_json(get_data_file(cfg, "val_claims"))
    m_ret = compute_retrieval_mrr([[h["text"] for h in r.get("hits", [])] for r in va_ret], val_ref_rows, ks=(1, 5))

    ckpt_dir = get_artifact_dir(cfg, "checkpoints_dir", create=True)
    fb_path = ckpt_dir / "exp01_claim_only.pkl"
    fallback_ckpt = str(fb_path) if fb_path.exists() else None
    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=True)
    top_k = cfg["retrieval"]["final_top_k"]

    if args.stage in {"numerical", "all"}:
        print("\n=== Running EXP-06: Add Numerical & Temporal Reasoning ===")
        exp6 = train_aggregated_classifier(
            cfg,
            train_claims,
            tr_ret,
            val_claims,
            va_ret,
            train_nli=None,
            val_nli=None,
            include_numerical=True,
            model_type="xgboost",
            top_k=top_k,
            tune_thresholds_oof=False,
            fallback_ckpt=fallback_ckpt,
            save_name="exp06_numerical_xgb.pkl",
        )
        m6 = compute_classification_metrics(y_val, exp6["val_preds"])
        save_predictions_csv(pred_dir / "exp06_val_predictions.csv", val_claims, exp6["val_preds"])
        log_experiment(
            cfg,
            {
                "experiment_id": "EXP-06",
                "architecture": f"{ret_src} + Numerical/Temporal Reasoning + OOF TF-IDF + XGBoost",
                "models": f"bm25s + RRF + {cfg['models']['cross_encoder']} + Numerical + XGBoost",
                "hyperparameters": {"top_k": top_k, "tune_thresholds": False},
                "train_time_sec": exp6["train_time_sec"],
                "inference_time_sec": exp6["inference_time_sec"],
                "mrr_at_1": m_ret["mrr_at_1"],
                "mrr_at_5": m_ret["mrr_at_5"],
                "accuracy": m6["accuracy"],
                "true_f1": m6["true_f1"],
                "false_f1": m6["false_f1"],
                "conflicting_f1": m6["conflicting_f1"],
                "macro_f1": m6["macro_f1"],
                "notes": f"top_feat={exp6['feature_importances'][:5]}",
            },
        )
        print("EXP-06 Val Metrics:", json.dumps(m6, indent=2))

    if args.benchmark_nli > 0:
        print(f"\n=== Benchmarking NLI on {args.benchmark_nli} val claims ===")
        run_nli_for_split(cfg, "val", val_claims, va_ret, top_k=top_k, limit_claims=args.benchmark_nli)
        return

    if args.stage in {"nli", "full", "all"}:
        va_nli = run_nli_for_split(cfg, "val", val_claims, va_ret, top_k=top_k)
        tr_nli = run_nli_for_split(cfg, "train", train_claims, tr_ret, top_k=top_k)
        if test_claims:
            run_nli_for_split(cfg, "test", test_claims, te_ret, top_k=top_k)

    if args.stage in {"nli", "all"}:
        print("\n=== Running EXP-07: NLI Verification (without Numerical features) ===")
        exp7 = train_aggregated_classifier(
            cfg,
            train_claims,
            tr_ret,
            val_claims,
            va_ret,
            train_nli=tr_nli,
            val_nli=va_nli,
            include_numerical=False,
            model_type="xgboost",
            top_k=top_k,
            tune_thresholds_oof=False,
            fallback_ckpt=fallback_ckpt,
            save_name="exp07_nli_xgb.pkl",
        )
        m7 = compute_classification_metrics(y_val, exp7["val_preds"])
        save_predictions_csv(pred_dir / "exp07_val_predictions.csv", val_claims, exp7["val_preds"])
        log_experiment(
            cfg,
            {
                "experiment_id": "EXP-07",
                "architecture": f"{ret_src} + DeBERTa NLI + OOF TF-IDF + XGBoost",
                "models": f"bm25s + RRF + CrossEncoder + {cfg['models']['nli']} + XGBoost",
                "hyperparameters": {"top_k": top_k, "include_numerical": False},
                "train_time_sec": exp7["train_time_sec"],
                "inference_time_sec": exp7["inference_time_sec"],
                "mrr_at_1": m_ret["mrr_at_1"],
                "mrr_at_5": m_ret["mrr_at_5"],
                "accuracy": m7["accuracy"],
                "true_f1": m7["true_f1"],
                "false_f1": m7["false_f1"],
                "conflicting_f1": m7["conflicting_f1"],
                "macro_f1": m7["macro_f1"],
                "notes": f"top_feat={exp7['feature_importances'][:5]}",
            },
        )
        print("EXP-07 Val Metrics:", json.dumps(m7, indent=2))

    if args.stage in {"full", "all"}:
        print("\n=== Running EXP-08: Complete Architecture + XGBoost ===")
        exp8 = train_aggregated_classifier(
            cfg,
            train_claims,
            tr_ret,
            val_claims,
            va_ret,
            train_nli=tr_nli,
            val_nli=va_nli,
            include_numerical=True,
            model_type="xgboost",
            top_k=top_k,
            tune_thresholds_oof=True,
            fallback_ckpt=fallback_ckpt,
            save_name="exp08_full_xgboost.pkl",
        )
        m8_raw = compute_classification_metrics(y_val, exp8["val_preds_raw"])
        m8_tuned = compute_classification_metrics(y_val, exp8["val_preds_tuned"])
        best_preds = exp8["val_preds_tuned"] if m8_tuned["macro_f1"] >= m8_raw["macro_f1"] else exp8["val_preds_raw"]
        m8 = m8_tuned if m8_tuned["macro_f1"] >= m8_raw["macro_f1"] else m8_raw
        tax8 = compute_taxonomy_breakdown(y_val, best_preds, tax_val)

        save_predictions_csv(pred_dir / "exp08_val_predictions.csv", val_claims, best_preds)
        save_predictions_csv(pred_dir / "dev_predictions.csv", val_claims, best_preds)
        log_experiment(
            cfg,
            {
                "experiment_id": "EXP-08",
                "architecture": f"Complete Architecture ({ret_src} + Numerical + NLI + OOF Text + XGBoost)",
                "models": f"bm25s + RRF + CrossEncoder + Numerical + {cfg['models']['nli']} + XGBoost",
                "hyperparameters": {
                    "top_k": top_k,
                    "multipliers": exp8["multipliers"],
                    "raw_macro_f1": m8_raw["macro_f1"],
                    "tuned_macro_f1": m8_tuned["macro_f1"],
                },
                "train_time_sec": exp8["train_time_sec"],
                "inference_time_sec": exp8["inference_time_sec"],
                "mrr_at_1": m_ret["mrr_at_1"],
                "mrr_at_5": m_ret["mrr_at_5"],
                "accuracy": m8["accuracy"],
                "true_f1": m8["true_f1"],
                "false_f1": m8["false_f1"],
                "conflicting_f1": m8["conflicting_f1"],
                "macro_f1": m8["macro_f1"],
                "notes": f"oof_f1={exp8['oof_macro_f1']}; top_feat={exp8['feature_importances'][:5]}",
            },
        )
        print("EXP-08 Raw vs OOF-Tuned:", m8_raw["macro_f1"], "->", m8_tuned["macro_f1"])
        print("EXP-08 Best Val Metrics:", json.dumps(m8, indent=2))
        print("EXP-08 Taxonomy Breakdown:", json.dumps(tax8, indent=2))


if __name__ == "__main__":
    main()
