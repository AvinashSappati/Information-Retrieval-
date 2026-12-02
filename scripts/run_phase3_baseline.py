"""Run Phase 3: Persistent BM25 indexing + EXP-01 (claim-only) + EXP-02 (claim-BM25 XGBoost)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import train_bm25_xgb_baseline, train_claim_only_baseline
from src.evaluation import (
    compute_classification_metrics,
    compute_retrieval_mrr,
    compute_taxonomy_breakdown,
    log_experiment,
    save_predictions_csv,
)
from src.preprocessing import load_claims
from src.retrieval import build_or_load_bm25_index, retrieve_split_claim_bm25
from src.utils import ensure_project_dirs, get_artifact_dir, get_data_file, load_config, set_seed
from src.utils.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 BM25 indexing and EXP-01/EXP-02 baselines.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--top-k-cache", type=int, default=50)
    parser.add_argument("--top-k-model", type=int, default=5)
    parser.add_argument("--force-reindex", action="store_true")
    parser.add_argument("--skip-test-retrieval", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    set_seed(cfg["seed"])
    ensure_project_dirs(cfg)
    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=True)

    train_claims = load_claims(cfg, "train", strip_forbidden_doc=True)
    val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
    y_val = [c["label"] for c in val_claims]
    tax_val = [c.get("taxonomy_label") for c in val_claims]

    # --- EXP-01: Claim-Only Classifier (Fallback) ---
    print("\n=== Running EXP-01: Claim-Only Classifier ===")
    exp1 = train_claim_only_baseline(cfg, train_claims, val_claims)
    m1 = compute_classification_metrics(y_val, exp1["val_preds"])
    save_predictions_csv(pred_dir / "exp01_val_predictions.csv", val_claims, exp1["val_preds"])
    log_experiment(
        cfg,
        {
            "experiment_id": "EXP-01",
            "architecture": "Claim-only TF-IDF + structural numerical features + Balanced LogReg",
            "models": "TfidfVectorizer(1,2) + LogisticRegression",
            "hyperparameters": {"max_features": 30000, "C": 1.0, "class_weight": "balanced"},
            "train_time_sec": exp1["train_time_sec"],
            "inference_time_sec": exp1["inference_time_sec"],
            "mrr_at_1": None,
            "mrr_at_5": None,
            "accuracy": m1["accuracy"],
            "true_f1": m1["true_f1"],
            "false_f1": m1["false_f1"],
            "conflicting_f1": m1["conflicting_f1"],
            "macro_f1": m1["macro_f1"],
            "notes": "Serves as zero-evidence fallback",
        },
    )
    print("EXP-01 Val Metrics:", json.dumps(m1, indent=2))

    # --- Persistent BM25 Indexing & Retrieval ---
    print("\n=== Building/Loading Persistent BM25 Index (426K docs) ===")
    retriever, doc_ids, doc_texts = build_or_load_bm25_index(cfg, force_rebuild=args.force_reindex)
    train_ret = retrieve_split_claim_bm25(
        cfg, "train", train_claims, retriever, doc_ids, doc_texts, top_k=args.top_k_cache
    )
    val_ret = retrieve_split_claim_bm25(
        cfg, "val", val_claims, retriever, doc_ids, doc_texts, top_k=args.top_k_cache
    )
    if not args.skip_test_retrieval:
        test_claims = load_claims(cfg, "test", strip_forbidden_doc=True)
        retrieve_split_claim_bm25(
            cfg, "test", test_claims, retriever, doc_ids, doc_texts, top_k=args.top_k_cache
        )

    # Offline silver-proxy retrieval evaluation on val ONLY (never leaked to features)
    val_ref_rows = read_json(get_data_file(cfg, "val_claims"))
    val_retrieved_texts = [[h["text"] for h in r.get("hits", [])] for r in val_ret]
    ret_metrics = compute_retrieval_mrr(val_retrieved_texts, val_ref_rows, ks=(1, 5))
    print("EXP-02 Claim-BM25 Retrieval Metrics (val silver proxy):", json.dumps(ret_metrics, indent=2))

    # --- EXP-02: Claim-Based BM25 + XGBoost Baseline ---
    print("\n=== Running EXP-02: Claim-Based BM25 + XGBoost ===")
    exp2 = train_bm25_xgb_baseline(
        cfg,
        train_claims,
        train_ret,
        val_claims,
        val_ret,
        top_k=args.top_k_model,
        fallback_ckpt=exp1["checkpoint_path"],
    )
    m2 = compute_classification_metrics(y_val, exp2["val_preds"])
    tax2 = compute_taxonomy_breakdown(y_val, exp2["val_preds"], tax_val)
    save_predictions_csv(pred_dir / "exp02_val_predictions.csv", val_claims, exp2["val_preds"])
    save_predictions_csv(pred_dir / "dev_predictions.csv", val_claims, exp2["val_preds"])
    log_experiment(
        cfg,
        {
            "experiment_id": "EXP-02",
            "architecture": "Claim-based BM25 (top-5) + OOF TF-IDF + overlap features + XGBoost",
            "models": "bm25s(lucene) + Tfidf/LogReg(OOF) + XGBClassifier",
            "hyperparameters": {
                "top_k_model": args.top_k_model,
                "n_estimators": 300,
                "max_depth": 4,
                "learning_rate": 0.05,
                "fallback_used": exp2["fallback_used"],
            },
            "train_time_sec": exp2["train_time_sec"],
            "inference_time_sec": exp2["inference_time_sec"],
            "mrr_at_1": ret_metrics["mrr_at_1"],
            "mrr_at_5": ret_metrics["mrr_at_5"],
            "accuracy": m2["accuracy"],
            "true_f1": m2["true_f1"],
            "false_f1": m2["false_f1"],
            "conflicting_f1": m2["conflicting_f1"],
            "macro_f1": m2["macro_f1"],
            "notes": f"fallback_used={exp2['fallback_used']}; silver_proxy={ret_metrics['relevance_methodology']}",
        },
    )
    print("EXP-02 Val Metrics:", json.dumps(m2, indent=2))
    print("EXP-02 Taxonomy Breakdown:", json.dumps(tax2, indent=2))


if __name__ == "__main__":
    main()
