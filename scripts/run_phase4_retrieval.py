"""Run Phase 4: EXP-03 (Question BM25), EXP-04 (Hybrid RRF), and EXP-05 (Cross-Encoder Reranking)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import train_bm25_xgb_baseline
from src.evaluation import (
    compute_classification_metrics,
    compute_retrieval_mrr,
    log_experiment,
    save_predictions_csv,
)
from src.preprocessing import load_claims
from src.retrieval import (
    build_or_load_bm25_index,
    fuse_claim_and_question_rrf,
    rerank_split_candidates,
    retrieve_split_claim_bm25,
    retrieve_split_question_bm25,
)
from src.utils import ensure_project_dirs, get_artifact_dir, get_data_file, get_gpu_info, load_config, set_seed
from src.utils.io import read_json


def _evaluate_and_log(
    cfg,
    exp_id: str,
    arch: str,
    models: str,
    hyperparams: dict,
    train_claims,
    train_ret,
    val_claims,
    val_ret,
    val_ref_rows,
    fallback_ckpt: str | None,
    pred_filename: str,
) -> dict:
    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=True)
    y_val = [c["label"] for c in val_claims]
    val_texts = [[h["text"] for h in r.get("hits", [])] for r in val_ret]
    ret_m = compute_retrieval_mrr(val_texts, val_ref_rows, ks=(1, 5))

    clf_out = train_bm25_xgb_baseline(
        cfg,
        train_claims,
        train_ret,
        val_claims,
        val_ret,
        top_k=cfg["retrieval"]["final_top_k"],
        fallback_ckpt=fallback_ckpt,
        save_name=f"{exp_id.lower()}_xgb.pkl",
    )
    cls_m = compute_classification_metrics(y_val, clf_out["val_preds"])
    save_predictions_csv(pred_dir / pred_filename, val_claims, clf_out["val_preds"])

    log_experiment(
        cfg,
        {
            "experiment_id": exp_id,
            "architecture": arch,
            "models": models,
            "hyperparameters": hyperparams,
            "train_time_sec": clf_out["train_time_sec"],
            "inference_time_sec": clf_out["inference_time_sec"],
            "mrr_at_1": ret_m["mrr_at_1"],
            "mrr_at_5": ret_m["mrr_at_5"],
            "accuracy": cls_m["accuracy"],
            "true_f1": cls_m["true_f1"],
            "false_f1": cls_m["false_f1"],
            "conflicting_f1": cls_m["conflicting_f1"],
            "macro_f1": cls_m["macro_f1"],
            "notes": f"fallback_used={clf_out['fallback_used']}; recall@5={ret_m['recall_at_5']}",
        },
    )
    print(f"=== {exp_id} Retrieval ===", json.dumps(ret_m, indent=2))
    print(f"=== {exp_id} Classification ===", json.dumps(cls_m, indent=2))
    return {"retrieval": ret_m, "classification": cls_m}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 retrieval experiments (EXP-03 to EXP-05).")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--stage", choices=["hybrid", "rerank", "all"], default="all")
    parser.add_argument("--benchmark-rerank", type=int, default=0, help="Benchmark reranker on N val claims only.")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    set_seed(cfg["seed"])
    ensure_project_dirs(cfg)
    print("GPU Info:", json.dumps(get_gpu_info(), indent=2))

    ckpt_dir = get_artifact_dir(cfg, "checkpoints_dir", create=True)
    fb_path = ckpt_dir / "exp01_claim_only.pkl"
    fallback_ckpt = str(fb_path) if fb_path.exists() else None

    train_claims = load_claims(cfg, "train", strip_forbidden_doc=True)
    val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
    test_claims = [] if args.skip_test else load_claims(cfg, "test", strip_forbidden_doc=True)
    val_ref_rows = read_json(get_data_file(cfg, "val_claims"))

    retriever, doc_ids, doc_texts = build_or_load_bm25_index(cfg)
    claim_top_k = cfg["retrieval"]["claim_top_k"]
    q_top_k = cfg["retrieval"]["question_top_k"]
    rrf_k = cfg["retrieval"]["rrf_k"]
    pool_size = cfg["retrieval"]["rerank_pool_size"]

    tr_claim_ret = retrieve_split_claim_bm25(cfg, "train", train_claims, retriever, doc_ids, doc_texts, top_k=claim_top_k)
    va_claim_ret = retrieve_split_claim_bm25(cfg, "val", val_claims, retriever, doc_ids, doc_texts, top_k=claim_top_k)
    te_claim_ret = (
        retrieve_split_claim_bm25(cfg, "test", test_claims, retriever, doc_ids, doc_texts, top_k=claim_top_k)
        if test_claims
        else []
    )

    tr_q_ret = retrieve_split_question_bm25(
        cfg, "train", train_claims, retriever, doc_ids, doc_texts, question_top_k=q_top_k, final_top_k=claim_top_k, rrf_k=rrf_k
    )
    va_q_ret = retrieve_split_question_bm25(
        cfg, "val", val_claims, retriever, doc_ids, doc_texts, question_top_k=q_top_k, final_top_k=claim_top_k, rrf_k=rrf_k
    )
    te_q_ret = (
        retrieve_split_question_bm25(
            cfg, "test", test_claims, retriever, doc_ids, doc_texts, question_top_k=q_top_k, final_top_k=claim_top_k, rrf_k=rrf_k
        )
        if test_claims
        else []
    )

    if args.stage in {"hybrid", "all"}:
        _evaluate_and_log(
            cfg,
            "EXP-03",
            "Question-based BM25 (RRF over decomposed questions) + XGBoost",
            "bm25s(lucene) + Tfidf/LogReg(OOF) + XGBClassifier",
            {"question_top_k": q_top_k, "rrf_k": rrf_k, "top_k_model": cfg["retrieval"]["final_top_k"]},
            train_claims,
            tr_q_ret,
            val_claims,
            va_q_ret,
            val_ref_rows,
            fallback_ckpt,
            "exp03_val_predictions.csv",
        )

    tr_rrf = fuse_claim_and_question_rrf(cfg, "train", tr_claim_ret, tr_q_ret, rrf_k=rrf_k, top_k=claim_top_k)
    va_rrf = fuse_claim_and_question_rrf(cfg, "val", va_claim_ret, va_q_ret, rrf_k=rrf_k, top_k=claim_top_k)
    te_rrf = (
        fuse_claim_and_question_rrf(cfg, "test", te_claim_ret, te_q_ret, rrf_k=rrf_k, top_k=claim_top_k)
        if test_claims
        else []
    )

    if args.stage in {"hybrid", "all"}:
        _evaluate_and_log(
            cfg,
            "EXP-04",
            "Hybrid BM25 (Claim + Question RRF fusion) + XGBoost",
            "bm25s(lucene) + RRF + Tfidf/LogReg(OOF) + XGBClassifier",
            {"claim_weight": 1.5, "question_weight": 1.0, "rrf_k": rrf_k, "top_k_model": cfg["retrieval"]["final_top_k"]},
            train_claims,
            tr_rrf,
            val_claims,
            va_rrf,
            val_ref_rows,
            fallback_ckpt,
            "exp04_val_predictions.csv",
        )

    if args.benchmark_rerank > 0:
        print(f"\n=== Benchmarking Cross-Encoder Reranker on {args.benchmark_rerank} val claims ===")
        rerank_split_candidates(cfg, "val", va_rrf, pool_size=pool_size, keep_top_k=10, limit_claims=args.benchmark_rerank)
        return

    if args.stage in {"rerank", "all"}:
        va_rerank = rerank_split_candidates(cfg, "val", va_rrf, pool_size=pool_size, keep_top_k=10)
        tr_rerank = rerank_split_candidates(cfg, "train", tr_rrf, pool_size=pool_size, keep_top_k=10)
        if test_claims:
            rerank_split_candidates(cfg, "test", te_rrf, pool_size=pool_size, keep_top_k=10)

        _evaluate_and_log(
            cfg,
            "EXP-05",
            "Hybrid BM25 (RRF) + Cross-Encoder Reranker + XGBoost",
            f"bm25s + RRF + {cfg['models']['cross_encoder']} + XGBClassifier",
            {"pool_size": pool_size, "keep_top_k": 10, "top_k_model": cfg["retrieval"]["final_top_k"]},
            train_claims,
            tr_rerank,
            val_claims,
            va_rerank,
            val_ref_rows,
            fallback_ckpt,
            "exp05_val_predictions.csv",
        )


if __name__ == "__main__":
    main()
