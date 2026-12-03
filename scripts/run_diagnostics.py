"""Fast post-hoc diagnostics using cached Colab artifacts (no heavy retraining required)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification import (
    predict_with_saved_pipeline,
    train_aggregated_classifier,
    tune_macro_f1_multipliers,
)
from src.evaluation import (
    audit_codebase_for_leakage,
    compute_classification_metrics,
    compute_retrieval_mrr,
    compute_taxonomy_breakdown,
    mcnemar_test,
    paired_bootstrap_macro_f1,
)
from src.preprocessing import VALID_LABELS, load_claims
from src.reasoning import compute_numerical_features_for_claim
from src.utils import get_artifact_dir, get_data_file, load_config
from src.utils.io import atomic_write_json, load_jsonl, read_json


def _load_by_idx(path: Path) -> List[Dict[str, Any]]:
    by_idx = {r["claim_idx"]: r for r in load_jsonl(path)}
    return [by_idx[i] for i in sorted(by_idx)]


def _read_pred_csv(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(r["index"]))
    return [r["verdict"] for r in rows]


def _categorize_error(
    claim: str,
    gold: str,
    pred: str,
    hits: Sequence[Dict[str, Any]],
    nli_items: Sequence[Dict[str, Any]],
) -> str:
    """Heuristically categorize a validation error into interpretable research buckets."""
    if not hits:
        return "insufficient_evidence"
    num_vec = compute_numerical_features_for_claim(claim, hits, top_k=5)
    # Indices match NUMERICAL_FEATURE_NAMES in src/reasoning/numerical.py
    scale_mismatch = num_vec[15]
    content_recall_max = num_vec[20]
    year_conflict = num_vec[23]
    any_mismatch = num_vec[9]

    if content_recall_max < 0.25:
        return "retrieval_failure"
    if year_conflict > 0.0:
        return "temporal_mismatch"
    if scale_mismatch > 0.0 or any_mismatch > 0.0:
        return "numerical_reasoning_failure"

    if nli_items:
        ents = [float(x["entailment"]) for x in nli_items]
        cons = [float(x["contradiction"]) for x in nli_items]
        if max(ents) > 0.5 and max(cons) > 0.5:
            return "contradictory_evidence"
    if gold == "Conflicting" or pred == "Conflicting":
        return "conflicting_boundary_ambiguity"
    return "classifier_failure"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run research diagnostics on cached artifacts.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--run-clean-exp05b", action="store_true", help="Isolate EXP-05b on models.py stack.")
    parser.add_argument("--run-multiseed", action="store_true", help="Run 3-seed check on EXP-08 XGBoost.")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, drive_root=args.drive_root)
    ret_dir = get_artifact_dir(cfg, "retrieval_dir", create=False)
    rerank_dir = get_artifact_dir(cfg, "rerank_dir", create=False)
    nli_dir = get_artifact_dir(cfg, "nli_dir", create=False)
    feat_dir = get_artifact_dir(cfg, "features_dir", create=False)
    ckpt_dir = get_artifact_dir(cfg, "checkpoints_dir", create=False)
    pred_dir = get_artifact_dir(cfg, "predictions_dir", create=False)
    exp_dir = get_artifact_dir(cfg, "experiments_dir", create=True)

    report: Dict[str, Any] = {
        "leakage_audit": audit_codebase_for_leakage(ROOT),
    }

    val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
    y_val = [c["label"] for c in val_claims]
    tax_val = [c.get("taxonomy_label") for c in val_claims]
    val_ref_rows = read_json(get_data_file(cfg, "val_claims"))

    # 1. Retrieval Recall@5, @10, @20 + MRR@1, @5 across cached retrieval stages
    claim_k = cfg["retrieval"]["claim_top_k"]
    pool_size = cfg["retrieval"]["rerank_pool_size"]
    ret_stages = {
        "claim_bm25": ret_dir / f"val_claim_bm25_top{claim_k}.jsonl",
        "question_bm25": ret_dir / f"val_question_bm25_top{claim_k}.jsonl",
        "hybrid_rrf": ret_dir / f"val_hybrid_rrf_top{claim_k}.jsonl",
        "cross_encoder_reranked": rerank_dir / f"val_reranked_pool{pool_size}_top10.jsonl",
    }
    ret_summary: Dict[str, Any] = {}
    va_rerank = None
    for stage_name, path in ret_stages.items():
        if not path.exists():
            continue
        rows = _load_by_idx(path)
        if stage_name == "cross_encoder_reranked":
            va_rerank = rows
            ks = (1, 5, 10)
        else:
            ks = (1, 5, 10, 20)
        texts = [[h["text"] for h in r.get("hits", [])] for r in rows]
        ret_summary[stage_name] = compute_retrieval_mrr(texts, val_ref_rows, ks=ks)
    report["retrieval_metrics"] = ret_summary

    # 2. Per-class, Confusion Matrix, and Taxonomy Breakdown across cached val predictions
    cls_diag: Dict[str, Any] = {}
    preds_by_exp: Dict[str, List[str]] = {}
    for exp_id in ("EXP-01", "EXP-08", "EXP-09", "EXP-10"):
        p = pred_dir / f"{exp_id.lower().replace('-', '')}_val_predictions.csv"
        if p.exists():
            preds = _read_pred_csv(p)
            preds_by_exp[exp_id] = preds
            cls_diag[exp_id] = {
                "metrics": compute_classification_metrics(y_val, preds),
                "taxonomy_breakdown": compute_taxonomy_breakdown(y_val, preds, tax_val),
            }
    report["classification_diagnostics"] = cls_diag

    # 3. Paired statistical significance on val
    sig_diag: Dict[str, Any] = {}
    for a, b in (("EXP-01", "EXP-08"), ("EXP-08", "EXP-09"), ("EXP-09", "EXP-10"), ("EXP-01", "EXP-10")):
        if a in preds_by_exp and b in preds_by_exp:
            sig_diag[f"{a}_vs_{b}"] = {
                "bootstrap": paired_bootstrap_macro_f1(
                    y_val, preds_by_exp[a], preds_by_exp[b], n_bootstrap=args.n_bootstrap, seed=cfg["seed"]
                ),
                "mcnemar": mcnemar_test(y_val, preds_by_exp[a], preds_by_exp[b]),
            }
    report["statistical_significance"] = sig_diag

    # 4. Ensemble weight sweep on dev (DeBERTa vs XGBoost: 100/0, 75/25, 50/50, 25/75, 0/100)
    top_k = cfg["retrieval"]["final_top_k"]
    va_nli_path = nli_dir / f"val_nli_top{top_k}.jsonl"
    xgb_ckpt = ckpt_dir / "exp08_full_xgboost.pkl"
    deb_probs_path = feat_dir / "exp09_deberta_val_probs.json"
    va_nli = _load_by_idx(va_nli_path) if va_nli_path.exists() else None
    if va_rerank is not None and va_nli is not None and xgb_ckpt.exists() and deb_probs_path.exists():
        import numpy as np

        _, xgb_probs = predict_with_saved_pipeline(str(xgb_ckpt), val_claims, va_rerank, nli_rows=va_nli, use_multipliers=False)
        deb_probs = read_json(deb_probs_path)
        label_to_id = {lbl: i for i, lbl in enumerate(VALID_LABELS)}
        y_val_id = np.asarray([label_to_id[y] for y in y_val], dtype=np.int64)
        p_xgb = np.asarray(xgb_probs, dtype=np.float32)
        p_deb = np.asarray(deb_probs, dtype=np.float32)

        sweep = []
        for w_deb in (1.0, 0.75, 0.5, 0.25, 0.0):
            blend = w_deb * p_deb + (1.0 - w_deb) * p_xgb
            raw_preds = [VALID_LABELS[int(i)] for i in np.argmax(blend, axis=1)]
            m_raw = compute_classification_metrics(y_val, raw_preds)
            mults, _ = tune_macro_f1_multipliers(y_val_id, blend, n_rounds=3)
            cal_preds = [VALID_LABELS[int(i)] for i in np.argmax(blend * np.asarray(mults), axis=1)]
            m_cal = compute_classification_metrics(y_val, cal_preds)
            sweep.append({
                "deberta_weight": w_deb,
                "xgb_weight": round(1.0 - w_deb, 2),
                "raw_macro_f1": m_raw["macro_f1"],
                "calibrated_macro_f1": m_cal["macro_f1"],
                "calibrated_multipliers": mults,
                "true_f1": m_cal["true_f1"],
                "false_f1": m_cal["false_f1"],
                "conflicting_f1": m_cal["conflicting_f1"],
            })
        report["ensemble_weight_sweep"] = sweep

    # 5. Error analysis & qualitative examples on EXP-10 (or best available val predictions)
    best_exp_key = next((k for k in ("EXP-10", "EXP-09", "EXP-08") if k in preds_by_exp), None)
    if best_exp_key and va_rerank is not None:
        best_preds = preds_by_exp[best_exp_key]
        err_counts: Counter[str] = Counter()
        err_samples: List[Dict[str, Any]] = []
        success_samples: List[Dict[str, Any]] = []
        for i, (c, pred, ret) in enumerate(zip(val_claims, best_preds, va_rerank)):
            gold = c["label"]
            hits = ret.get("hits") or []
            nli_items = (va_nli[i].get("nli") or []) if va_nli is not None else []
            top1_text = hits[0]["text"][:200] if hits else ""
            if pred != gold:
                cat = _categorize_error(c["claim"], gold, pred, hits, nli_items)
                err_counts[cat] += 1
                if len(err_samples) < 80:
                    err_samples.append({
                        "claim_idx": c["claim_idx"],
                        "taxonomy": c.get("taxonomy_label"),
                        "gold": gold,
                        "pred": pred,
                        "error_category": cat,
                        "claim": c["claim"],
                        "top1_evidence": top1_text,
                    })
            elif len(success_samples) < 6 and gold in {"True", "Conflicting", "False"}:
                if not any(s["gold"] == gold and len(success_samples) < 3 for s in success_samples) or len(success_samples) < 6:
                    success_samples.append({
                        "claim_idx": c["claim_idx"],
                        "taxonomy": c.get("taxonomy_label"),
                        "gold": gold,
                        "pred": pred,
                        "claim": c["claim"],
                        "top1_evidence": top1_text,
                    })

        report["error_analysis"] = {
            "model": best_exp_key,
            "total_errors": sum(err_counts.values()),
            "category_counts": dict(err_counts),
            "qualitative_successes": success_samples[:5],
            "qualitative_failures": err_samples[:5],
        }
        err_csv = exp_dir / "error_analysis_sample.csv"
        with err_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["claim_idx", "taxonomy", "gold", "pred", "error_category", "claim", "top1_evidence"])
            w.writeheader()
            w.writerows(err_samples)

    # 6. Optional clean EXP-05b isolation & multi-seed XGBoost stability
    if (args.run_clean_exp05b or args.run_multiseed) and va_rerank is not None and va_nli is not None:
        train_claims = load_claims(cfg, "train", strip_forbidden_doc=True)
        tr_rerank = _load_by_idx(rerank_dir / f"train_reranked_pool{pool_size}_top10.jsonl")
        tr_nli = _load_by_idx(nli_dir / f"train_nli_top{top_k}.jsonl")
        fb = ckpt_dir / "exp01_claim_only.pkl"
        fb_ckpt = str(fb) if fb.exists() else None

        if args.run_clean_exp05b:
            t0 = time.time()
            out5b = train_aggregated_classifier(
                cfg, train_claims, tr_rerank, val_claims, va_rerank,
                train_nli=None, val_nli=None, include_numerical=False,
                model_type="xgboost", top_k=top_k, tune_thresholds_oof=False,
                fallback_ckpt=fb_ckpt, save_name="exp05b_clean_stack_xgb.pkl",
            )
            m5b = compute_classification_metrics(y_val, out5b["val_preds"])
            report["clean_exp05b_no_num_no_nli"] = {**m5b, "elapsed_sec": round(time.time() - t0, 2)}

        if args.run_multiseed:
            import statistics
            seed_runs = []
            for s in (42, 1024, 2025):
                cfg_s = dict(cfg)
                cfg_s["seed"] = s
                out_s = train_aggregated_classifier(
                    cfg_s, train_claims, tr_rerank, val_claims, va_rerank,
                    train_nli=tr_nli, val_nli=va_nli, include_numerical=True,
                    model_type="xgboost", top_k=top_k, tune_thresholds_oof=True,
                    fallback_ckpt=fb_ckpt, save_name=f"exp08_seed{s}.pkl",
                )
                ms_raw = compute_classification_metrics(y_val, out_s["val_preds_raw"])
                ms_tun = compute_classification_metrics(y_val, out_s["val_preds_tuned"])
                seed_runs.append({"seed": s, "raw_macro_f1": ms_raw["macro_f1"], "tuned_macro_f1": ms_tun["macro_f1"]})
            vals = [r["tuned_macro_f1"] for r in seed_runs]
            report["multiseed_exp08"] = {
                "runs": seed_runs,
                "mean_tuned_macro_f1": round(statistics.mean(vals), 4),
                "std_tuned_macro_f1": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            }

    out_json = exp_dir / "diagnostics_report.json"
    atomic_write_json(out_json, report, indent=2)
    print(f"Saved diagnostics report to {out_json}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
