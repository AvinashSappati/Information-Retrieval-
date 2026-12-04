"""Unit and integration tests for data safeguards, retrieval fusion, reasoning, and metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.classification import format_claim_evidence_input
from src.evaluation import (
    audit_codebase_for_leakage,
    compute_classification_metrics,
    compute_retrieval_mrr,
    compute_taxonomy_breakdown,
    mcnemar_test,
    paired_bootstrap_macro_f1,
    save_predictions_csv,
    validate_predictions_csv,
)
from src.preprocessing import (
    extract_claim_signals,
    load_claims,
    normalize_label,
    normalize_taxonomy,
)
from src.reasoning import (
    NLI_FEATURE_NAMES,
    NUMERICAL_FEATURE_NAMES,
    RETRIEVAL_FEATURE_NAMES,
    build_feature_matrix,
)
from src.reasoning.nli import _resolve_nli_label_indices
from src.retrieval.hybrid import _aggregate_question_hits_rrf, fuse_claim_and_question_rrf
from src.utils import load_config


class TestFactCheckerPipeline(unittest.TestCase):
    def test_label_and_taxonomy_normalization(self) -> None:
        self.assertEqual(normalize_label("Half True/False"), "Conflicting")
        self.assertEqual(normalize_label(" half true/false "), "Conflicting")
        self.assertEqual(normalize_label("conflicting"), "Conflicting")
        self.assertEqual(normalize_label("true"), "True")
        self.assertEqual(normalize_label("FALSE"), "False")
        self.assertEqual(normalize_taxonomy("temporal   "), "temporal")
        self.assertIsNone(normalize_taxonomy("   "))

    def test_claim_parser_scales_and_years(self) -> None:
        sig = extract_claim_signals("35,000 crore LED bulbs and 50% growth in 2019.")
        self.assertEqual(sig["quantities"], [350000000000.0, 50.0])
        self.assertEqual(sig["years"], [2019])
        self.assertTrue(sig["has_percentage"])

    def test_rrf_aggregation_and_hybrid_fusion(self) -> None:
        agg = _aggregate_question_hits_rrf(
            [
                [{"doc_id": "d1", "rank": 1, "score": 10.0, "text": "t1"}, {"doc_id": "d2", "rank": 2, "score": 8.0, "text": "t2"}],
                [{"doc_id": "d2", "rank": 1, "score": 11.0, "text": "t2"}, {"doc_id": "d3", "rank": 2, "score": 7.0, "text": "t3"}],
            ],
            rrf_k=60,
            top_k=5,
        )
        self.assertEqual(agg[0]["doc_id"], "d2")
        self.assertEqual(agg[0]["question_hits"], 2)

        with tempfile.TemporaryDirectory() as td:
            cfg = load_config("configs/default.json", drive_root=td)
            c_ret = [{"claim_idx": 0, "claim": "c0", "hits": [{"doc_id": "d1", "rank": 1, "score": 10.0, "text": "t1"}]}]
            q_ret = [
                {
                    "claim_idx": 0,
                    "claim": "c0",
                    "questions": ["q1"],
                    "hits": agg,
                    "per_question_hits": [
                        [{"doc_id": "d1", "rank": 1, "score": 10.0, "text": "t1"}],
                        [{"doc_id": "d2", "rank": 1, "score": 11.0, "text": "t2"}],
                    ],
                }
            ]
            fused = fuse_claim_and_question_rrf(cfg, "val", c_ret, q_ret, rrf_k=60, top_k=5)
            self.assertEqual(len(fused), 1)
            self.assertEqual(fused[0]["hits"][0]["doc_id"], "d1")

    def test_numerical_and_nli_feature_aggregation(self) -> None:
        deb_map = _resolve_nli_label_indices({0: "entailment", 1: "neutral", 2: "contradiction"})
        self.assertEqual(deb_map, {"entailment": 0, "neutral": 1, "contradiction": 2})

        claims = [
            {"claim_idx": 0, "claim": "Nirmala Sitharaman distributed 35,000 crore LED bulbs in 2019."},
            {"claim_idx": 1, "claim": "Greenfield planted 50,000 trees in 2022."},
        ]
        ret = [
            {"claim_idx": 0, "hits": [{"doc_id": "1", "rerank_score": 5.2, "score": 5.2, "rank": 1, "text": "She said 35 crore LED bulbs were distributed in 2019, not 35000 crore."}]},
            {"claim_idx": 1, "hits": [{"doc_id": "2", "rerank_score": 7.5, "score": 7.5, "rank": 1, "text": "Greenfield planted 50,000 trees in 2022."}]},
        ]
        nli = [
            {"claim_idx": 0, "nli": [{"entailment": 0.02, "neutral": 0.05, "contradiction": 0.93, "rerank_score": 5.2}]},
            {"claim_idx": 1, "nli": [{"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01, "rerank_score": 7.5}]},
        ]
        mat, names, _ = build_feature_matrix(claims, ret, nli_rows=nli, include_numerical=True, top_k=5)
        expected_dim = len(RETRIEVAL_FEATURE_NAMES) + len(NUMERICAL_FEATURE_NAMES) + len(NLI_FEATURE_NAMES)
        self.assertEqual(len(names), expected_dim)
        d0 = dict(zip(names, mat[0]))
        d1 = dict(zip(names, mat[1]))
        self.assertEqual(d0["scale_power10_mismatch"], 1.0)
        self.assertGreaterEqual(d0["negation_cue_top1"], 1.0)
        self.assertEqual(d1["any_exact_num_match"], 1.0)
        self.assertEqual(d1["top1_entail"], 0.95)

    def test_deberta_formatting_and_fallback(self) -> None:
        premise, hypothesis = format_claim_evidence_input("claim", [{"text": "first"}, {"text": "second"}], top_k=5)
        self.assertEqual(hypothesis, "claim")
        self.assertIn("[1] first", premise)
        self.assertIn("[2] second", premise)
        empty_premise, empty_hyp = format_claim_evidence_input("claim", [], top_k=5)
        self.assertEqual(empty_premise, "No retrieved evidence available.")
        self.assertEqual(empty_hyp, "claim")

    def test_metrics_significance_and_prediction_csv(self) -> None:
        m = compute_classification_metrics(["True", "False", "Half True/False"], ["True", "False", "Conflicting"])
        self.assertEqual(m["macro_f1"], 1.0)
        tax = compute_taxonomy_breakdown(["True", "False"], ["True", "False"], ["statistical", "temporal"])
        self.assertIn("statistical", tax)
        m_ret = compute_retrieval_mrr(
            [["irrelevant", "exact shared five gram sequence match"]],
            [{"claim": "c", "doc": "exact shared five gram sequence match plus details"}],
        )
        self.assertEqual(m_ret["mrr_at_5"], 0.5)

        y = ["True", "False", "Conflicting"] * 15
        pa = ["False", "False", "Conflicting"] * 15
        boot = paired_bootstrap_macro_f1(y, pa, y, n_bootstrap=100, seed=42)
        mcn = mcnemar_test(y, pa, y)
        self.assertGreater(boot["diff_b_minus_a"], 0.0)
        self.assertLess(mcn["p_value"], 0.01)

        with tempfile.TemporaryDirectory() as td:
            claims = [{"claim_idx": 0, "claim": "c0"}, {"claim_idx": 1, "claim": "c1"}]
            p = Path(td) / "preds.csv"
            save_predictions_csv(p, claims, ["True", "Conflicting"])
            v = validate_predictions_csv(p, expected_rows=2, expected_claims=["c0", "c1"])
            self.assertTrue(v["valid"])

    def test_anti_leakage_audit_and_local_dataset_integration(self) -> None:
        audit = audit_codebase_for_leakage(".")
        self.assertTrue(audit["clean"], audit)
        cfg = load_config("configs/default.json")
        val_path = Path(cfg["resolved"]["data_dir"]) / cfg["paths"]["files"]["val_claims"]
        if val_path.exists():
            val_claims = load_claims(cfg, "val", strip_forbidden_doc=True)
            self.assertEqual(len(val_claims), 3084)
            self.assertTrue(all("doc" not in r for r in val_claims))


if __name__ == "__main__":
    unittest.main()
