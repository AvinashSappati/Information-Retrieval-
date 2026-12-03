"""Claim-level feature aggregation combining retrieval, numerical/temporal, and NLI signals."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.reasoning.numerical import NUMERICAL_FEATURE_NAMES, compute_numerical_features_for_claim

RETRIEVAL_FEATURE_NAMES = [
    "has_evidence",
    "num_hits",
    "top1_score",
    "top3_mean_score",
    "top5_mean_score",
    "score_gap_1_2",
    "score_std",
    "best_pre_rerank_rank",
    "top1_pre_rerank_rank",
    "mean_question_hits",
    "max_question_hits",
    "top1_claim_bm25_score",
    "top1_rrf_score",
]

NLI_FEATURE_NAMES = [
    "top1_entail",
    "top1_neutral",
    "top1_contradict",
    "max_entail",
    "mean_entail",
    "weighted_entail",
    "max_contradict",
    "mean_contradict",
    "weighted_contradict",
    "min_neutral",
    "mean_neutral",
    "entail_x_contradict",
    "conflict_balance_min",
    "entail_minus_contradict_top1",
    "entail_minus_contradict_mean",
    "entail_minus_contradict_max",
    "num_entailed_gt_05",
    "num_contradicted_gt_05",
    "top1_abs_margin",
    "top1_nli_entropy",
]


def _softmax(xs: Sequence[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(max(min(x - m, 20.0), -20.0)) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _entropy(probs: Sequence[float]) -> float:
    return -sum(p * math.log(max(p, 1e-9)) for p in probs)


def _extract_retrieval_features(hits: Sequence[Dict[str, Any]], top_k: int = 5) -> List[float]:
    top_hits = list(hits[:top_k])
    if not top_hits:
        return [0.0] * len(RETRIEVAL_FEATURE_NAMES)

    scores = [float(h.get("rerank_score", h.get("score", 0.0))) for h in top_hits]
    mean_sc = sum(scores) / len(scores)
    std_sc = math.sqrt(sum((s - mean_sc) ** 2 for s in scores) / len(scores))
    pre_ranks = [float(h.get("pre_rerank_rank", h.get("rank", 99))) for h in top_hits]
    q_hits = [float(h.get("question_hits", h.get("question_hit_count", 0))) for h in top_hits]

    return [
        1.0,
        float(len(top_hits)),
        scores[0],
        sum(scores[:3]) / min(len(scores), 3),
        mean_sc,
        (scores[0] - scores[1]) if len(scores) >= 2 else scores[0],
        std_sc,
        min(pre_ranks),
        pre_ranks[0],
        sum(q_hits) / len(q_hits),
        max(q_hits),
        float(top_hits[0].get("claim_bm25_score", 0.0)),
        float(top_hits[0].get("rrf_score", 0.0)),
    ]


def _extract_nli_features(nli_items: Sequence[Dict[str, Any]], top_k: int = 5) -> List[float]:
    items = list(nli_items[:top_k])
    if not items:
        return [0.0] * len(NLI_FEATURE_NAMES)

    ents = [float(x["entailment"]) for x in items]
    neus = [float(x["neutral"]) for x in items]
    cons = [float(x["contradiction"]) for x in items]
    r_scores = [float(x.get("rerank_score", 0.0)) for x in items]
    weights = _softmax(r_scores)

    w_ent = sum(w * e for w, e in zip(weights, ents))
    w_con = sum(w * c for w, c in zip(weights, cons))
    max_ent = max(ents)
    max_con = max(cons)
    mean_ent = sum(ents) / len(ents)
    mean_con = sum(cons) / len(cons)
    diffs = [e - c for e, c in zip(ents, cons)]

    return [
        ents[0],
        neus[0],
        cons[0],
        max_ent,
        mean_ent,
        w_ent,
        max_con,
        mean_con,
        w_con,
        min(neus),
        sum(neus) / len(neus),
        max_ent * max_con,
        min(max_ent, max_con),
        diffs[0],
        sum(diffs) / len(diffs),
        max(diffs),
        float(sum(1 for e in ents if e > 0.5)),
        float(sum(1 for c in cons if c > 0.5)),
        abs(ents[0] - cons[0]),
        _entropy([ents[0], neus[0], cons[0]]),
    ]


def build_feature_matrix(
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    nli_rows: Optional[Sequence[Dict[str, Any]]] = None,
    include_numerical: bool = True,
    top_k: int = 5,
) -> Tuple[List[List[float]], List[str], List[str]]:
    """Aggregate per-claim retrieval, numerical/temporal, and NLI features plus evidence strings."""
    assert len(claims) == len(retrieval_rows)
    if nli_rows is not None:
        assert len(claims) == len(nli_rows)

    feature_names = list(RETRIEVAL_FEATURE_NAMES)
    if include_numerical:
        feature_names.extend(NUMERICAL_FEATURE_NAMES)
    if nli_rows is not None:
        feature_names.extend(NLI_FEATURE_NAMES)

    matrix: List[List[float]] = []
    ev_texts: List[str] = []

    for i, (c, r) in enumerate(zip(claims, retrieval_rows)):
        hits = (r.get("hits") or [])[:top_k]
        row_vec = _extract_retrieval_features(hits, top_k=top_k)
        if include_numerical:
            row_vec.extend(compute_numerical_features_for_claim(c["claim"], hits, top_k=top_k))
        if nli_rows is not None:
            row_vec.extend(_extract_nli_features(nli_rows[i].get("nli") or [], top_k=top_k))

        matrix.append(row_vec)
        ev_texts.append(" [SEP] ".join(h.get("text", "") for h in hits))

    return matrix, feature_names, ev_texts
