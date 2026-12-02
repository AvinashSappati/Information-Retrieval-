"""Classification (Macro-F1, per-class F1, taxonomy breakdown) and silver-proxy retrieval (MRR@K) metrics."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.preprocessing.data_loader import VALID_LABELS, normalize_label

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "they", "this", "to", "was", "were", "will", "with",
}


def _tokenize_alpha_num(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _ngrams(tokens: Sequence[str], n: int = 5) -> Set[Tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _content_tokens(text: str) -> Set[str]:
    return {t for t in _tokenize_alpha_num(text) if t not in _STOPWORDS and len(t) > 1}


def is_silver_relevant(
    passage_text: str,
    reference_doc: str,
    claim_text: str = "",
    ngram_size: int = 5,
    min_content_overlap: int = 12,
) -> bool:
    """Offline silver passage-relevance proxy for dev retrieval evaluation ONLY.

    Limitation: The dataset provides no human-annotated passage qrels. We therefore
    approximate relevance on validation by checking whether a retrieved corpus snippet
    shares either (a) an exact 5-gram with the validation claim's reference article (`doc`),
    or (b) >= 12 non-stopword tokens with `doc` (excluding trivial claim-only overlap).
    Never expose `doc` or this function as a model input or feature.
    """
    if not passage_text or not reference_doc:
        return False

    p_toks = _tokenize_alpha_num(passage_text)
    d_toks = _tokenize_alpha_num(reference_doc)
    if _ngrams(p_toks, ngram_size) & _ngrams(d_toks, ngram_size):
        return True

    p_content = _content_tokens(passage_text)
    d_content = _content_tokens(reference_doc)
    c_content = _content_tokens(claim_text) if claim_text else set()
    non_claim_overlap = (p_content & d_content) - c_content
    return len(non_claim_overlap) >= min_content_overlap


def compute_retrieval_mrr(
    retrieved_texts_per_claim: Sequence[Sequence[str]],
    reference_rows: Sequence[Dict[str, Any]],
    ks: Tuple[int, ...] = (1, 5),
) -> Dict[str, Any]:
    """Compute MRR@1, MRR@5, and Recall@K using the documented dev silver-relevance proxy."""
    assert len(retrieved_texts_per_claim) == len(reference_rows), (
        f"Length mismatch: {len(retrieved_texts_per_claim)} vs {len(reference_rows)}"
    )
    n = len(reference_rows)
    if n == 0:
        return {f"mrr_at_{k}": 0.0 for k in ks}

    rr_sums = {k: 0.0 for k in ks}
    hit_counts = {k: 0 for k in ks}
    max_k = max(ks)

    for docs, ref in zip(retrieved_texts_per_claim, reference_rows):
        ref_doc = ref.get("doc", "")
        claim = ref.get("claim", "")
        first_rel_rank: Optional[int] = None
        for rank, passage in enumerate(docs[:max_k], start=1):
            if is_silver_relevant(passage, ref_doc, claim):
                first_rel_rank = rank
                break
        for k in ks:
            if first_rel_rank is not None and first_rel_rank <= k:
                rr_sums[k] += 1.0 / first_rel_rank
                hit_counts[k] += 1

    metrics: Dict[str, Any] = {
        "num_queries": n,
        "relevance_methodology": "silver_proxy_5gram_or_12_nonclaim_content_tokens_vs_val_doc",
    }
    for k in ks:
        metrics[f"mrr_at_{k}"] = round(rr_sums[k] / n, 4)
        metrics[f"recall_at_{k}"] = round(hit_counts[k] / n, 4)
    return metrics


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = VALID_LABELS,
) -> Dict[str, Any]:
    """Compute Macro-F1, accuracy, per-class P/R/F1, and confusion matrix."""
    gold = [normalize_label(y) for y in y_true]
    pred = [normalize_label(y) for y in y_pred]
    assert len(gold) == len(pred), f"Length mismatch: {len(gold)} vs {len(pred)}"

    n = len(gold)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    cm = [[0 for _ in labels] for _ in labels]
    for g, p in zip(gold, pred):
        cm[label_to_idx[g]][label_to_idx[p]] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1_list: List[float] = []
    prec_list: List[float] = []
    rec_list: List[float] = []

    for i, lbl in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(len(labels)) if r != i)
        fn = sum(cm[i][c] for c in range(len(labels)) if c != i)
        support = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)

    correct = sum(cm[i][i] for i in range(len(labels)))
    return {
        "num_examples": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "macro_precision": round(sum(prec_list) / len(labels), 4),
        "macro_recall": round(sum(rec_list) / len(labels), 4),
        "macro_f1": round(sum(f1_list) / len(labels), 4),
        "true_f1": per_class["True"]["f1"],
        "false_f1": per_class["False"]["f1"],
        "conflicting_f1": per_class["Conflicting"]["f1"],
        "per_class": per_class,
        "labels": list(labels),
        "confusion_matrix": cm,
        "pred_distribution": dict(Counter(pred)),
    }


def compute_taxonomy_breakdown(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    taxonomies: Sequence[Optional[str]],
) -> Dict[str, Dict[str, Any]]:
    """Compute Macro-F1 and accuracy grouped by claim taxonomy_label."""
    groups: Dict[str, Tuple[List[str], List[str]]] = {}
    for g, p, tax in zip(y_true, y_pred, taxonomies):
        key = str(tax).strip().lower() if tax else "unknown"
        if key not in groups:
            groups[key] = ([], [])
        groups[key][0].append(g)
        groups[key][1].append(p)

    breakdown: Dict[str, Dict[str, Any]] = {}
    for key, (gs, ps) in sorted(groups.items()):
        m = compute_classification_metrics(gs, ps)
        breakdown[key] = {
            "count": m["num_examples"],
            "macro_f1": m["macro_f1"],
            "accuracy": m["accuracy"],
            "true_f1": m["true_f1"],
            "false_f1": m["false_f1"],
            "conflicting_f1": m["conflicting_f1"],
        }
    return breakdown
