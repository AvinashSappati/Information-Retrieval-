"""Dataset integrity checks and exploratory summary reports."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict

from src.preprocessing.data_loader import (
    VALID_LABELS,
    attach_questions_and_metadata,
    load_claim_only_evidence_map,
    load_claims,
    load_corpus,
    load_decomposed_questions_map,
)


def inspect_all_splits(
    cfg: Dict[str, Any],
    include_corpus: bool = True,
) -> Dict[str, Any]:
    """Load train/val/test safely, validate alignment & labels, and return summary stats."""
    summary: Dict[str, Any] = {"splits": {}}

    for split in ("train", "val", "test"):
        claims = load_claims(cfg, split, strip_forbidden_doc=True)
        decomp = load_decomposed_questions_map(cfg, split)
        claimonly = load_claim_only_evidence_map(cfg, split) if split in {"train", "val"} else None
        joined = attach_questions_and_metadata(claims, decomp, claimonly)

        # Assertions
        assert all("doc" not in r for r in joined), f"Leakage risk: 'doc' field found in {split}"
        missing_decomp = sum(1 for r in claims if r["claim"] not in decomp)

        split_info: Dict[str, Any] = {
            "num_rows": len(joined),
            "unique_claims": len({r["claim"] for r in joined}),
            "missing_decomposed_questions": missing_decomp,
            "avg_questions_per_claim": round(
                sum(len(r["questions"]) for r in joined) / max(len(joined), 1), 3
            ),
        }
        if split in {"train", "val"}:
            labels = Counter(r["label"] for r in joined)
            bad_labels = set(labels.keys()) - set(VALID_LABELS)
            assert not bad_labels, f"Invalid normalized labels in {split}: {bad_labels}"
            split_info["label_counts"] = dict(labels)
            split_info["taxonomy_counts"] = dict(Counter(r.get("taxonomy_label") for r in joined))
            split_info["zero_claimonly_evidence"] = sum(
                1 for r in joined if not r.get("premapped_claimonly_docs")
            )
            split_info["zero_decomp_evidence"] = sum(
                1 for r in joined if not r.get("premapped_decomp_docs")
            )
        summary["splits"][split] = split_info

    if include_corpus:
        doc_ids, doc_texts, _ = load_corpus(cfg, "corpus")
        empty_docs = sum(1 for t in doc_texts if not str(t).strip())
        summary["corpus"] = {
            "num_documents": len(doc_ids),
            "empty_documents": empty_docs,
            "sample_doc_id": doc_ids[0] if doc_ids else None,
            "sample_doc_preview": doc_texts[0][:160] if doc_texts else None,
        }

    return summary
