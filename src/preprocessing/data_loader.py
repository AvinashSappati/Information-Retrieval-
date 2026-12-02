"""Dataset loading, label normalization, claim-keyed alignment, and leakage prevention."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from src.utils.config import get_data_file
from src.utils.io import read_json

VALID_LABELS = ("True", "False", "Conflicting")


def normalize_label(raw_label: str) -> str:
    """Normalize verdict labels, mapping 'Half True/False' to 'Conflicting'."""
    cleaned = str(raw_label).strip()
    low = cleaned.lower()
    if low in {"conflicting", "half true/false"}:
        return "Conflicting"
    if low == "true":
        return "True"
    if low == "false":
        return "False"
    raise ValueError(f"Unexpected label value: {raw_label!r}")


def normalize_taxonomy(raw_taxonomy: Optional[str]) -> Optional[str]:
    """Strip trailing whitespace from taxonomy_label (e.g., 'temporal   ')."""
    if raw_taxonomy is None:
        return None
    cleaned = str(raw_taxonomy).strip().lower()
    return cleaned or None


def load_claims(
    cfg: Dict[str, Any],
    split: str,
    strip_forbidden_doc: bool = True,
) -> List[Dict[str, Any]]:
    """Load train, val, or test claims with stable indices and strict doc-field removal.

    Args:
        cfg: Loaded configuration dict.
        split: One of 'train', 'val', 'test'.
        strip_forbidden_doc: Must remain True for all modeling/inference to prevent answer leakage.
    """
    key_map = {"train": "train_claims", "val": "val_claims", "test": "test_claims"}
    if split not in key_map:
        raise ValueError(f"split must be one of {list(key_map)}, got {split!r}")

    raw_rows = read_json(get_data_file(cfg, key_map[split]))
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        item: Dict[str, Any] = {
            "claim_idx": idx,
            "claim": row["claim"],
        }
        if "label" in row:
            item["label"] = normalize_label(row["label"])
        if "taxonomy_label" in row:
            item["taxonomy_label"] = normalize_taxonomy(row.get("taxonomy_label"))
        for meta_key in ("crawled_date", "country_of_origin", "lang", "url", "label_original"):
            if meta_key in row:
                item[meta_key] = row[meta_key]
        if not strip_forbidden_doc and "doc" in row:
            item["doc"] = row["doc"]
        records.append(item)
    return records


def load_decomposed_questions_map(
    cfg: Dict[str, Any],
    split: str,
) -> Dict[str, Dict[str, Any]]:
    """Load decomposed sub-questions (and pre-mapped BM25 snippets if present) keyed by claim text.

    Always joins by claim string because validation evidence files do not share array order
    with val_claims_quantemp.json.
    """
    key_map = {"train": "train_decomp", "val": "val_decomp", "test": "test_decomp"}
    if split not in key_map:
        raise ValueError(f"split must be one of {list(key_map)}, got {split!r}")

    raw_rows = read_json(get_data_file(cfg, key_map[split]))
    by_claim: Dict[str, Dict[str, Any]] = {}
    for row in raw_rows:
        claim_text = row["claim"]
        questions: List[str] = []
        premapped_docs: List[str] = []
        if "evidences" in row:
            for ev in row["evidences"]:
                q = str(ev.get("questions", "")).strip()
                if q:
                    questions.append(q)
                for doc in ev.get("top_k_doc", []) or []:
                    if doc and doc not in premapped_docs:
                        premapped_docs.append(doc)
        elif "questions" in row:
            for q_obj in row["questions"]:
                q = str(q_obj.get("questions", "")).strip()
                if q:
                    questions.append(q)
        by_claim[claim_text] = {
            "questions": questions,
            "premapped_decomp_docs": premapped_docs,
        }
    return by_claim


def load_claim_only_evidence_map(
    cfg: Dict[str, Any],
    split: str,
) -> Dict[str, List[str]]:
    """Load pre-mapped claim-only BM25 snippets for train/val keyed by claim string."""
    key_map = {"train": "train_claimonly", "val": "val_claimonly"}
    if split not in key_map:
        raise ValueError(f"claim-only mapping only exists for train/val, got {split!r}")

    raw_rows = read_json(get_data_file(cfg, key_map[split]))
    by_claim: Dict[str, List[str]] = {}
    for row in raw_rows:
        docs: List[str] = []
        for ev in row.get("evidences", []):
            for doc in ev.get("top_k_doc", []) or []:
                if doc and doc not in docs:
                    docs.append(doc)
        by_claim[row["claim"]] = docs
    return by_claim


def attach_questions_and_metadata(
    claims: List[Dict[str, Any]],
    decomp_map: Dict[str, Dict[str, Any]],
    claimonly_map: Optional[Dict[str, List[str]]] = None,
) -> List[Dict[str, Any]]:
    """Attach decomposed questions (with original claim fallback) to each claim record."""
    enriched: List[Dict[str, Any]] = []
    for rec in claims:
        out = dict(rec)
        d_info = decomp_map.get(rec["claim"], {})
        questions = d_info.get("questions") or [rec["claim"]]
        out["questions"] = list(questions)
        if "premapped_decomp_docs" in d_info:
            out["premapped_decomp_docs"] = list(d_info["premapped_decomp_docs"])
        if claimonly_map is not None:
            out["premapped_claimonly_docs"] = list(claimonly_map.get(rec["claim"], []))
        enriched.append(out)
    return enriched


def load_corpus(
    cfg: Dict[str, Any],
    corpus_key: str = "corpus",
) -> Tuple[List[str], List[str], Dict[str, int]]:
    """Load the evidence corpus dictionary into aligned (doc_ids, doc_texts, id_to_pos)."""
    raw_corpus: Dict[str, str] = read_json(get_data_file(cfg, corpus_key))
    doc_ids = list(raw_corpus.keys())
    doc_texts = [raw_corpus[k] for k in doc_ids]
    id_to_pos = {doc_id: pos for pos, doc_id in enumerate(doc_ids)}
    return doc_ids, doc_texts, id_to_pos
