"""Question-based BM25 retrieval and Reciprocal Rank Fusion (RRF) hybrid merging."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List, Sequence

from src.preprocessing.data_loader import attach_questions_and_metadata, load_decomposed_questions_map
from src.retrieval.bm25 import retrieve_queries_bm25
from src.utils.config import get_artifact_dir
from src.utils.io import append_jsonl, load_jsonl


def _aggregate_question_hits_rrf(
    per_question_hits: Sequence[Sequence[Dict[str, Any]]],
    rrf_k: int = 60,
    top_k: int = 50,
) -> List[Dict[str, Any]]:
    """Aggregate ranked lists across decomposed sub-questions using RRF."""
    scores: Dict[str, float] = defaultdict(float)
    meta: Dict[str, Dict[str, Any]] = {}

    for q_idx, hits in enumerate(per_question_hits):
        for h in hits:
            did = h["doc_id"]
            rank = int(h["rank"])
            scores[did] += 1.0 / (rrf_k + rank)
            if did not in meta:
                meta[did] = {
                    "doc_id": did,
                    "text": h["text"],
                    "best_question_rank": rank,
                    "best_question_bm25": float(h["score"]),
                    "question_hits": 1,
                    "matched_q_indices": [q_idx],
                }
            else:
                m = meta[did]
                m["best_question_rank"] = min(m["best_question_rank"], rank)
                m["best_question_bm25"] = max(m["best_question_bm25"], float(h["score"]))
                m["question_hits"] += 1
                m["matched_q_indices"].append(q_idx)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], meta[kv[0]]["best_question_rank"]))[:top_k]
    out: List[Dict[str, Any]] = []
    for new_rank, (did, rrf_sc) in enumerate(ranked, start=1):
        entry = dict(meta[did])
        entry["rank"] = new_rank
        entry["score"] = round(rrf_sc, 6)
        out.append(entry)
    return out


def retrieve_split_question_bm25(
    cfg: Dict[str, Any],
    split: str,
    claims: Sequence[Dict[str, Any]],
    retriever: Any,
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    question_top_k: int = 25,
    final_top_k: int = 50,
    rrf_k: int = 60,
    batch_size: int = 128,
    force_recompute: bool = False,
) -> List[Dict[str, Any]]:
    """Retrieve BM25 hits for each decomposed sub-question and aggregate per claim."""
    decomp_map = load_decomposed_questions_map(cfg, split)
    enriched = attach_questions_and_metadata(list(claims), decomp_map)

    cache_dir = get_artifact_dir(cfg, "retrieval_dir", create=True)
    cache_path = cache_dir / f"{split}_question_bm25_top{final_top_k}.jsonl"
    if force_recompute and cache_path.exists():
        cache_path.unlink()

    existing = load_jsonl(cache_path)
    by_idx: Dict[int, Dict[str, Any]] = {r["claim_idx"]: r for r in existing}
    pending = [c for c in enriched if c["claim_idx"] not in by_idx]

    if pending:
        print(
            f"[BM25 question | {split}] Resuming: {len(by_idx)} cached, "
            f"{len(pending)} remaining (batch_size={batch_size})."
        )
        t0 = time.time()
        for start in range(0, len(pending), batch_size):
            batch_claims = pending[start : start + batch_size]
            flat_queries: List[str] = []
            spans: List[tuple[int, int]] = []
            for c in batch_claims:
                qs = c.get("questions") or [c["claim"]]
                s = len(flat_queries)
                flat_queries.extend(qs)
                spans.append((s, len(flat_queries)))

            flat_hits = retrieve_queries_bm25(
                retriever,
                doc_ids,
                doc_texts,
                flat_queries,
                top_k=question_top_k,
                batch_size=256,
            )

            out_rows: List[Dict[str, Any]] = []
            for c, (s, e) in zip(batch_claims, spans):
                per_q = flat_hits[s:e]
                agg_hits = _aggregate_question_hits_rrf(per_q, rrf_k=rrf_k, top_k=final_top_k)
                row = {
                    "claim_idx": c["claim_idx"],
                    "claim": c["claim"],
                    "questions": c.get("questions", []),
                    "hits": agg_hits,
                    "per_question_hits": per_q,
                }
                out_rows.append(row)
                by_idx[c["claim_idx"]] = row
            append_jsonl(cache_path, out_rows)
        print(f"[BM25 question | {split}] Completed {len(pending)} claims in {time.time() - t0:.2f}s")
    else:
        print(f"[BM25 question | {split}] Loaded all {len(by_idx)} claims from cache {cache_path}")

    return [by_idx[c["claim_idx"]] for c in claims]


def fuse_claim_and_question_rrf(
    cfg: Dict[str, Any],
    split: str,
    claim_retrieval: Sequence[Dict[str, Any]],
    question_retrieval: Sequence[Dict[str, Any]],
    rrf_k: int = 60,
    claim_weight: float = 1.5,
    question_weight: float = 1.0,
    top_k: int = 50,
    force_recompute: bool = False,
) -> List[Dict[str, Any]]:
    """Combine Claim-BM25 and Question-BM25 lists using weighted Reciprocal Rank Fusion."""
    assert len(claim_retrieval) == len(question_retrieval)

    cache_dir = get_artifact_dir(cfg, "retrieval_dir", create=True)
    cache_path = cache_dir / f"{split}_hybrid_rrf_top{top_k}.jsonl"
    if force_recompute and cache_path.exists():
        cache_path.unlink()

    if cache_path.exists():
        cached = load_jsonl(cache_path)
        if len(cached) == len(claim_retrieval):
            print(f"[Hybrid RRF | {split}] Loaded all {len(cached)} claims from cache {cache_path}")
            by_idx = {r["claim_idx"]: r for r in cached}
            return [by_idx[r["claim_idx"]] for r in claim_retrieval]
        cache_path.unlink()

    t0 = time.time()
    fused_rows: List[Dict[str, Any]] = []
    for c_row, q_row in zip(claim_retrieval, question_retrieval):
        assert c_row["claim_idx"] == q_row["claim_idx"]
        scores: Dict[str, float] = defaultdict(float)
        meta: Dict[str, Dict[str, Any]] = {}

        for h in c_row.get("hits", []):
            did = h["doc_id"]
            rank = int(h["rank"])
            scores[did] += claim_weight / (rrf_k + rank)
            meta[did] = {
                "doc_id": did,
                "text": h["text"],
                "claim_bm25_rank": rank,
                "claim_bm25_score": float(h["score"]),
                "question_hit_count": 0,
                "best_question_rank": 999,
                "best_question_bm25": 0.0,
            }

        per_q = q_row.get("per_question_hits")
        q_lists = per_q if per_q is not None else [q_row.get("hits", [])]
        for q_hits in q_lists:
            for h in q_hits:
                did = h["doc_id"]
                rank = int(h["rank"])
                scores[did] += question_weight / (rrf_k + rank)
                if did not in meta:
                    meta[did] = {
                        "doc_id": did,
                        "text": h["text"],
                        "claim_bm25_rank": 999,
                        "claim_bm25_score": 0.0,
                        "question_hit_count": 1,
                        "best_question_rank": rank,
                        "best_question_bm25": float(h["score"]),
                    }
                else:
                    m = meta[did]
                    m["question_hit_count"] += 1
                    m["best_question_rank"] = min(m["best_question_rank"], rank)
                    m["best_question_bm25"] = max(m["best_question_bm25"], float(h["score"]))

        ranked = sorted(
            scores.items(),
            key=lambda kv: (-kv[1], meta[kv[0]]["claim_bm25_rank"], meta[kv[0]]["best_question_rank"]),
        )[:top_k]

        hits_out: List[Dict[str, Any]] = []
        for new_rank, (did, rrf_sc) in enumerate(ranked, start=1):
            entry = dict(meta[did])
            entry["rank"] = new_rank
            entry["score"] = round(rrf_sc, 6)
            entry["rrf_score"] = round(rrf_sc, 6)
            hits_out.append(entry)

        fused_rows.append(
            {
                "claim_idx": c_row["claim_idx"],
                "claim": c_row["claim"],
                "questions": q_row.get("questions", []),
                "hits": hits_out,
            }
        )

    append_jsonl(cache_path, fused_rows)
    print(f"[Hybrid RRF | {split}] Fused {len(fused_rows)} claims in {time.time() - t0:.2f}s")
    return fused_rows
