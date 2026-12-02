"""Persistent BM25 indexing and batched retrieval over the 426K evidence corpus using bm25s."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.preprocessing.data_loader import load_corpus
from src.utils.config import get_artifact_dir
from src.utils.io import append_jsonl, atomic_write_json, load_jsonl, read_json


def _get_stemmer():
    try:
        import Stemmer  # PyStemmer

        return Stemmer.Stemmer("english")
    except ImportError:
        return None


def build_or_load_bm25_index(
    cfg: Dict[str, Any],
    force_rebuild: bool = False,
) -> Tuple[Any, List[str], List[str]]:
    """Build the BM25 index over final_english_corpus.json once and persist it to Drive/cache."""
    import bm25s

    index_dir = get_artifact_dir(cfg, "bm25_index_dir", create=True)
    doc_ids_path = index_dir / "doc_ids.json"
    params_path = index_dir / "bm25.params.json"
    # bm25s writes data.csc.index.npy / vocab.index.json etc.
    index_ready = doc_ids_path.exists() and (
        params_path.exists() or (index_dir / "params.index.json").exists()
    )

    doc_ids, doc_texts, _ = load_corpus(cfg, "corpus")

    if index_ready and not force_rebuild:
        t0 = time.time()
        retriever = bm25s.BM25.load(str(index_dir), mmap=True, load_corpus=False)
        saved_ids = read_json(doc_ids_path)
        assert len(saved_ids) == len(doc_ids), (
            f"Cached index size {len(saved_ids)} != corpus size {len(doc_ids)}"
        )
        print(f"Loaded persisted BM25 index ({len(saved_ids):,} docs) in {time.time() - t0:.2f}s")
        return retriever, saved_ids, doc_texts

    print(f"Building BM25 index over {len(doc_texts):,} documents (one-time)...")
    t0 = time.time()
    stemmer = _get_stemmer()
    corpus_tokens = bm25s.tokenize(
        doc_texts,
        stopwords="en",
        stemmer=stemmer,
        show_progress=True,
    )
    retriever = bm25s.BM25(method="lucene")
    retriever.index(corpus_tokens, show_progress=True)
    retriever.save(str(index_dir))
    atomic_write_json(doc_ids_path, doc_ids, indent=None)
    print(f"Built & saved BM25 index to {index_dir} in {time.time() - t0:.2f}s")
    return retriever, doc_ids, doc_texts


def retrieve_queries_bm25(
    retriever: Any,
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    queries: Sequence[str],
    top_k: int = 50,
    batch_size: int = 256,
) -> List[List[Dict[str, Any]]]:
    """Run batched BM25 retrieval and return ranked hit dicts per query."""
    import bm25s

    stemmer = _get_stemmer()
    all_hits: List[List[Dict[str, Any]]] = []

    for start in range(0, len(queries), batch_size):
        batch_q = [q.strip() if q else "" for q in queries[start : start + batch_size]]
        # Replace completely empty queries with a dummy non-matching placeholder
        safe_q = [q if q else "__empty_query__" for q in batch_q]
        q_tokens = bm25s.tokenize(safe_q, stopwords="en", stemmer=stemmer, show_progress=False)
        indices, scores = retriever.retrieve(q_tokens, k=top_k, show_progress=False)

        for i, q_orig in enumerate(batch_q):
            if not q_orig:
                all_hits.append([])
                continue
            row_hits: List[Dict[str, Any]] = []
            for rank_idx in range(indices.shape[1]):
                pos = int(indices[i, rank_idx])
                sc = float(scores[i, rank_idx])
                if sc <= 0.0 or pos < 0 or pos >= len(doc_ids):
                    continue
                row_hits.append(
                    {
                        "doc_id": doc_ids[pos],
                        "rank": len(row_hits) + 1,
                        "score": round(sc, 6),
                        "text": doc_texts[pos],
                    }
                )
            all_hits.append(row_hits)

    return all_hits


def retrieve_split_claim_bm25(
    cfg: Dict[str, Any],
    split: str,
    claims: Sequence[Dict[str, Any]],
    retriever: Any,
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    top_k: int = 50,
    batch_size: int = 256,
    force_recompute: bool = False,
) -> List[Dict[str, Any]]:
    """Retrieve and checkpoint top-K claim-based BM25 hits with resume support."""
    cache_dir = get_artifact_dir(cfg, "retrieval_dir", create=True)
    cache_path = cache_dir / f"{split}_claim_bm25_top{top_k}.jsonl"

    if force_recompute and cache_path.exists():
        cache_path.unlink()

    existing_rows = load_jsonl(cache_path)
    by_idx: Dict[int, Dict[str, Any]] = {r["claim_idx"]: r for r in existing_rows}
    pending = [c for c in claims if c["claim_idx"] not in by_idx]

    if pending:
        print(
            f"[BM25 claim-only | {split}] Resuming: {len(by_idx)} cached, "
            f"{len(pending)} remaining (batch_size={batch_size})."
        )
        t0 = time.time()
        for start in range(0, len(pending), batch_size):
            batch_claims = pending[start : start + batch_size]
            batch_queries = [c["claim"] for c in batch_claims]
            batch_hits = retrieve_queries_bm25(
                retriever, doc_ids, doc_texts, batch_queries, top_k=top_k, batch_size=batch_size
            )
            out_rows = []
            for c, hits in zip(batch_claims, batch_hits):
                row = {
                    "claim_idx": c["claim_idx"],
                    "claim": c["claim"],
                    "hits": hits,
                }
                out_rows.append(row)
                by_idx[c["claim_idx"]] = row
            append_jsonl(cache_path, out_rows)
        print(f"[BM25 claim-only | {split}] Completed {len(pending)} claims in {time.time() - t0:.2f}s")
    else:
        print(f"[BM25 claim-only | {split}] Loaded all {len(by_idx)} claims from cache {cache_path}")

    return [by_idx[c["claim_idx"]] for c in claims]
