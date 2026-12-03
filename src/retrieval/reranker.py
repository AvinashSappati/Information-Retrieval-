"""GPU-batched, resumable Cross-Encoder reranker with OOM recovery and Drive caching."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

from src.utils.config import get_artifact_dir
from src.utils.gpu import clear_gpu_memory, get_gpu_info
from src.utils.io import append_jsonl, load_jsonl


def load_cross_encoder(model_name: str, use_fp16: bool = True) -> Tuple[Any, Any, str]:
    """Load Cross-Encoder tokenizer and model on CUDA (fp16) if available, else CPU."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    except Exception as exc:
        print(f"[Reranker] Cache/safetensors load failed ({exc}); retrying with force_download=True, use_safetensors=False...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, force_download=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, force_download=True, use_safetensors=False
        )
    model.eval()
    model.to(device)
    if device == "cuda" and use_fp16:
        model.half()
    return tokenizer, model, device


def _score_pairs_batched(
    tokenizer: Any,
    model: Any,
    device: str,
    pairs: Sequence[Tuple[str, str]],
    batch_size: int = 64,
    max_length: int = 256,
    use_fp16: bool = True,
) -> List[float]:
    """Score (query, passage) pairs with dynamic padding and automatic CUDA OOM backoff."""
    import torch

    if not pairs:
        return []

    scores: List[float] = []
    idx = 0
    cur_bs = max(1, batch_size)

    with torch.inference_mode():
        while idx < len(pairs):
            batch = pairs[idx : idx + cur_bs]
            queries = [p[0] for p in batch]
            docs = [p[1] for p in batch]
            try:
                enc = tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                if device == "cuda" and use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(**enc).logits
                else:
                    logits = model(**enc).logits
                if logits.ndim == 2 and logits.shape[1] > 1:
                    batch_scores = logits[:, 1].detach().float().cpu().tolist()
                else:
                    batch_scores = logits.view(-1).detach().float().cpu().tolist()
                scores.extend(float(s) for s in batch_scores)
                idx += len(batch)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device == "cuda":
                    clear_gpu_memory()
                    if cur_bs > 8:
                        cur_bs = max(8, cur_bs // 2)
                        print(f"[Reranker OOM] Reducing batch_size to {cur_bs} and retrying...")
                    else:
                        print("[Reranker OOM] Falling back to CPU for remaining batches...")
                        model.float().to("cpu")
                        device = "cpu"
                        cur_bs = 16
                else:
                    raise

    return scores


def rerank_split_candidates(
    cfg: Dict[str, Any],
    split: str,
    candidate_rows: Sequence[Dict[str, Any]],
    pool_size: int = 50,
    keep_top_k: int = 10,
    batch_size: int | None = None,
    max_length: int = 256,
    checkpoint_every: int = 250,
    force_recompute: bool = False,
    limit_claims: int | None = None,
) -> List[Dict[str, Any]]:
    """Rerank top-pool_size candidates per claim using Cross-Encoder with resumable JSONL cache."""
    model_name = cfg["models"]["cross_encoder"]
    use_fp16 = bool(cfg["runtime"].get("fp16", True))
    bs = int(batch_size or cfg["runtime"].get("rerank_batch_size", 64))

    target_rows = list(candidate_rows[:limit_claims]) if limit_claims else list(candidate_rows)
    suffix = f"_limit{limit_claims}" if limit_claims else ""
    cache_dir = get_artifact_dir(cfg, "rerank_dir", create=True)
    cache_path = cache_dir / f"{split}_reranked_pool{pool_size}_top{keep_top_k}{suffix}.jsonl"

    if force_recompute and cache_path.exists():
        cache_path.unlink()

    existing = load_jsonl(cache_path)
    by_idx: Dict[int, Dict[str, Any]] = {r["claim_idx"]: r for r in existing}
    pending = [r for r in target_rows if r["claim_idx"] not in by_idx]

    if pending:
        print(
            f"[Reranker | {split}] Model={model_name} | {len(by_idx)} cached, "
            f"{len(pending)} remaining | pool={pool_size}, batch_size={bs}"
        )
        tokenizer, model, device = load_cross_encoder(model_name, use_fp16=use_fp16)
        t0 = time.time()
        processed_now = 0

        for start in range(0, len(pending), checkpoint_every):
            chunk = pending[start : start + checkpoint_every]
            pairs: List[Tuple[str, str]] = []
            spans: List[Tuple[int, int, List[Dict[str, Any]]]] = []
            for row in chunk:
                cands = (row.get("hits") or [])[:pool_size]
                s = len(pairs)
                for h in cands:
                    pairs.append((row["claim"], h["text"]))
                spans.append((s, len(pairs), cands))

            pair_scores = _score_pairs_batched(
                tokenizer,
                model,
                device,
                pairs,
                batch_size=bs,
                max_length=max_length,
                use_fp16=use_fp16,
            )

            out_rows: List[Dict[str, Any]] = []
            for row, (s, e, cands) in zip(chunk, spans):
                rescored = []
                for h, sc in zip(cands, pair_scores[s:e]):
                    entry = dict(h)
                    entry["pre_rerank_rank"] = int(h.get("rank", 0))
                    entry["rerank_score"] = round(float(sc), 6)
                    entry["score"] = round(float(sc), 6)
                    rescored.append(entry)
                rescored.sort(key=lambda x: -x["rerank_score"])
                for new_rank, entry in enumerate(rescored[:keep_top_k], start=1):
                    entry["rank"] = new_rank

                out_row = {
                    "claim_idx": row["claim_idx"],
                    "claim": row["claim"],
                    "hits": rescored[:keep_top_k],
                }
                out_rows.append(out_row)
                by_idx[row["claim_idx"]] = out_row

            append_jsonl(cache_path, out_rows)
            processed_now += len(chunk)
            elapsed = time.time() - t0
            rate = processed_now / max(elapsed, 1e-6)
            remaining = len(pending) - processed_now
            eta_sec = remaining / max(rate, 1e-6)
            gpu_stat = get_gpu_info()
            vram_msg = (
                f"{gpu_stat.get('vram_allocated_mb', 0):.0f}/{gpu_stat.get('vram_total_mb', 0):.0f} MB"
                if gpu_stat.get("cuda_available")
                else "CPU"
            )
            print(
                f"  [Reranker | {split}] processed={len(by_idx)}/{len(target_rows)} | "
                f"remaining={remaining} | VRAM={vram_msg} | elapsed={elapsed:.1f}s | ETA={eta_sec:.1f}s"
            )

        del model, tokenizer
        clear_gpu_memory()
    else:
        print(f"[Reranker | {split}] Loaded all {len(by_idx)} claims from cache {cache_path}")

    return [by_idx[r["claim_idx"]] for r in target_rows]
