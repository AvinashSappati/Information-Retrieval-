"""GPU-batched, resumable NLI verification with dynamic label mapping and OOM recovery."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

from src.utils.config import get_artifact_dir
from src.utils.gpu import clear_gpu_memory, get_gpu_info
from src.utils.io import append_jsonl, load_jsonl


def _resolve_nli_label_indices(id2label: Dict[Any, str]) -> Dict[str, int]:
    """Map model output logits dynamically to canonical entailment/neutral/contradiction indices."""
    mapping: Dict[str, int] = {}
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        low = str(raw_name).strip().lower()
        if "entail" in low:
            mapping["entailment"] = idx
        elif "contradict" in low:
            mapping["contradiction"] = idx
        elif "neutral" in low:
            mapping["neutral"] = idx
    assert len(mapping) == 3, f"Could not resolve 3 NLI labels from id2label={id2label}"
    return mapping


def load_nli_model(model_name: str, use_fp16: bool = True) -> Tuple[Any, Any, str, Dict[str, int]]:
    """Load NLI tokenizer, model, device, and canonical label index map."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    except Exception as exc:
        print(f"[NLI] Cache/safetensors load failed ({exc}); retrying with force_download=True, use_safetensors=False...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, force_download=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, force_download=True, use_safetensors=False
        )
    model.eval()
    model.to(device)
    if device == "cuda" and use_fp16:
        model.half()

    label_map = _resolve_nli_label_indices(model.config.id2label)
    return tokenizer, model, device, label_map


def _predict_nli_pairs_batched(
    tokenizer: Any,
    model: Any,
    device: str,
    label_map: Dict[str, int],
    pairs: Sequence[Tuple[str, str]],
    batch_size: int = 32,
    max_length: int = 384,
    use_fp16: bool = True,
) -> List[Dict[str, float]]:
    """Score (premise=evidence, hypothesis=claim) pairs returning NLI probabilities."""
    import torch

    if not pairs:
        return []

    results: List[Dict[str, float]] = []
    idx = 0
    cur_bs = max(1, batch_size)
    e_idx = label_map["entailment"]
    n_idx = label_map["neutral"]
    c_idx = label_map["contradiction"]

    with torch.inference_mode():
        while idx < len(pairs):
            batch = pairs[idx : idx + cur_bs]
            premises = [p[0] for p in batch]
            hypotheses = [p[1] for p in batch]
            try:
                enc = tokenizer(
                    premises,
                    hypotheses,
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
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for row_p in probs:
                    results.append(
                        {
                            "entailment": round(float(row_p[e_idx]), 6),
                            "neutral": round(float(row_p[n_idx]), 6),
                            "contradiction": round(float(row_p[c_idx]), 6),
                        }
                    )
                idx += len(batch)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device == "cuda":
                    clear_gpu_memory()
                    if cur_bs > 4:
                        cur_bs = max(4, cur_bs // 2)
                        print(f"[NLI OOM] Reducing batch_size to {cur_bs} and retrying...")
                    else:
                        print("[NLI OOM] Falling back to CPU for remaining batches...")
                        model.float().to("cpu")
                        device = "cpu"
                        cur_bs = 8
                else:
                    raise

    return results


def run_nli_for_split(
    cfg: Dict[str, Any],
    split: str,
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    top_k: int | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    checkpoint_every: int = 200,
    force_recompute: bool = False,
    limit_claims: int | None = None,
) -> List[Dict[str, Any]]:
    """Run cached GPU NLI verification across top-K passages per claim."""
    assert len(claims) == len(retrieval_rows), (
        f"[{split}] Length mismatch: len(claims)={len(claims)} vs len(retrieval_rows)={len(retrieval_rows)}. "
        "Ensure reranking/retrieval completed all claims for this split."
    )

    k = int(top_k or cfg["retrieval"].get("final_top_k", 5))
    bs = int(batch_size or cfg["runtime"].get("nli_batch_size", 32))
    max_len = int(max_length or cfg["runtime"].get("max_seq_length", 384))
    use_fp16 = bool(cfg["runtime"].get("fp16", True))
    model_name = cfg["models"]["nli"]

    target_claims = list(claims[:limit_claims]) if limit_claims else list(claims)
    target_ret = list(retrieval_rows[:limit_claims]) if limit_claims else list(retrieval_rows)
    suffix = f"_limit{limit_claims}" if limit_claims else ""
    cache_dir = get_artifact_dir(cfg, "nli_dir", create=True)
    cache_path = cache_dir / f"{split}_nli_top{k}{suffix}.jsonl"

    if force_recompute and cache_path.exists():
        cache_path.unlink()

    existing = load_jsonl(cache_path)
    by_idx: Dict[int, Dict[str, Any]] = {r["claim_idx"]: r for r in existing}
    pending = [
        (c, r) for c, r in zip(target_claims, target_ret) if c["claim_idx"] not in by_idx
    ]

    if pending:
        print(
            f"[NLI | {split}] Model={model_name} | {len(by_idx)} cached, "
            f"{len(pending)} remaining | top_k={k}, batch_size={bs}, max_len={max_len}"
        )
        tokenizer, model, device, label_map = load_nli_model(model_name, use_fp16=use_fp16)
        t0 = time.time()
        processed_now = 0

        for start in range(0, len(pending), checkpoint_every):
            chunk = pending[start : start + checkpoint_every]
            pairs: List[Tuple[str, str]] = []
            spans: List[Tuple[int, int, List[Dict[str, Any]]]] = []
            for c, r in chunk:
                hits = (r.get("hits") or [])[:k]
                s = len(pairs)
                for h in hits:
                    pairs.append((h.get("text", ""), c["claim"]))
                spans.append((s, len(pairs), hits))

            pair_probs = _predict_nli_pairs_batched(
                tokenizer,
                model,
                device,
                label_map,
                pairs,
                batch_size=bs,
                max_length=max_len,
                use_fp16=use_fp16,
            )

            out_rows: List[Dict[str, Any]] = []
            for (c, _), (s, e, hits) in zip(chunk, spans):
                ev_nli: List[Dict[str, Any]] = []
                for rank_i, (h, p) in enumerate(zip(hits, pair_probs[s:e]), start=1):
                    ev_nli.append(
                        {
                            "doc_id": h.get("doc_id"),
                            "rank": rank_i,
                            "rerank_score": float(h.get("rerank_score", h.get("score", 0.0))),
                            **p,
                        }
                    )
                row = {
                    "claim_idx": c["claim_idx"],
                    "claim": c["claim"],
                    "nli": ev_nli,
                }
                out_rows.append(row)
                by_idx[c["claim_idx"]] = row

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
                f"  [NLI | {split}] processed={len(by_idx)}/{len(target_claims)} | "
                f"remaining={remaining} | VRAM={vram_msg} | elapsed={elapsed:.1f}s | ETA={eta_sec:.1f}s"
            )

        del model, tokenizer
        clear_gpu_memory()
    else:
        print(f"[NLI | {split}] Loaded all {len(by_idx)} claims from cache {cache_path}")

    return [by_idx[c["claim_idx"]] for c in target_claims]
