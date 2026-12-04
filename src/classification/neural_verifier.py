"""Phase 6: Fine-tuned DeBERTa-v3 cross-encoder verifier and XGBoost+DeBERTa ensemble."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.classification.models import tune_macro_f1_multipliers
from src.evaluation.metrics import compute_classification_metrics
from src.preprocessing.data_loader import VALID_LABELS
from src.utils.config import get_artifact_dir
from src.utils.gpu import clear_gpu_memory, get_gpu_info
from src.utils.io import atomic_write_json, read_json

# Warm-start alignment with MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli:
# 0: entailment -> True, 1: neutral -> Conflicting, 2: contradiction -> False
DEBERTA_LABELS = ("True", "Conflicting", "False")
DEBERTA_LABEL_TO_ID = {lbl: i for i, lbl in enumerate(DEBERTA_LABELS)}


def format_claim_evidence_input(
    claim: str,
    hits: Sequence[Dict[str, Any]],
    top_k: int = 5,
    max_chars_per_doc: int = 420,
) -> Tuple[str, str]:
    """Format (premise=evidence, hypothesis=claim) pair matching NLI pretraining."""
    top_hits = list(hits[:top_k])
    if not top_hits:
        return "No retrieved evidence available.", claim
    parts = []
    for idx, h in enumerate(top_hits, start=1):
        txt = " ".join(str(h.get("text", "")).split())[:max_chars_per_doc]
        parts.append(f"[{idx}] {txt}")
    return " ".join(parts), claim


def _load_deberta_for_training(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=torch.float32)
    except Exception as exc:
        print(f"[DeBERTa] Cache/safetensors load failed ({exc}); retrying with force_download=True, use_safetensors=False...")
        tok = AutoTokenizer.from_pretrained(model_name, force_download=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_name, force_download=True, use_safetensors=False, torch_dtype=torch.float32
        )
    mdl.float()
    return tok, mdl


def _predict_deberta_probs(
    model: Any,
    tokenizer: Any,
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    device: str,
    top_k: int = 5,
    batch_size: int = 16,
    max_length: int = 448,
    use_fp16: bool = True,
) -> List[List[float]]:
    """Run batched inference and return probabilities ordered as VALID_LABELS ('True', 'False', 'Conflicting')."""
    import torch

    model.eval()
    pairs = [
        format_claim_evidence_input(c["claim"], r.get("hits") or [], top_k=top_k)
        for c, r in zip(claims, retrieval_rows)
    ]

    raw_probs: List[List[float]] = []
    idx = 0
    cur_bs = max(1, batch_size)
    with torch.inference_mode():
        while idx < len(pairs):
            batch = pairs[idx : idx + cur_bs]
            try:
                enc = tokenizer(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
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
                p_batch = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                # Reorder from DEBERTA_LABELS (True, Conflicting, False) -> VALID_LABELS (True, False, Conflicting)
                for p in p_batch:
                    raw_probs.append([float(p[0]), float(p[2]), float(p[1])])
                idx += len(batch)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device == "cuda" and cur_bs > 4:
                    clear_gpu_memory()
                    cur_bs = max(4, cur_bs // 2)
                    print(f"[DeBERTa Infer OOM] Reducing batch_size to {cur_bs}...")
                else:
                    raise
    return raw_probs


def train_or_load_deberta_verifier(
    cfg: Dict[str, Any],
    train_claims: Sequence[Dict[str, Any]],
    train_retrieval: Sequence[Dict[str, Any]],
    val_claims: Sequence[Dict[str, Any]],
    val_retrieval: Sequence[Dict[str, Any]],
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 2e-5,
    max_length: int = 448,
    top_k: int = 5,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Fine-tune DeBERTa-v3 cross-encoder on (claim, top-k evidence) with class weights & fp16."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup

    ckpt_dir = get_artifact_dir(cfg, "checkpoints_dir", create=True) / "exp09_deberta_verifier"
    feat_dir = get_artifact_dir(cfg, "features_dir", create=True)
    val_probs_cache = feat_dir / "exp09_deberta_val_probs.json"

    if force_retrain:
        for stale in feat_dir.glob("exp09_deberta_*_probs.json"):
            stale.unlink()

    has_weights = ckpt_dir.exists() and (
        (ckpt_dir / "model.safetensors").exists()
        or (ckpt_dir / "pytorch_model.bin").exists()
        or any(ckpt_dir.glob("*.safetensors"))
        or any(ckpt_dir.glob("*.bin"))
    )
    if has_weights and val_probs_cache.exists() and not force_retrain:
        cached_val_probs = read_json(val_probs_cache)
        if len(cached_val_probs) == len(val_claims):
            print(f"[EXP-09 DeBERTa] Loaded cached checkpoint & val probabilities from {ckpt_dir}")
            val_preds = [VALID_LABELS[int(np.argmax(p))] for p in cached_val_probs]
            return {
                "val_probs": cached_val_probs,
                "val_preds": val_preds,
                "checkpoint_dir": str(ckpt_dir),
                "train_time_sec": 0.0,
                "inference_time_sec": 0.0,
            }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(cfg["runtime"].get("fp16", True)) and device == "cuda"
    model_name = cfg["models"]["nli"]
    tokenizer, model = _load_deberta_for_training(model_name)
    model.to(device)

    class ClaimEvDataset(Dataset):
        def __init__(self, c_list, r_list):
            self.pairs = [
                format_claim_evidence_input(c["claim"], r.get("hits") or [], top_k=top_k)
                for c, r in zip(c_list, r_list)
            ]
            self.labels = [DEBERTA_LABEL_TO_ID[c["label"]] for c in c_list]

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, i):
            return self.pairs[i][0], self.pairs[i][1], self.labels[i]

    def collate_fn(batch):
        enc = tokenizer(
            [b[0] for b in batch],
            [b[1] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return enc

    ds_train = ClaimEvDataset(train_claims, train_retrieval)
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    # Smoothed inverse-sqrt class weights prevent minority-class collapse while staying stable
    counts = [sum(1 for y in ds_train.labels if y == idx) for idx in range(3)]
    total = sum(counts)
    raw_w = [math.sqrt(total / max(c, 1)) for c in counts]
    mean_w = sum(raw_w) / 3.0
    class_weights = torch.tensor([w / mean_w for w in raw_w], dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(loader_train) // grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    y_val_str = [c["label"] for c in val_claims]
    best_f1 = -1.0
    best_val_probs: List[List[float]] = []
    infer_sec = 0.0

    print(
        f"[EXP-09 DeBERTa] Training {model_name} on {len(ds_train)} claims | "
        f"epochs={epochs}, bs={batch_size}x{grad_accum}, lr={lr}, device={device}, weights={class_weights.tolist()}"
    )
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(loader_train, start=1):
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels) / grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(loader_train):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % 300 == 0 or step == len(loader_train):
                gpu_stat = get_gpu_info()
                vram = gpu_stat.get("vram_allocated_mb", 0.0)
                print(
                    f"  Epoch {epoch}/{epochs} | step {step}/{len(loader_train)} | "
                    f"loss={running_loss / step:.4f} | VRAM={vram:.0f}MB"
                )

        # Evaluate epoch on val
        t_inf = time.time()
        val_probs = _predict_deberta_probs(
            model,
            tokenizer,
            val_claims,
            val_retrieval,
            device=device,
            top_k=top_k,
            batch_size=max(16, batch_size * 2),
            max_length=max_length,
            use_fp16=use_fp16,
        )
        infer_sec = time.time() - t_inf
        val_preds = [VALID_LABELS[int(np.argmax(p))] for p in val_probs]
        m = compute_classification_metrics(y_val_str, val_preds)
        print(
            f"  [Epoch {epoch} Val] Macro-F1={m['macro_f1']:.4f} "
            f"(T={m['true_f1']:.4f}, F={m['false_f1']:.4f}, C={m['conflicting_f1']:.4f}) "
            f"| Acc={m['accuracy']:.4f} | infer={infer_sec:.1f}s"
        )

        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_val_probs = val_probs
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            if not ((ckpt_dir / "model.safetensors").exists() or (ckpt_dir / "pytorch_model.bin").exists()):
                model.save_pretrained(str(ckpt_dir), safe_serialization=False)
            atomic_write_json(val_probs_cache, best_val_probs, indent=None)
            print(f"  -> Saved new best checkpoint to {ckpt_dir} (Macro-F1={best_f1:.4f})")

    train_time = time.time() - t0
    del model, tokenizer
    clear_gpu_memory()

    best_preds = [VALID_LABELS[int(np.argmax(p))] for p in best_val_probs]
    return {
        "val_probs": best_val_probs,
        "val_preds": best_preds,
        "checkpoint_dir": str(ckpt_dir),
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_sec, 3),
    }


def predict_deberta_split(
    cfg: Dict[str, Any],
    split: str,
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    ckpt_dir: str | Path | None = None,
    top_k: int = 5,
    batch_size: int = 32,
    max_length: int = 448,
    force_recompute: bool = False,
) -> List[List[float]]:
    """Run cached inference using the fine-tuned DeBERTa checkpoint on any split."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    feat_dir = get_artifact_dir(cfg, "features_dir", create=True)
    cache_path = feat_dir / f"exp09_deberta_{split}_probs.json"
    if cache_path.exists() and not force_recompute:
        probs = read_json(cache_path)
        if len(probs) == len(claims):
            print(f"[EXP-09 DeBERTa | {split}] Loaded cached probabilities ({len(probs)} rows)")
            return probs

    model_dir = Path(ckpt_dir) if ckpt_dir else (get_artifact_dir(cfg, "checkpoints_dir") / "exp09_deberta_verifier")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(cfg["runtime"].get("fp16", True)) and device == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    try:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), use_safetensors=False)
    model.to(device)
    if use_fp16:
        model.half()

    probs = _predict_deberta_probs(
        model,
        tokenizer,
        claims,
        retrieval_rows,
        device=device,
        top_k=top_k,
        batch_size=batch_size,
        max_length=max_length,
        use_fp16=use_fp16,
    )
    atomic_write_json(cache_path, probs, indent=None)
    del model, tokenizer
    clear_gpu_memory()
    return probs


def find_best_ensemble_config(
    val_claims: Sequence[Dict[str, Any]],
    xgb_probs: Any,
    deberta_probs: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Grid-search ensemble blend weight (DeBERTa vs XGBoost) and class multipliers on dev.

    Note: Uses dev probabilities ONLY for selecting final blend weight and multipliers
    (test_set_english_claim and english_test_gold_labels are never touched).
    """
    import numpy as np

    label_to_id = {lbl: i for i, lbl in enumerate(VALID_LABELS)}
    y_val_str = [c["label"] for c in val_claims]
    y_val_id = np.asarray([label_to_id[y] for y in y_val_str], dtype=np.int64)
    p_xgb = np.asarray(xgb_probs, dtype=np.float32)
    p_deb = np.asarray(deberta_probs, dtype=np.float32)

    best: Dict[str, Any] = {"macro_f1": -1.0}
    for w_deb in (0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0):
        blended = w_deb * p_deb + (1.0 - w_deb) * p_xgb
        raw_preds = [VALID_LABELS[int(i)] for i in np.argmax(blended, axis=1)]
        m_raw = compute_classification_metrics(y_val_str, raw_preds)

        mults, _ = tune_macro_f1_multipliers(y_val_id, blended, n_rounds=3)
        tuned_preds = [VALID_LABELS[int(i)] for i in np.argmax(blended * np.asarray(mults), axis=1)]
        m_tuned = compute_classification_metrics(y_val_str, tuned_preds)

        # Keep whichever gives higher Macro-F1 (raw vs calibrated)
        for mode, preds, met, used_mult in (
            ("raw", raw_preds, m_raw, [1.0, 1.0, 1.0]),
            ("calibrated", tuned_preds, m_tuned, mults),
        ):
            if met["macro_f1"] > best["macro_f1"]:
                best = {
                    "w_deberta": w_deb,
                    "w_xgb": round(1.0 - w_deb, 4),
                    "mode": mode,
                    "multipliers": used_mult,
                    "macro_f1": met["macro_f1"],
                    "metrics": met,
                    "val_preds": preds,
                }
    return best
