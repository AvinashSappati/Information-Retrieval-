"""Phase 3 baselines: EXP-01 (claim-only fallback) and EXP-02 (claim-BM25 + tabular/text features)."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.preprocessing.claim_parser import extract_claim_signals, extract_years, parse_numbers
from src.preprocessing.data_loader import VALID_LABELS
from src.utils.config import get_artifact_dir
from src.utils.io import atomic_write_pickle, read_pickle

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "they", "this", "to", "was", "were", "will", "with",
}


def _content_tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if t not in _STOPWORDS and len(t) > 1
    }


def extract_claim_only_numeric_features(claims: Sequence[Dict[str, Any]]) -> List[List[float]]:
    """Build lightweight numerical/structural feature vectors from claim text alone."""
    feats: List[List[float]] = []
    for rec in claims:
        sig = extract_claim_signals(rec["claim"])
        feats.append([
            float(sig["char_len"]),
            float(sig["word_len"]),
            float(sig["num_count"]),
            float(sig["quantity_count"]),
            float(sig["year_count"]),
            1.0 if sig["has_percentage"] else 0.0,
            1.0 if sig["has_currency"] else 0.0,
            1.0 if sig["has_range"] else 0.0,
        ])
    return feats


def extract_bm25_baseline_features(
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    top_k: int = 5,
) -> Tuple[List[List[float]], List[str]]:
    """Extract retrieval score, lexical overlap, and concatenated evidence text per claim."""
    feats: List[List[float]] = []
    ev_texts: List[str] = []

    for rec, ret in zip(claims, retrieval_rows):
        claim_text = rec["claim"]
        hits = (ret.get("hits") or [])[:top_k]
        scores = [float(h["score"]) for h in hits]

        c_toks = _content_tokens(claim_text)
        c_nums = {round(p["scaled_value"], 4) for p in parse_numbers(claim_text) if not p["is_likely_year"]}
        c_years = set(extract_years(claim_text))

        top1_score = scores[0] if scores else 0.0
        top3_mean = sum(scores[:3]) / min(len(scores), 3) if scores else 0.0
        top5_mean = sum(scores) / len(scores) if scores else 0.0
        score_gap = (scores[0] - scores[1]) if len(scores) >= 2 else top1_score
        has_evidence = 1.0 if hits else 0.0

        top1_jaccard = 0.0
        top1_recall = 0.0
        best_jaccard = 0.0
        best_recall = 0.0
        num_overlap_ratio = 0.0
        year_overlap_ratio = 0.0

        if hits:
            all_ev_nums = set()
            all_ev_years = set()
            for idx, h in enumerate(hits):
                t = h.get("text", "")
                e_toks = _content_tokens(t)
                union = len(c_toks | e_toks)
                inter = len(c_toks & e_toks)
                jacc = inter / union if union else 0.0
                rec_c = inter / len(c_toks) if c_toks else 0.0
                if idx == 0:
                    top1_jaccard = jacc
                    top1_recall = rec_c
                best_jaccard = max(best_jaccard, jacc)
                best_recall = max(best_recall, rec_c)

                all_ev_nums.update(round(p["scaled_value"], 4) for p in parse_numbers(t) if not p["is_likely_year"])
                all_ev_years.update(extract_years(t))

            if c_nums:
                num_overlap_ratio = len(c_nums & all_ev_nums) / len(c_nums)
            if c_years:
                year_overlap_ratio = len(c_years & all_ev_years) / len(c_years)

        sig = extract_claim_signals(claim_text)
        feats.append([
            has_evidence,
            float(len(hits)),
            top1_score,
            top3_mean,
            top5_mean,
            score_gap,
            top1_jaccard,
            top1_recall,
            best_jaccard,
            best_recall,
            num_overlap_ratio,
            year_overlap_ratio,
            float(sig["word_len"]),
            float(sig["quantity_count"]),
            float(sig["year_count"]),
        ])
        ev_texts.append(" [SEP] ".join(h.get("text", "") for h in hits))

    return feats, ev_texts


def train_claim_only_baseline(
    cfg: Dict[str, Any],
    train_claims: Sequence[Dict[str, Any]],
    val_claims: Sequence[Dict[str, Any]],
    save_name: str = "exp01_claim_only.pkl",
) -> Dict[str, Any]:
    """Train EXP-01 (TF-IDF + structural features + balanced LogisticRegression)."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    x_tr_txt = vec.fit_transform([c["claim"] for c in train_claims])
    x_va_txt = vec.transform([c["claim"] for c in val_claims])

    scaler = StandardScaler()
    x_tr_num = scaler.fit_transform(np.asarray(extract_claim_only_numeric_features(train_claims)))
    x_va_num = scaler.transform(np.asarray(extract_claim_only_numeric_features(val_claims)))

    x_tr = hstack([x_tr_txt, csr_matrix(x_tr_num)])
    x_va = hstack([x_va_txt, csr_matrix(x_va_num)])

    y_tr = [c["label"] for c in train_claims]
    clf = LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=cfg["seed"],
    )
    clf.fit(x_tr, y_tr)
    train_time = time.time() - t0

    t1 = time.time()
    val_probs = clf.predict_proba(x_va)
    classes = list(clf.classes_)
    val_preds = [classes[int(i)] for i in np.argmax(val_probs, axis=1)]
    infer_time = time.time() - t1

    ckpt_path = get_artifact_dir(cfg, "checkpoints_dir", create=True) / save_name
    atomic_write_pickle(
        ckpt_path,
        {"vectorizer": vec, "scaler": scaler, "classifier": clf, "classes": classes},
    )

    return {
        "val_preds": val_preds,
        "val_probs": val_probs,
        "classes": classes,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "checkpoint_path": str(ckpt_path),
    }


def predict_claim_only_fallback(
    ckpt_path: str,
    claims: Sequence[Dict[str, Any]],
) -> List[str]:
    """Run saved EXP-01 model as a fallback when evidence retrieval returns zero snippets."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack

    bundle = read_pickle(ckpt_path)
    x_txt = bundle["vectorizer"].transform([c["claim"] for c in claims])
    x_num = bundle["scaler"].transform(np.asarray(extract_claim_only_numeric_features(claims)))
    x = hstack([x_txt, csr_matrix(x_num)])
    probs = bundle["classifier"].predict_proba(x)
    classes = bundle["classes"]
    return [classes[int(i)] for i in np.argmax(probs, axis=1)]


def train_bm25_xgb_baseline(
    cfg: Dict[str, Any],
    train_claims: Sequence[Dict[str, Any]],
    train_retrieval: Sequence[Dict[str, Any]],
    val_claims: Sequence[Dict[str, Any]],
    val_retrieval: Sequence[Dict[str, Any]],
    top_k: int = 5,
    fallback_ckpt: Optional[str] = None,
    save_name: str = "exp02_claim_bm25_xgb.pkl",
) -> Dict[str, Any]:
    """Train EXP-02: OOF TF-IDF (claim + BM25 evidence) probabilities + retrieval/overlap features -> XGBoost."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier

    t0 = time.time()
    y_tr_str = [c["label"] for c in train_claims]
    label_to_id = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}
    y_tr = np.asarray([label_to_id[y] for y in y_tr_str])

    tr_feats, tr_ev_texts = extract_bm25_baseline_features(train_claims, train_retrieval, top_k=top_k)
    va_feats, va_ev_texts = extract_bm25_baseline_features(val_claims, val_retrieval, top_k=top_k)

    tr_pair_texts = [f"{c['claim']} [SEP] {ev}" for c, ev in zip(train_claims, tr_ev_texts)]
    va_pair_texts = [f"{c['claim']} [SEP] {ev}" for c, ev in zip(val_claims, va_ev_texts)]

    # Out-of-fold TF-IDF linear probabilities avoid leaking train labels into XGBoost
    oof_probs = np.zeros((len(train_claims), len(VALID_LABELS)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    for tr_idx, oof_idx in skf.split(tr_pair_texts, y_tr):
        vec_fold = TfidfVectorizer(ngram_range=(1, 2), max_features=35000, sublinear_tf=True)
        x_f_tr = vec_fold.fit_transform([tr_pair_texts[i] for i in tr_idx])
        x_f_oof = vec_fold.transform([tr_pair_texts[i] for i in oof_idx])
        lr_fold = LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=cfg["seed"]
        )
        lr_fold.fit(x_f_tr, y_tr[tr_idx])
        oof_probs[oof_idx] = lr_fold.predict_proba(x_f_oof)

    vec_full = TfidfVectorizer(ngram_range=(1, 2), max_features=35000, sublinear_tf=True)
    x_full_tr = vec_full.fit_transform(tr_pair_texts)
    x_full_va = vec_full.transform(va_pair_texts)
    lr_full = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", random_state=cfg["seed"]
    )
    lr_full.fit(x_full_tr, y_tr)
    va_text_probs = lr_full.predict_proba(x_full_va)

    x_tr_xgb = np.hstack([np.asarray(tr_feats, dtype=np.float32), oof_probs])
    x_va_xgb = np.hstack([np.asarray(va_feats, dtype=np.float32), va_text_probs])

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_tr)
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=len(VALID_LABELS),
        eval_metric="mlogloss",
        random_state=cfg["seed"],
        n_jobs=-1,
    )
    xgb.fit(x_tr_xgb, y_tr, sample_weight=sample_weights)
    train_time = time.time() - t0

    t1 = time.time()
    val_probs = xgb.predict_proba(x_va_xgb)
    val_preds = [VALID_LABELS[int(i)] for i in np.argmax(val_probs, axis=1)]

    # Explicit empty-evidence fallback using EXP-01 if provided
    fallback_used = 0
    if fallback_ckpt:
        empty_indices = [i for i, r in enumerate(val_retrieval) if not (r.get("hits") or [])]
        if empty_indices:
            fb_claims = [val_claims[i] for i in empty_indices]
            fb_preds = predict_claim_only_fallback(fallback_ckpt, fb_claims)
            for idx, pred in zip(empty_indices, fb_preds):
                val_preds[idx] = pred
            fallback_used = len(empty_indices)
    infer_time = time.time() - t1

    ckpt_path = get_artifact_dir(cfg, "checkpoints_dir", create=True) / save_name
    atomic_write_pickle(
        ckpt_path,
        {"tfidf": vec_full, "text_lr": lr_full, "xgb": xgb, "labels": list(VALID_LABELS)},
    )

    return {
        "val_preds": val_preds,
        "val_probs": val_probs,
        "fallback_used": fallback_used,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "checkpoint_path": str(ckpt_path),
    }
