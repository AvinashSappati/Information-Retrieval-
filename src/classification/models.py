"""Phase 5 & 6 multi-model classifiers, OOF text stacking, and Macro-F1 threshold optimization."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.classification.baseline import predict_claim_only_fallback
from src.preprocessing.data_loader import VALID_LABELS
from src.reasoning.aggregator import build_feature_matrix
from src.utils.config import get_artifact_dir
from src.utils.io import atomic_write_pickle, read_pickle


def _compute_oof_text_probs(
    train_texts: Sequence[str],
    y_train: Any,
    val_texts: Sequence[str],
    seed: int = 42,
    max_features: int = 35000,
) -> Tuple[Any, Any, Any, Any]:
    """Compute leak-free 5-fold OOF TF-IDF + Balanced LogReg probabilities + full fitted model."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros((len(train_texts), len(VALID_LABELS)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_idx, oof_idx in skf.split(train_texts, y_train):
        vec_f = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
        x_f_tr = vec_f.fit_transform([train_texts[i] for i in tr_idx])
        x_f_oof = vec_f.transform([train_texts[i] for i in oof_idx])
        lr_f = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)
        lr_f.fit(x_f_tr, y_train[tr_idx])
        oof[oof_idx] = lr_f.predict_proba(x_f_oof)

    vec_full = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
    x_full_tr = vec_full.fit_transform(train_texts)
    x_full_va = vec_full.transform(val_texts)
    lr_full = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)
    lr_full.fit(x_full_tr, y_train)
    val_probs = lr_full.predict_proba(x_full_va)
    return oof, val_probs, vec_full, lr_full


def tune_macro_f1_multipliers(
    y_true_ids: Any,
    probs: Any,
    n_rounds: int = 3,
) -> Tuple[List[float], float]:
    """Coordinate-search 3-class probability multipliers to maximize Macro-F1."""
    import numpy as np
    from sklearn.metrics import f1_score

    multipliers = [1.0, 1.0, 1.0]
    grid = [0.5 + 0.05 * i for i in range(31)]  # 0.50 .. 2.00

    def _score(mults: List[float]) -> float:
        preds = np.argmax(probs * np.asarray(mults, dtype=np.float32), axis=1)
        return float(f1_score(y_true_ids, preds, labels=[0, 1, 2], average="macro", zero_division=0))

    best_score = _score(multipliers)
    for _ in range(n_rounds):
        improved = False
        for c_idx in range(len(multipliers)):
            orig = multipliers[c_idx]
            best_val = orig
            for cand in grid:
                multipliers[c_idx] = cand
                sc = _score(multipliers)
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_val = cand
                    improved = True
            multipliers[c_idx] = best_val
        if not improved:
            break

    return [round(float(m), 4) for m in multipliers], round(best_score, 4)


def _build_classifier(model_type: str, seed: int, xgb_params: Optional[Dict[str, Any]] = None) -> Any:
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        params = {
            "n_estimators": 400,
            "max_depth": 4,
            "learning_rate": 0.04,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "objective": "multi:softprob",
            "num_class": len(VALID_LABELS),
            "eval_metric": "mlogloss",
            "random_state": seed,
            "n_jobs": -1,
        }
        if xgb_params:
            params.update(xgb_params)
        return XGBClassifier(**params)

    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=400,
            max_depth=5,
            num_leaves=31,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    if model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )

    if model_type == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=seed),
        )

    raise ValueError(f"Unsupported model_type: {model_type!r}")


def train_aggregated_classifier(
    cfg: Dict[str, Any],
    train_claims: Sequence[Dict[str, Any]],
    train_retrieval: Sequence[Dict[str, Any]],
    val_claims: Sequence[Dict[str, Any]],
    val_retrieval: Sequence[Dict[str, Any]],
    train_nli: Optional[Sequence[Dict[str, Any]]] = None,
    val_nli: Optional[Sequence[Dict[str, Any]]] = None,
    include_numerical: bool = True,
    model_type: str = "xgboost",
    top_k: int = 5,
    tune_thresholds_oof: bool = True,
    fallback_ckpt: Optional[str] = None,
    save_name: str = "exp08_xgboost.pkl",
    xgb_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train classifier on aggregated retrieval + numerical + NLI + OOF text probabilities."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight

    t0 = time.time()
    label_to_id = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}
    y_tr = np.asarray([label_to_id[c["label"]] for c in train_claims], dtype=np.int64)

    tr_mat, feat_names, tr_ev_texts = build_feature_matrix(
        train_claims, train_retrieval, nli_rows=train_nli, include_numerical=include_numerical, top_k=top_k
    )
    va_mat, _, va_ev_texts = build_feature_matrix(
        val_claims, val_retrieval, nli_rows=val_nli, include_numerical=include_numerical, top_k=top_k
    )

    tr_claim_texts = [c["claim"] for c in train_claims]
    va_claim_texts = [c["claim"] for c in val_claims]
    tr_pair_texts = [f"{c['claim']} [SEP] {ev}" for c, ev in zip(train_claims, tr_ev_texts)]
    va_pair_texts = [f"{c['claim']} [SEP] {ev}" for c, ev in zip(val_claims, va_ev_texts)]

    # Separate claim-only OOF probs + claim-evidence pair OOF probs
    tr_c_oof, va_c_probs, vec_claim, lr_claim = _compute_oof_text_probs(
        tr_claim_texts, y_tr, va_claim_texts, seed=cfg["seed"], max_features=30000
    )
    tr_p_oof, va_p_probs, vec_pair, lr_pair = _compute_oof_text_probs(
        tr_pair_texts, y_tr, va_pair_texts, seed=cfg["seed"], max_features=35000
    )

    all_feature_names = (
        list(feat_names)
        + [f"claim_tfidf_p_{lbl}" for lbl in VALID_LABELS]
        + [f"pair_tfidf_p_{lbl}" for lbl in VALID_LABELS]
    )

    x_tr = np.hstack([np.asarray(tr_mat, dtype=np.float32), tr_c_oof, tr_p_oof])
    x_va = np.hstack([np.asarray(va_mat, dtype=np.float32), va_c_probs, va_p_probs])

    # OOF predictions for the tabular meta-classifier (enables leak-free threshold tuning)
    multipliers = [1.0, 1.0, 1.0]
    oof_macro_f1 = None
    if tune_thresholds_oof:
        oof_meta = np.zeros((len(train_claims), len(VALID_LABELS)), dtype=np.float32)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
        for tr_idx, oof_idx in skf.split(x_tr, y_tr):
            clf_f = _build_classifier(model_type, cfg["seed"], xgb_params=xgb_params)
            if model_type == "xgboost":
                sw_f = compute_sample_weight("balanced", y_tr[tr_idx])
                clf_f.fit(x_tr[tr_idx], y_tr[tr_idx], sample_weight=sw_f)
            else:
                clf_f.fit(x_tr[tr_idx], y_tr[tr_idx])
            oof_meta[oof_idx] = clf_f.predict_proba(x_tr[oof_idx])
        multipliers, oof_macro_f1 = tune_macro_f1_multipliers(y_tr, oof_meta)

    clf = _build_classifier(model_type, cfg["seed"], xgb_params=xgb_params)
    if model_type == "xgboost":
        sw = compute_sample_weight("balanced", y_tr)
        clf.fit(x_tr, y_tr, sample_weight=sw)
    else:
        clf.fit(x_tr, y_tr)
    train_time = time.time() - t0

    t1 = time.time()
    val_probs = clf.predict_proba(x_va)
    val_preds_raw = [VALID_LABELS[int(i)] for i in np.argmax(val_probs, axis=1)]
    scaled_probs = val_probs * np.asarray(multipliers, dtype=np.float32)
    val_preds_tuned = [VALID_LABELS[int(i)] for i in np.argmax(scaled_probs, axis=1)]

    fallback_used = 0
    if fallback_ckpt:
        empty_indices = [i for i, r in enumerate(val_retrieval) if not (r.get("hits") or [])]
        if empty_indices:
            fb_claims = [val_claims[i] for i in empty_indices]
            fb_preds = predict_claim_only_fallback(fallback_ckpt, fb_claims)
            for idx, pred in zip(empty_indices, fb_preds):
                val_preds_raw[idx] = pred
                val_preds_tuned[idx] = pred
            fallback_used = len(empty_indices)
    infer_time = time.time() - t1

    # Feature importance if supported
    importances: List[Tuple[str, float]] = []
    if hasattr(clf, "feature_importances_"):
        importances = sorted(
            [(name, round(float(imp), 6)) for name, imp in zip(all_feature_names, clf.feature_importances_)],
            key=lambda x: -x[1],
        )

    ckpt_path = get_artifact_dir(cfg, "checkpoints_dir", create=True) / save_name
    atomic_write_pickle(
        ckpt_path,
        {
            "model_type": model_type,
            "include_numerical": include_numerical,
            "use_nli": train_nli is not None,
            "top_k": top_k,
            "labels": list(VALID_LABELS),
            "feature_names": all_feature_names,
            "vec_claim": vec_claim,
            "lr_claim": lr_claim,
            "vec_pair": vec_pair,
            "lr_pair": lr_pair,
            "classifier": clf,
            "multipliers": multipliers,
            "fallback_ckpt": fallback_ckpt,
        },
    )

    return {
        "val_preds": val_preds_tuned if tune_thresholds_oof else val_preds_raw,
        "val_preds_raw": val_preds_raw,
        "val_preds_tuned": val_preds_tuned,
        "val_probs": val_probs,
        "multipliers": multipliers,
        "oof_macro_f1": oof_macro_f1,
        "fallback_used": fallback_used,
        "feature_importances": importances,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "checkpoint_path": str(ckpt_path),
    }


def predict_with_saved_pipeline(
    ckpt_path: str,
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    nli_rows: Optional[Sequence[Dict[str, Any]]] = None,
    use_multipliers: bool = True,
) -> Tuple[List[str], Any]:
    """Run frozen Phase 5/6 checkpoint on any split (val or test)."""
    import numpy as np

    bundle = read_pickle(ckpt_path)
    mat, _, ev_texts = build_feature_matrix(
        claims,
        retrieval_rows,
        nli_rows=nli_rows if bundle["use_nli"] else None,
        include_numerical=bundle["include_numerical"],
        top_k=bundle["top_k"],
    )
    c_probs = bundle["lr_claim"].predict_proba(bundle["vec_claim"].transform([c["claim"] for c in claims]))
    p_texts = [f"{c['claim']} [SEP] {ev}" for c, ev in zip(claims, ev_texts)]
    p_probs = bundle["lr_pair"].predict_proba(bundle["vec_pair"].transform(p_texts))

    x = np.hstack([np.asarray(mat, dtype=np.float32), c_probs, p_probs])
    probs = bundle["classifier"].predict_proba(x)
    labels = bundle["labels"]
    if use_multipliers:
        mult = np.asarray(bundle["multipliers"], dtype=np.float32)
        preds = [labels[int(i)] for i in np.argmax(probs * mult, axis=1)]
    else:
        preds = [labels[int(i)] for i in np.argmax(probs, axis=1)]

    fb_ckpt = bundle.get("fallback_ckpt")
    if fb_ckpt:
        empty_indices = [i for i, r in enumerate(retrieval_rows) if not (r.get("hits") or [])]
        if empty_indices:
            fb_preds = predict_claim_only_fallback(fb_ckpt, [claims[i] for i in empty_indices])
            for idx, pred in zip(empty_indices, fb_preds):
                preds[idx] = pred

    return preds, probs
