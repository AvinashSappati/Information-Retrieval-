"""Paired bootstrap significance, McNemar's test, and codebase leakage audit helpers."""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.evaluation.metrics import compute_classification_metrics
from src.preprocessing.data_loader import normalize_label


def paired_bootstrap_macro_f1(
    y_true: Sequence[str],
    preds_a: Sequence[str],
    preds_b: Sequence[str],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test comparing Macro-F1(B) - Macro-F1(A) across claims."""
    assert len(y_true) == len(preds_a) == len(preds_b)
    n = len(y_true)
    gold = [normalize_label(y) for y in y_true]
    pa = [normalize_label(y) for y in preds_a]
    pb = [normalize_label(y) for y in preds_b]

    obs_a = compute_classification_metrics(gold, pa)["macro_f1"]
    obs_b = compute_classification_metrics(gold, pb)["macro_f1"]
    obs_diff = round(obs_b - obs_a, 4)

    rng = random.Random(seed)
    diffs: List[float] = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        g_s = [gold[i] for i in idxs]
        a_s = [pa[i] for i in idxs]
        b_s = [pb[i] for i in idxs]
        f1_a = compute_classification_metrics(g_s, a_s)["macro_f1"]
        f1_b = compute_classification_metrics(g_s, b_s)["macro_f1"]
        d = f1_b - f1_a
        diffs.append(d)
        if d <= 0:
            le_zero += 1
        if d >= 0:
            ge_zero += 1

    diffs.sort()
    ci_low = diffs[int(0.025 * n_bootstrap)]
    ci_high = diffs[int(0.975 * n_bootstrap)]
    p_two_sided = min(1.0, 2.0 * min(le_zero, ge_zero) / n_bootstrap)

    return {
        "macro_f1_a": obs_a,
        "macro_f1_b": obs_b,
        "diff_b_minus_a": obs_diff,
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "p_value_two_sided": round(p_two_sided, 4),
        "n_bootstrap": n_bootstrap,
    }


def mcnemar_test(
    y_true: Sequence[str],
    preds_a: Sequence[str],
    preds_b: Sequence[str],
) -> Dict[str, Any]:
    """Continuity-corrected McNemar chi-square test on paired correctness."""
    assert len(y_true) == len(preds_a) == len(preds_b)
    gold = [normalize_label(y) for y in y_true]
    pa = [normalize_label(y) for y in preds_a]
    pb = [normalize_label(y) for y in preds_b]

    b_only_correct = 0  # A wrong, B right
    a_only_correct = 0  # A right, B wrong
    for g, a, b in zip(gold, pa, pb):
        a_ok = a == g
        b_ok = b == g
        if b_ok and not a_ok:
            b_only_correct += 1
        elif a_ok and not b_ok:
            a_only_correct += 1

    discordant = a_only_correct + b_only_correct
    if discordant == 0:
        return {
            "a_only_correct": 0,
            "b_only_correct": 0,
            "chi2": 0.0,
            "p_value": 1.0,
        }

    chi2 = ((abs(b_only_correct - a_only_correct) - 1.0) ** 2) / discordant
    # 1-df chi-square survival function via complementary error function
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "a_only_correct": a_only_correct,
        "b_only_correct": b_only_correct,
        "chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
    }


def audit_codebase_for_leakage(repo_root: str | Path = ".") -> Dict[str, Any]:
    """Scan src/, scripts/, and notebooks/ to verify the forbidden article field is isolated to metrics.py."""
    root = Path(repo_root)
    allowed_doc_files = {
        str(Path("src/preprocessing/data_loader.py")),
        str(Path("src/preprocessing/validation.py")),
        str(Path("src/evaluation/metrics.py")),
    }
    doc_refs: List[str] = []
    unexpected_doc_refs: List[str] = []

    doc_pat = re.compile(r"""['"]d""" + r"""oc['"]""")
    for sub in ("src", "scripts", "notebooks"):
        base = root / sub
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file() or "__pycache__" in str(f):
                continue
            rel = str(f.relative_to(root))
            text = f.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), 1):
                if doc_pat.search(line):
                    entry = f"{rel}:{lineno}"
                    doc_refs.append(entry)
                    if rel not in allowed_doc_files:
                        unexpected_doc_refs.append(entry)

    return {
        "doc_references": doc_refs,
        "unexpected_doc_references": unexpected_doc_refs,
        "clean": len(unexpected_doc_refs) == 0,
    }
