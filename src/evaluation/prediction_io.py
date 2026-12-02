"""Prediction CSV saving and strict format validation."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.preprocessing.data_loader import VALID_LABELS, normalize_label


def save_predictions_csv(
    path: str | Path,
    claims: Sequence[Dict[str, Any]],
    verdicts: Sequence[str],
) -> Path:
    """Write predictions in exact required format: index,claim,verdict."""
    assert len(claims) == len(verdicts), f"Length mismatch: {len(claims)} claims vs {len(verdicts)} verdicts"

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".csv.tmp")

    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["index", "claim", "verdict"])
        writer.writeheader()
        for expected_idx, (rec, verdict) in enumerate(zip(claims, verdicts)):
            idx = rec.get("claim_idx", expected_idx)
            assert idx == expected_idx, f"Ordering mismatch at row {expected_idx}: claim_idx={idx}"
            norm_v = normalize_label(verdict)
            assert norm_v in VALID_LABELS, f"Invalid verdict: {norm_v!r}"
            writer.writerow({"index": idx, "claim": rec["claim"], "verdict": norm_v})

    os.replace(tmp, target)
    return target


def validate_predictions_csv(
    path: str | Path,
    expected_rows: int,
    expected_claims: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Validate saved prediction CSV against submission rules."""
    target = Path(path)
    assert target.exists(), f"Missing prediction file: {target}"

    rows: List[Dict[str, str]] = []
    with target.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["index", "claim", "verdict"], (
            f"Unexpected header: {reader.fieldnames}"
        )
        for row in reader:
            rows.append(row)

    assert len(rows) == expected_rows, f"Expected {expected_rows} rows, got {len(rows)}"
    indices = [int(r["index"]) for r in rows]
    assert indices == list(range(expected_rows)), "Indices must be 0..N-1 in exact order"

    verdicts = [r["verdict"] for r in rows]
    bad = sorted(set(verdicts) - set(VALID_LABELS))
    assert not bad, f"Invalid verdicts found: {bad}"

    if expected_claims is not None:
        assert len(expected_claims) == expected_rows
        for i, (r, c) in enumerate(zip(rows, expected_claims)):
            assert r["claim"] == c, f"Claim mismatch at index {i}"

    from collections import Counter
    return {
        "path": str(target),
        "rows": len(rows),
        "verdict_counts": dict(Counter(verdicts)),
        "valid": True,
    }
