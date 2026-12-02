"""Lightweight claim understanding: numbers, scale multipliers, dates, currencies, percentages."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

_SCALE_MULTIPLIERS = {
    "hundred": 1e2,
    "thousand": 1e3,
    "k": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
}

_NUM_PATTERN = re.compile(
    r"(?P<sign>-)?\s*"
    r"(?P<currency>[$£€₹])?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<pct>%|percent|per\s+cent))?"
    r"(?:\s*(?P<scale>hundred|thousands?|lakhs?|lac|millions?|mn|crores?|cr|billions?|bn|trillions?|[km])\b)?",
    re.IGNORECASE,
)

_YEAR_PATTERN = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_RANGE_PATTERN = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:-|–|to|and)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def parse_numbers(text: str) -> List[Dict[str, Any]]:
    """Extract normalized numbers with scale multipliers, percentages, and currencies."""
    items: List[Dict[str, Any]] = []
    if not text:
        return items

    for m in _NUM_PATTERN.finditer(text):
        raw_num = m.group("num").replace(",", "")
        try:
            base_val = float(raw_num)
        except ValueError:
            continue
        if m.group("sign"):
            base_val = -base_val

        scale_raw = (m.group("scale") or "").lower()
        mult = _SCALE_MULTIPLIERS.get(scale_raw, 1.0)
        is_pct = bool(m.group("pct"))
        currency = m.group("currency")

        # Avoid treating standalone 4-digit years (e.g., 2022) as quantities when tagged with nothing else
        is_likely_year = (
            1800 <= base_val <= 2100
            and mult == 1.0
            and not is_pct
            and not currency
            and "." not in raw_num
            and "," not in m.group("num")
        )
        items.append(
            {
                "raw": m.group(0).strip(),
                "base_value": base_val,
                "scaled_value": base_val * mult,
                "scale": scale_raw or None,
                "multiplier": mult,
                "is_percentage": is_pct,
                "currency": currency,
                "is_likely_year": is_likely_year,
            }
        )
    return items


def extract_years(text: str) -> List[int]:
    """Extract 4-digit years (1000-2099) from text."""
    return [int(y) for y in _YEAR_PATTERN.findall(text or "")]


def extract_ranges(text: str) -> List[Tuple[float, float]]:
    """Extract numeric ranges like '10-20' or '100 to 200'."""
    ranges: List[Tuple[float, float]] = []
    for a, b in _RANGE_PATTERN.findall(text or ""):
        try:
            lo = float(a.replace(",", ""))
            hi = float(b.replace(",", ""))
            ranges.append((min(lo, hi), max(lo, hi)))
        except ValueError:
            continue
    return ranges


def extract_claim_signals(claim: str) -> Dict[str, Any]:
    """Extract lightweight structural signals from a numerical/temporal claim."""
    parsed = parse_numbers(claim)
    years = extract_years(claim)
    ranges = extract_ranges(claim)
    quantities = [p["scaled_value"] for p in parsed if not p["is_likely_year"]]
    return {
        "char_len": len(claim),
        "word_len": len(claim.split()),
        "num_count": len(parsed),
        "quantity_count": len(quantities),
        "quantities": quantities,
        "years": years,
        "year_count": len(years),
        "has_percentage": any(p["is_percentage"] for p in parsed),
        "has_currency": any(p["currency"] is not None for p in parsed),
        "has_range": len(ranges) > 0,
        "ranges": ranges,
        "parsed_numbers": parsed,
    }
