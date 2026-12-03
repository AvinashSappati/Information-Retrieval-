"""Numerical, temporal, unit, entity, and cross-passage consistency reasoning."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence

from src.preprocessing.claim_parser import extract_claim_signals, extract_ranges, extract_years, parse_numbers

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "she",
    "that", "the", "their", "they", "this", "to", "was", "were", "will", "with",
    "about", "after", "before", "between", "during", "each", "every", "more",
    "most", "other", "over", "said", "says", "some", "than", "under", "which",
}

_NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "false", "fake", "hoax", "myth",
    "misleading", "incorrect", "inaccurate", "wrong", "untrue", "debunked",
    "fabricated", "instead", "contrary", "actually", "didnt", "didn't",
    "doesn't", "doesnt", "isn't", "isnt", "wasn't", "wasnt", "aren't",
}

_ENTITY_TOKEN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]{1,}\b")
_WORD_RE = re.compile(r"[a-z0-9']+")

NUMERICAL_FEATURE_NAMES = [
    "claim_num_count",
    "claim_qty_count",
    "claim_year_count",
    "claim_has_pct",
    "claim_has_currency",
    "claim_has_range",
    "ev_has_numbers_rate",
    "any_exact_num_match",
    "any_close_num_match",
    "any_num_mismatch",
    "exact_num_match_rate",
    "min_abs_diff_log",
    "min_rel_diff",
    "mean_rel_diff",
    "best_num_ratio_sim",
    "scale_power10_mismatch",
    "unit_or_type_match",
    "entity_overlap_top1",
    "entity_overlap_max",
    "content_recall_top1",
    "content_recall_max",
    "year_exact_match_rate",
    "year_min_abs_diff",
    "year_conflict_flag",
    "range_overlap_flag",
    "ev_num_spread_log",
    "negation_cue_top1",
    "negation_cue_rate",
]


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOPWORDS and len(w) > 1}


def _entity_tokens(text: str) -> set[str]:
    caps = {t.lower() for t in _ENTITY_TOKEN_RE.findall(text or "") if t.lower() not in _STOPWORDS}
    if caps:
        return caps
    # Corpus snippets are often lowercased: fall back to longer non-stopword tokens
    return {w for w in _content_words(text) if len(w) >= 4 and not w.isdigit()}


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom


def _is_power10_mismatch(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    ratio = max(a, b) / max(min(a, b), 1e-9)
    for k in (10.0, 100.0, 1000.0, 1e5, 1e6, 1e7):
        if abs(ratio - k) / k < 0.05:
            return 1.0
    return 0.0


def _negation_count(text: str) -> int:
    toks = _WORD_RE.findall((text or "").lower())
    return sum(1 for t in toks if t in _NEGATION_WORDS)


def compute_numerical_features_for_claim(
    claim_text: str,
    hits: Sequence[Dict[str, Any]],
    top_k: int = 5,
) -> List[float]:
    """Extract numerical, temporal, entity, unit, and consistency features for one claim."""
    top_hits = list(hits[:top_k])
    sig = extract_claim_signals(claim_text)
    c_parsed = sig["parsed_numbers"]
    c_qtys = sig["quantities"]
    c_years = sig["years"]
    c_ranges = sig["ranges"]
    c_entities = _entity_tokens(claim_text)
    c_content = _content_words(claim_text)

    if not top_hits:
        return [
            float(sig["num_count"]),
            float(sig["quantity_count"]),
            float(sig["year_count"]),
            1.0 if sig["has_percentage"] else 0.0,
            1.0 if sig["has_currency"] else 0.0,
            1.0 if sig["has_range"] else 0.0,
        ] + [0.0] * (len(NUMERICAL_FEATURE_NAMES) - 6)

    ev_has_nums = 0
    exact_matches = 0
    close_matches = 0
    mismatches = 0
    best_abs_diff = float("inf")
    best_rel_diff = float("inf")
    rel_diffs: List[float] = []
    best_ratio_sim = 0.0
    power10_flag = 0.0
    unit_type_match = 0.0

    ent_overlaps: List[float] = []
    content_recalls: List[float] = []
    year_matches = 0
    year_min_diff = float("inf")
    year_conflict = 0.0
    range_overlap = 0.0
    matched_ev_vals: List[float] = []
    neg_counts: List[int] = []

    for h in top_hits:
        etext = h.get("text", "")
        e_parsed = parse_numbers(etext)
        e_qtys = [p["scaled_value"] for p in e_parsed if not p["is_likely_year"]]
        e_years = extract_years(etext)
        e_ranges = extract_ranges(etext)
        e_content = _content_words(etext)

        if e_qtys or e_years:
            ev_has_nums += 1

        if c_entities:
            ent_overlaps.append(len(c_entities & e_content) / len(c_entities))
        else:
            ent_overlaps.append(0.0)

        if c_content:
            content_recalls.append(len(c_content & e_content) / len(c_content))
        else:
            content_recalls.append(0.0)

        neg_counts.append(_negation_count(etext))

        # Quantity alignment within snippet
        if c_qtys and e_qtys:
            for cq in c_qtys:
                diffs = [(_rel_diff(cq, eq), abs(cq - eq), eq) for eq in e_qtys]
                rd, ad, closest_eq = min(diffs, key=lambda x: x[0])
                rel_diffs.append(min(rd, 5.0))
                matched_ev_vals.append(closest_eq)
                best_abs_diff = min(best_abs_diff, ad)
                best_rel_diff = min(best_rel_diff, rd)
                if max(abs(cq), abs(closest_eq)) > 0:
                    sim = min(abs(cq), abs(closest_eq)) / max(abs(cq), abs(closest_eq))
                    best_ratio_sim = max(best_ratio_sim, sim)
                if rd <= 0.01:
                    exact_matches += 1
                elif rd <= 0.05:
                    close_matches += 1
                else:
                    mismatches += 1
                # Also inspect all quantities in the snippet for scale/alternative-figure corrections
                for alt_rd, _, alt_eq in diffs:
                    if alt_rd > 0.05 and _is_power10_mismatch(cq, alt_eq):
                        power10_flag = 1.0

        # Unit / type compatibility
        e_has_pct = any(p["is_percentage"] for p in e_parsed)
        e_has_cur = any(p["currency"] is not None for p in e_parsed)
        if (sig["has_percentage"] and e_has_pct) or (sig["has_currency"] and e_has_cur):
            unit_type_match = 1.0
        elif any(p["scale"] for p in c_parsed) and any(p["scale"] for p in e_parsed):
            c_scales = {p["scale"] for p in c_parsed if p["scale"]}
            e_scales = {p["scale"] for p in e_parsed if p["scale"]}
            if c_scales & e_scales:
                unit_type_match = 1.0

        # Year alignment
        if c_years and e_years:
            if set(c_years) & set(e_years):
                year_matches += 1
                year_min_diff = 0.0
            else:
                year_conflict = 1.0
                for cy in c_years:
                    for ey in e_years:
                        year_min_diff = min(year_min_diff, float(abs(cy - ey)))

        # Range overlap
        if c_ranges and e_qtys:
            for lo, hi in c_ranges:
                if any(lo <= eq <= hi for eq in e_qtys):
                    range_overlap = 1.0
        if e_ranges and c_qtys:
            for lo, hi in e_ranges:
                if any(lo <= cq <= hi for cq in c_qtys):
                    range_overlap = 1.0

    total_comparisons = max(exact_matches + close_matches + mismatches, 1)
    min_abs_log = math.log1p(best_abs_diff) if best_abs_diff < float("inf") else 0.0
    min_rel_clamped = min(best_rel_diff, 5.0) if best_rel_diff < float("inf") else 1.0
    mean_rel = sum(rel_diffs) / len(rel_diffs) if rel_diffs else 1.0
    year_min_diff_out = min(year_min_diff, 100.0) if year_min_diff < float("inf") else 0.0

    # Cross-passage spread of matched evidence numbers
    if len(matched_ev_vals) >= 2:
        mean_v = sum(matched_ev_vals) / len(matched_ev_vals)
        var_v = sum((v - mean_v) ** 2 for v in matched_ev_vals) / len(matched_ev_vals)
        spread_log = math.log1p(math.sqrt(var_v))
    else:
        spread_log = 0.0

    return [
        float(sig["num_count"]),
        float(sig["quantity_count"]),
        float(sig["year_count"]),
        1.0 if sig["has_percentage"] else 0.0,
        1.0 if sig["has_currency"] else 0.0,
        1.0 if sig["has_range"] else 0.0,
        ev_has_nums / len(top_hits),
        1.0 if exact_matches > 0 else 0.0,
        1.0 if close_matches > 0 else 0.0,
        1.0 if mismatches > 0 and exact_matches == 0 else 0.0,
        exact_matches / total_comparisons if (exact_matches + close_matches + mismatches) > 0 else 0.0,
        min_abs_log,
        min_rel_clamped,
        mean_rel,
        best_ratio_sim,
        power10_flag,
        unit_type_match,
        ent_overlaps[0] if ent_overlaps else 0.0,
        max(ent_overlaps) if ent_overlaps else 0.0,
        content_recalls[0] if content_recalls else 0.0,
        max(content_recalls) if content_recalls else 0.0,
        year_matches / len(top_hits) if c_years else 0.0,
        year_min_diff_out,
        year_conflict,
        range_overlap,
        spread_log,
        float(neg_counts[0]) if neg_counts else 0.0,
        sum(1 for n in neg_counts if n > 0) / len(top_hits),
    ]


def extract_numerical_feature_matrix(
    claims: Sequence[Dict[str, Any]],
    retrieval_rows: Sequence[Dict[str, Any]],
    top_k: int = 5,
) -> List[List[float]]:
    """Compute numerical/temporal feature matrix aligned with claims."""
    assert len(claims) == len(retrieval_rows)
    return [
        compute_numerical_features_for_claim(c["claim"], r.get("hits") or [], top_k=top_k)
        for c, r in zip(claims, retrieval_rows)
    ]
