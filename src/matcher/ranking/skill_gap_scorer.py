"""Deterministic, transparent skill-match and gap scorer.

Provides an explainable 75/25 weighted scorer (required vs. preferred skills)
with O(1) set lookup, whitespace/case normalization, deduplication, and
zero-division-safe edge-case handling.
"""

from __future__ import annotations

from collections.abc import Iterable


def _normalize_skill_set(skills: Iterable[object] | None) -> set[str]:
    """Normalize an iterable of skill values into a deduplicated lowercase set."""
    if skills is None:
        return set()
    normalized: set[str] = set()
    for raw in skills:
        if raw is None:
            continue
        cleaned = str(raw).strip().lower()
        if cleaned:
            normalized.add(cleaned)
    return normalized


def compute_explainable_match(
    candidate_skills: Iterable[object] | None,
    required_skills: Iterable[object] | None,
    preferred_skills: Iterable[object] | None,
) -> dict[str, float | list[str]]:
    """Compute weighted skill-match score and sorted required-skill gaps.

    Weights:
    - 75.0% required skill coverage (defaults to 1.0 when ``required_skills`` is empty)
    - 25.0% preferred skill coverage (defaults to 1.0 when ``preferred_skills`` is empty)
    """
    cand = _normalize_skill_set(candidate_skills)
    req = _normalize_skill_set(required_skills)
    pref = _normalize_skill_set(preferred_skills)

    matched_required = sorted(s for s in req if s in cand)
    missing_required = sorted(s for s in req if s not in cand)
    matched_preferred = cand & pref

    req_ratio = (len(matched_required) / len(req)) if req else 1.0
    pref_ratio = (len(matched_preferred) / len(pref)) if pref else 1.0
    score = round((req_ratio * 75.0) + (pref_ratio * 25.0), 1)

    return {
        "score": score,
        "matched_required": matched_required,
        "missing_required": missing_required,
    }
