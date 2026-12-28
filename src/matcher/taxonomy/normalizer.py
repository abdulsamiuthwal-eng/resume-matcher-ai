"""Deterministic skill extraction and canonical taxonomy normalizer.

Uses explicit boundary lookarounds preserving punctuation skills (``C++``, ``C#``,
``.NET``, ``Node.js``, ``CI/CD``) while blocking false positives on short tokens
such as ``Go`` inside ``Google``, ``R`` inside ``React``, ``C`` inside ``CSS``,
or ``AI`` inside ``email``.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Boundary rules:
# - Left:  must not be preceded by alphanumeric, underscore, +, #, or dot.
# - Right: must not be followed by alphanumeric, underscore, +, #, or dot followed
#          by another identifier character (allows sentence-ending period like "C++.").
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#.])"
_RIGHT_BOUNDARY = r"(?!(?:[A-Za-z0-9_+#]|\.[A-Za-z0-9_]))"

# Short non-English abbreviations (py, js, ts, tf, dl, cv, np) are already protected
# by strict lookaround boundaries (e.g. "py" never matches "happy" or "config.py").
# Keep case check on "ai" so lowercase prose/name tokens do not false-match.
_SHORT_LOWERCASE_AMBIGUOUS = frozenset({"ai"})


class SkillExtractionResult(BaseModel):
    """Structured output contract returned by the taxonomy normalizer."""

    model_config = ConfigDict(frozen=True)

    canonical_skills: list[str] = Field(default_factory=list)
    matched_aliases: list[str] = Field(default_factory=list)


class CompiledTaxonomy:
    """Immutable compiled taxonomy regex and alias lookup table."""

    def __init__(self, taxonomy: dict[str, list[str]]) -> None:
        if not taxonomy or not isinstance(taxonomy, dict):
            raise ValueError("Taxonomy must be a non-empty JSON object mapping canonical -> aliases.")

        alias_to_canonical: dict[str, str] = {}
        for canonical, aliases in taxonomy.items():
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError(f"Invalid canonical skill key: {canonical!r}")
            if not isinstance(aliases, list) or not aliases:
                raise ValueError(f"Skill '{canonical}' must define a non-empty list of aliases.")
            canon_key = canonical.strip().lower()
            for raw_alias in aliases:
                if not isinstance(raw_alias, str) or not raw_alias.strip():
                    raise ValueError(f"Invalid alias {raw_alias!r} under skill '{canonical}'.")
                norm_alias = _normalize_alias_key(raw_alias)
                existing = alias_to_canonical.get(norm_alias)
                if existing is not None and existing != canon_key:
                    raise ValueError(
                        f"Duplicate alias '{raw_alias}' mapped to both '{existing}' and '{canon_key}'."
                    )
                alias_to_canonical[norm_alias] = canon_key

        self.taxonomy = taxonomy
        self.alias_to_canonical = alias_to_canonical

        # Longest-first ordering ensures "C++" beats "C", "Node.js" beats "Node",
        # and "scikit-learn" beats shorter substrings.
        sorted_aliases = sorted(alias_to_canonical.keys(), key=lambda s: (-len(s), s))
        parts: list[str] = []
        for alias in sorted_aliases:
            escaped = re.escape(alias).replace(r"\ ", r"\s+")
            parts.append(escaped)

        union = "|".join(parts)
        self._pattern = re.compile(
            f"{_LEFT_BOUNDARY}({union}){_RIGHT_BOUNDARY}",
            flags=re.IGNORECASE,
        )

    def extract(self, text: str) -> SkillExtractionResult:
        if not isinstance(text, str):
            raise TypeError(f"Expected text to be str, got {type(text).__name__}.")
        if not text.strip():
            return SkillExtractionResult()

        normalized_text = unicodedata.normalize("NFKC", text)
        canonical_set: set[str] = set()
        raw_aliases: list[str] = []
        seen_raw_lower: set[str] = set()

        for match in self._pattern.finditer(normalized_text):
            raw = match.group(1)
            norm_key = _normalize_alias_key(raw)
            canonical = self.alias_to_canonical[norm_key]

            # Guard against English word collisions for ambiguous 2-char abbreviations
            # when embedded in lowercase prose (e.g. "c" / "r" / "go" are handled by
            # lookarounds; handle "go" as verb? Only lowercase ambiguous tokens need case check).
            if norm_key in _SHORT_LOWERCASE_AMBIGUOUS and raw.islower():
                continue

            canonical_set.add(canonical)
            raw_clean = re.sub(r"\s+", " ", raw.strip())
            raw_lower = raw_clean.lower()
            if raw_lower not in seen_raw_lower:
                seen_raw_lower.add(raw_lower)
                raw_aliases.append(raw_clean)

        return SkillExtractionResult(
            canonical_skills=sorted(canonical_set),
            matched_aliases=raw_aliases,
        )


def _normalize_alias_key(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).strip().lower())


def load_taxonomy(taxonomy_path: Path | str | None = None) -> dict[str, list[str]]:
    """Load canonical skill taxonomy JSON from disk."""
    path = Path(taxonomy_path) if taxonomy_path is not None else DEFAULT_TAXONOMY_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Taxonomy file not found: {path}")
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Taxonomy JSON must be an object, got {type(data).__name__}.")
    return data


@lru_cache(maxsize=4)
def _get_compiled(taxonomy_path_str: str) -> CompiledTaxonomy:
    return CompiledTaxonomy(load_taxonomy(taxonomy_path_str))


def extract_skills(text: str, taxonomy_path: Path | str | None = None) -> dict[str, list[str]]:
    """Extract unique sorted canonical skills and raw matched aliases from text.

    Returns a dictionary matching the pipeline contract:
    ``{"canonical_skills": [...], "matched_aliases": [...]}``.
    """
    resolved = str((Path(taxonomy_path) if taxonomy_path else DEFAULT_TAXONOMY_PATH).resolve())
    result = _get_compiled(resolved).extract(text)
    return result.model_dump()


def normalize_skill_list(
    raw_skills: list[str],
    taxonomy_path: Path | str | None = None,
) -> dict[str, list[str]]:
    """Normalize a list of messy skill strings while reporting unmapped entries."""
    if not isinstance(raw_skills, list):
        raise TypeError(f"Expected raw_skills to be list[str], got {type(raw_skills).__name__}.")
    resolved = str((Path(taxonomy_path) if taxonomy_path else DEFAULT_TAXONOMY_PATH).resolve())
    compiler = _get_compiled(resolved)

    canonical_set: set[str] = set()
    matched_aliases: list[str] = []
    seen_alias_lower: set[str] = set()
    unmapped: list[str] = []

    for item in raw_skills:
        if not isinstance(item, str):
            raise TypeError(f"Each skill must be str, got {type(item).__name__}.")
        cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", item).strip())
        if not cleaned:
            continue
        res = compiler.extract(cleaned)
        if not res.canonical_skills:
            if cleaned not in unmapped:
                unmapped.append(cleaned)
            continue
        canonical_set.update(res.canonical_skills)
        for alias in res.matched_aliases:
            if alias.lower() not in seen_alias_lower:
                seen_alias_lower.add(alias.lower())
                matched_aliases.append(alias)

    return {
        "canonical_skills": sorted(canonical_set),
        "matched_aliases": matched_aliases,
        "unmapped_skills": unmapped,
    }
