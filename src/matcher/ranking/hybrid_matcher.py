"""Config-driven hybrid candidate-to-job matching engine.

Combines canonical taxonomy skill coverage (mandatory + preferred),
sublinear TF-IDF cosine similarity, and experience alignment with an
explicit mandatory-skill guardrail cap. Designed for deterministic,
sub-10ms CPU execution with zero GPU dependency.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.normalizer import DEFAULT_TAXONOMY_PATH, extract_skills

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "hybrid_matcher.json"
_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+", flags=re.IGNORECASE)


class WeightConfig(BaseModel):
    """Relative fusion weights for each ranking component (must sum to 1.0)."""

    model_config = ConfigDict(frozen=True)

    mandatory_skill_coverage: float = Field(ge=0.0, le=1.0)
    preferred_skill_coverage: float = Field(ge=0.0, le=1.0)
    text_similarity_cosine: float = Field(ge=0.0, le=1.0)
    experience_alignment: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> "WeightConfig":
        total = (
            self.mandatory_skill_coverage
            + self.preferred_skill_coverage
            + self.text_similarity_cosine
            + self.experience_alignment
        )
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"Hybrid matcher weights must sum to 1.0, got {total:.6f}.")
        return self


class GuardrailConfig(BaseModel):
    """Hard guardrail cap when mandatory skill coverage falls below threshold."""

    model_config = ConfigDict(frozen=True)

    mandatory_coverage_threshold: float = Field(ge=0.0, le=1.0)
    mandatory_score_cap: float = Field(ge=0.0, le=100.0)


class TfidfConfig(BaseModel):
    """scikit-learn TfidfVectorizer parameters for lexical-semantic similarity."""

    model_config = ConfigDict(frozen=True)

    sublinear_tf: bool = True
    ngram_range: tuple[int, int] = (1, 2)
    stop_words: str | None = "english"

    @model_validator(mode="after")
    def validate_ngram_range(self) -> "TfidfConfig":
        low, high = self.ngram_range
        if low < 1 or high < low:
            raise ValueError(f"Invalid ngram_range: {self.ngram_range}.")
        return self


class ExperienceConfig(BaseModel):
    """Parameters governing years-of-experience alignment decay."""

    model_config = ConfigDict(frozen=True)

    default_min_years: float = Field(default=0.0, ge=0.0)
    decay_per_missing_year: float = Field(default=0.15, ge=0.0, le=1.0)
    min_alignment_score: float = Field(default=0.20, ge=0.0, le=1.0)


class LimitsConfig(BaseModel):
    """Operational safety bounds to guard CPU latency and prevent ReDoS."""

    model_config = ConfigDict(frozen=True)

    max_text_chars: int = Field(default=50_000, gt=0)


class HybridMatcherConfig(BaseModel):
    """Validated JSON/YAML configuration contract for HybridMatcher."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_version: str = Field(min_length=1)
    weights: WeightConfig
    guardrails: GuardrailConfig
    tfidf: TfidfConfig = Field(default_factory=TfidfConfig)
    experience: ExperienceConfig = Field(default_factory=ExperienceConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)


class ComponentBreakdown(BaseModel):
    """Per-component scoring values normalized on a 0.0-100.0 scale."""

    model_config = ConfigDict(frozen=True)

    mandatory_skill_coverage: float = Field(ge=0.0, le=100.0)
    preferred_skill_coverage: float = Field(ge=0.0, le=100.0)
    text_similarity_cosine: float = Field(ge=0.0, le=100.0)
    experience_alignment: float = Field(ge=0.0, le=100.0)


class MatchResult(BaseModel):
    """Explainable scoring payload returned for a candidate-job pair."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_version: str
    final_score: float = Field(ge=0.0, le=100.0)
    raw_score: float = Field(ge=0.0, le=100.0)
    guardrail_cap_applied: bool
    guardrail_cap_reason: str | None = None
    matched_required_skills: list[str] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(default_factory=list)
    matched_preferred_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    component_scores: ComponentBreakdown
    weighted_contributions: ComponentBreakdown


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _canonicalize_list(skills: list[str], taxonomy_path: Path | str) -> list[str]:
    cleaned: set[str] = set()
    for skill in skills:
        norm = skill.strip().lower()
        if not norm:
            continue
        extracted = extract_skills(skill, taxonomy_path=taxonomy_path)["canonical_skills"]
        if extracted:
            cleaned.update(extracted)
        else:
            cleaned.add(norm)
    return sorted(cleaned)


def load_matcher_config(config_path: Path | str | None = None) -> HybridMatcherConfig:
    """Load and validate hybrid matcher configuration from JSON file."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Hybrid matcher config not found: {path}")
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Matcher config JSON must be an object, got {type(raw).__name__}.")
    return HybridMatcherConfig.model_validate(raw)


def compute_text_similarity(
    resume_text: str,
    job_text: str,
    config: HybridMatcherConfig,
) -> float:
    """Compute sublinear TF-IDF cosine similarity bounded in [0.0, 1.0]."""
    max_chars = config.limits.max_text_chars
    left = (resume_text or "")[:max_chars].strip()
    right = (job_text or "")[:max_chars].strip()
    if not left or not right:
        return 0.0

    vectorizer = TfidfVectorizer(
        sublinear_tf=config.tfidf.sublinear_tf,
        ngram_range=config.tfidf.ngram_range,
        stop_words=config.tfidf.stop_words,
    )
    try:
        matrix = vectorizer.fit_transform([left, right])
    except ValueError:
        # Empty vocabulary after stop-word removal / punctuation-only text.
        return 0.0

    sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
    if math.isnan(sim):
        return 0.0
    return _clamp(sim, 0.0, 1.0)


def compute_experience_alignment(
    candidate_years_exp: float,
    required_years_exp: float,
    config: HybridMatcherConfig,
) -> float:
    """Compute experience alignment score bounded in [0.0, 1.0]."""
    if candidate_years_exp < 0 or required_years_exp < 0:
        raise ValueError("Years of experience must be non-negative.")
    if required_years_exp <= 0.0 or candidate_years_exp >= required_years_exp:
        return 1.0

    gap = required_years_exp - candidate_years_exp
    raw = 1.0 - (gap * config.experience.decay_per_missing_year)
    return _clamp(raw, config.experience.min_alignment_score, 1.0)


def keyword_overlap_baseline(
    resume_text: str,
    required_skills: list[str],
    preferred_skills: list[str] | None = None,
) -> float:
    """Simple baseline: pure lowercase token overlap without taxonomy or cap.

    Returns a score on the 0.0-100.0 scale for apples-to-apples comparison
    against ``HybridMatcher``.
    """
    preferred = preferred_skills or []
    target_skills = [s.strip().lower() for s in (*required_skills, *preferred) if s.strip()]
    if not target_skills:
        return 0.0

    resume_tokens = {tok.lower().strip(".,;:") for tok in _TOKEN_RE.findall(resume_text or "")}
    matched = sum(1 for skill in target_skills if skill in resume_tokens)
    return round(_clamp(matched / len(target_skills), 0.0, 1.0) * 100.0, 2)


class HybridMatcher:
    """Deterministic hybrid candidate-to-job ranker."""

    def __init__(
        self,
        config: HybridMatcherConfig | None = None,
        config_path: Path | str | None = None,
        taxonomy_path: Path | str | None = None,
    ) -> None:
        if config is not None and config_path is not None:
            raise ValueError("Provide either 'config' or 'config_path', not both.")
        self.config = config if config is not None else load_matcher_config(config_path)
        self.taxonomy_path = (
            Path(taxonomy_path) if taxonomy_path is not None else DEFAULT_TAXONOMY_PATH
        )

    def score(
        self,
        resume_text: str,
        job_text: str,
        required_skills: list[str],
        preferred_skills: list[str] | None = None,
        candidate_skills: list[str] | None = None,
        candidate_years_exp: float = 0.0,
        required_years_exp: float | None = None,
    ) -> MatchResult:
        """Score a single candidate-job pair with full attribution breakdown."""
        max_chars = self.config.limits.max_text_chars
        bounded_resume = (resume_text or "")[:max_chars]
        bounded_job = (job_text or "")[:max_chars]

        req_canonical = _canonicalize_list(required_skills, self.taxonomy_path)
        pref_canonical = _canonicalize_list(preferred_skills or [], self.taxonomy_path)

        cand_set: set[str] = set(
            extract_skills(bounded_resume, taxonomy_path=self.taxonomy_path)["canonical_skills"]
        )
        if candidate_skills:
            cand_set.update(_canonicalize_list(candidate_skills, self.taxonomy_path))

        matched_required = [s for s in req_canonical if s in cand_set]
        missing_required = [s for s in req_canonical if s not in cand_set]
        matched_preferred = [s for s in pref_canonical if s in cand_set]
        missing_preferred = [s for s in pref_canonical if s not in cand_set]

        mandatory_cov = len(matched_required) / len(req_canonical) if req_canonical else 1.0
        preferred_cov = len(matched_preferred) / len(pref_canonical) if pref_canonical else 1.0
        text_sim = compute_text_similarity(bounded_resume, bounded_job, self.config)
        min_years = (
            self.config.experience.default_min_years
            if required_years_exp is None
            else required_years_exp
        )
        exp_align = compute_experience_alignment(candidate_years_exp, min_years, self.config)

        w = self.config.weights
        c_mandatory = _clamp(mandatory_cov * 100.0, 0.0, 100.0)
        c_preferred = _clamp(preferred_cov * 100.0, 0.0, 100.0)
        c_text = _clamp(text_sim * 100.0, 0.0, 100.0)
        c_exp = _clamp(exp_align * 100.0, 0.0, 100.0)

        w_mandatory = w.mandatory_skill_coverage * c_mandatory
        w_preferred = w.preferred_skill_coverage * c_preferred
        w_text = w.text_similarity_cosine * c_text
        w_exp = w.experience_alignment * c_exp

        raw_score = _clamp(w_mandatory + w_preferred + w_text + w_exp, 0.0, 100.0)

        threshold = self.config.guardrails.mandatory_coverage_threshold
        cap_value = self.config.guardrails.mandatory_score_cap
        cap_applied = False
        cap_reason: str | None = None
        final_score = raw_score

        if req_canonical and mandatory_cov < threshold and final_score > cap_value:
            final_score = cap_value
            cap_applied = True
            cap_reason = (
                f"mandatory_skill_coverage ({mandatory_cov:.2f}) < {threshold:.2f}; "
                f"capped at {cap_value:.1f}"
            )
        elif req_canonical and mandatory_cov < threshold:
            # Coverage is below threshold; guardrail is active even if raw_score <= cap.
            cap_applied = True
            cap_reason = (
                f"mandatory_skill_coverage ({mandatory_cov:.2f}) < {threshold:.2f}; "
                f"ceiling {cap_value:.1f} active"
            )

        return MatchResult(
            model_version=self.config.model_version,
            final_score=round(final_score, 2),
            raw_score=round(raw_score, 2),
            guardrail_cap_applied=cap_applied,
            guardrail_cap_reason=cap_reason,
            matched_required_skills=matched_required,
            missing_required_skills=missing_required,
            matched_preferred_skills=matched_preferred,
            missing_preferred_skills=missing_preferred,
            component_scores=ComponentBreakdown(
                mandatory_skill_coverage=round(c_mandatory, 2),
                preferred_skill_coverage=round(c_preferred, 2),
                text_similarity_cosine=round(c_text, 2),
                experience_alignment=round(c_exp, 2),
            ),
            weighted_contributions=ComponentBreakdown(
                mandatory_skill_coverage=round(w_mandatory, 2),
                preferred_skill_coverage=round(w_preferred, 2),
                text_similarity_cosine=round(w_text, 2),
                experience_alignment=round(w_exp, 2),
            ),
        )
