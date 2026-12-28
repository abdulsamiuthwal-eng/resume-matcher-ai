"""Deterministic unit tests for the config-driven HybridMatcher."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from matcher.ranking.hybrid_matcher import (
    DEFAULT_CONFIG_PATH,
    HybridMatcher,
    HybridMatcherConfig,
    compute_experience_alignment,
    compute_text_similarity,
    keyword_overlap_baseline,
    load_matcher_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_hybrid_matcher import evaluate_pairs, load_golden_pairs  # noqa: E402


def test_load_default_config_weights_sum_to_one() -> None:
    cfg = load_matcher_config(DEFAULT_CONFIG_PATH)
    total = (
        cfg.weights.mandatory_skill_coverage
        + cfg.weights.preferred_skill_coverage
        + cfg.weights.text_similarity_cosine
        + cfg.weights.experience_alignment
    )
    assert total == pytest.approx(1.0, abs=1e-6)
    assert cfg.guardrails.mandatory_coverage_threshold == pytest.approx(0.50)
    assert cfg.guardrails.mandatory_score_cap == pytest.approx(55.0)
    assert cfg.tfidf.sublinear_tf is True
    assert cfg.tfidf.ngram_range == (1, 2)
    assert cfg.tfidf.stop_words == "english"


def test_config_rejects_invalid_weights_and_missing_file(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(
            {
                "model_version": "bad-v1",
                "weights": {
                    "mandatory_skill_coverage": 0.60,
                    "preferred_skill_coverage": 0.20,
                    "text_similarity_cosine": 0.20,
                    "experience_alignment": 0.20,
                },
                "guardrails": {
                    "mandatory_coverage_threshold": 0.50,
                    "mandatory_score_cap": 55.0,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_matcher_config(bad_path)

    with pytest.raises(FileNotFoundError):
        load_matcher_config(tmp_path / "does_not_exist.json")


def test_mandatory_skill_cap_enforced_below_threshold() -> None:
    matcher = HybridMatcher()
    # Matches only 1 of 4 mandatory skills (0.25 < 0.50), but matches all preferred
    # skills and repeats relevant text to push raw_score well above 55.0.
    result = matcher.score(
        resume_text=(
            "Senior engineer skilled in Python, Docker, Kubernetes, FastAPI, PostgreSQL, "
            "Redis, PyTorch, NLP, CI/CD, AWS, backend microservices and REST APIs."
        ),
        job_text=(
            "Senior engineer skilled in Python, Machine Learning, scikit-learn, SQL, "
            "Docker, Kubernetes, FastAPI, PostgreSQL, Redis, PyTorch, NLP, CI/CD, AWS."
        ),
        required_skills=["python", "machine-learning", "scikit-learn", "sql"],
        preferred_skills=["docker", "kubernetes", "fastapi", "postgresql", "redis"],
        candidate_years_exp=6,
        required_years_exp=3,
    )
    assert result.component_scores.mandatory_skill_coverage == pytest.approx(25.0)
    assert result.guardrail_cap_applied is True
    assert result.final_score <= 55.0
    assert result.guardrail_cap_reason is not None
    assert "machine-learning" in result.missing_required_skills
    assert "scikit-learn" in result.missing_required_skills
    assert "sql" in result.missing_required_skills
    assert result.matched_required_skills == ["python"]


def test_uncapped_when_mandatory_coverage_meets_threshold() -> None:
    matcher = HybridMatcher()
    result = matcher.score(
        resume_text="Experienced with Python, Machine Learning, scikit-learn, PyTorch, Docker.",
        job_text="Junior AI/ML Engineer requiring Python, Machine Learning, scikit-learn, PyTorch, Docker.",
        required_skills=["python", "machine-learning", "scikit-learn"],
        preferred_skills=["pytorch", "docker"],
        candidate_years_exp=2,
        required_years_exp=1,
    )
    assert result.guardrail_cap_applied is False
    assert result.guardrail_cap_reason is None
    assert result.component_scores.mandatory_skill_coverage == pytest.approx(100.0)
    assert result.final_score == result.raw_score
    assert result.final_score > 55.0
    assert result.missing_required_skills == []


def test_component_scores_bounded_and_weighted_sum_matches_raw() -> None:
    matcher = HybridMatcher()
    result = matcher.score(
        resume_text="Built REST APIs with Flask, Python, SQL, and Docker for 2 years.",
        job_text="Backend Engineer using FastAPI, Python, PostgreSQL, and Docker.",
        required_skills=["python", "fastapi", "postgresql"],
        preferred_skills=["docker", "redis"],
        candidate_years_exp=2,
        required_years_exp=3,
    )
    for field_name in (
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    ):
        comp = getattr(result.component_scores, field_name)
        contrib = getattr(result.weighted_contributions, field_name)
        assert 0.0 <= comp <= 100.0
        assert 0.0 <= contrib <= 100.0

    contrib_sum = (
        result.weighted_contributions.mandatory_skill_coverage
        + result.weighted_contributions.preferred_skill_coverage
        + result.weighted_contributions.text_similarity_cosine
        + result.weighted_contributions.experience_alignment
    )
    assert contrib_sum == pytest.approx(result.raw_score, abs=0.05)
    assert 0.0 <= result.final_score <= 100.0


def test_alias_normalization_and_determinism() -> None:
    matcher = HybridMatcher()
    kwargs = dict(
        resume_text="Capstone project using py, ML, sklearn, and k8s containers.",
        job_text="AI/ML Engineer with Python, Machine Learning, scikit-learn, Kubernetes.",
        required_skills=["python", "machine-learning", "scikit-learn"],
        preferred_skills=["kubernetes"],
        candidate_years_exp=0,
        required_years_exp=0,
    )
    r1 = matcher.score(**kwargs)
    r2 = matcher.score(**kwargs)
    assert r1 == r2
    assert r1.matched_required_skills == ["machine-learning", "python", "scikit-learn"]
    assert r1.matched_preferred_skills == ["kubernetes"]

    # Naive keyword overlap misses aliases completely.
    baseline = keyword_overlap_baseline(
        kwargs["resume_text"],
        kwargs["required_skills"],
        kwargs["preferred_skills"],
    )
    assert baseline == 0.0
    assert r1.final_score > baseline


def test_empty_inputs_and_large_resume_guard() -> None:
    cfg = load_matcher_config()
    matcher = HybridMatcher(config=cfg)

    empty_res = matcher.score(
        resume_text="",
        job_text="Python FastAPI Engineer",
        required_skills=["python", "fastapi"],
        preferred_skills=["docker"],
    )
    assert empty_res.component_scores.mandatory_skill_coverage == 0.0
    assert empty_res.component_scores.preferred_skill_coverage == 0.0
    assert empty_res.component_scores.text_similarity_cosine == 0.0
    assert empty_res.final_score == pytest.approx(10.0)  # experience_alignment=100 * 0.10 on 0y role
    assert empty_res.guardrail_cap_applied is True
    assert compute_text_similarity("", "python", cfg) == 0.0
    assert compute_text_similarity("the and of", "to in for", cfg) == 0.0

    # 100 KB resume should remain bounded and fast due to max_text_chars truncation.
    huge_resume = "Python " + ("scalable backend microservice " * 3500)
    t0 = time.perf_counter()
    huge_res = matcher.score(
        resume_text=huge_resume,
        job_text="Python Backend Engineer with FastAPI and PostgreSQL",
        required_skills=["python", "fastapi", "postgresql"],
    )
    assert (time.perf_counter() - t0) < 2.0
    assert 0.0 <= huge_res.final_score <= 55.0
    assert huge_res.guardrail_cap_applied is True


def test_experience_alignment_bounds_and_validation() -> None:
    cfg = load_matcher_config()
    assert compute_experience_alignment(0, 0, cfg) == 1.0
    assert compute_experience_alignment(5, 3, cfg) == 1.0
    assert 0.0 <= compute_experience_alignment(0, 10, cfg) <= 1.0
    with pytest.raises(ValueError):
        compute_experience_alignment(-1, 2, cfg)


def test_golden_benchmark_regression_and_runtime_budget() -> None:
    pairs = load_golden_pairs()
    matcher = HybridMatcher()
    metrics = evaluate_pairs(pairs, matcher)

    assert metrics["pair_count"] == 120
    assert metrics["elapsed_s"] < 10.0
    assert metrics["hybrid"]["precision_at_5"] >= metrics["baseline"]["precision_at_5"]
    assert metrics["hybrid"]["ndcg_at_10"] >= metrics["baseline"]["ndcg_at_10"]
    assert metrics["hybrid"]["hard_neg_rejection_rate"] == 1.0
    assert isinstance(matcher.config, HybridMatcherConfig)
