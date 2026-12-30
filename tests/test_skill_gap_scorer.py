"""Deterministic unit tests for compute_explainable_match."""

from __future__ import annotations

import pytest

from matcher.ranking.skill_gap_scorer import compute_explainable_match


def test_sample_case_from_briefing() -> None:
    result = compute_explainable_match(
        [" Python ", "SQL", "FastAPI"],
        ["python", "sql", "Docker", "Pytest"],
        ["FastAPI", "Redis"],
    )
    assert result == {
        "score": 50.0,
        "matched_required": ["python", "sql"],
        "missing_required": ["docker", "pytest"],
    }


def test_deduplication_whitespace_and_empty_strings() -> None:
    result = compute_explainable_match(
        ["  Python ", "python", "", "   ", None, "DOCKER"],
        ["python", " PYTHON ", "docker", ""],
        ["", "   "],
    )
    assert result == {
        "score": 100.0,
        "matched_required": ["docker", "python"],
        "missing_required": [],
    }


def test_empty_required_and_preferred_lists_no_zero_division() -> None:
    assert compute_explainable_match([], [], []) == {
        "score": 100.0,
        "matched_required": [],
        "missing_required": [],
    }
    assert compute_explainable_match(["python"], [], ["python", "redis"]) == {
        "score": 87.5,
        "matched_required": [],
        "missing_required": [],
    }
    assert compute_explainable_match(["python"], ["python", "sql"], []) == {
        "score": 62.5,
        "matched_required": ["python"],
        "missing_required": ["sql"],
    }


def test_zero_overlap_returns_zero_score() -> None:
    result = compute_explainable_match(
        ["java", "spring"],
        ["python", "sql"],
        ["fastapi"],
    )
    assert result == {
        "score": 0.0,
        "matched_required": [],
        "missing_required": ["python", "sql"],
    }


def test_deterministic_sorted_outputs_and_score_rounding() -> None:
    result = compute_explainable_match(
        ["FastAPI", "Python", "Redis"],
        ["Zookeeper", "Python", "Airflow"],
        ["Redis", "Docker", "Kubernetes"],
    )
    # req_ratio = 1/3 -> 25.0; pref_ratio = 1/3 -> 8.333... -> 33.3
    assert result["score"] == pytest.approx(33.3)
    assert result["matched_required"] == ["python"]
    assert result["missing_required"] == ["airflow", "zookeeper"]
