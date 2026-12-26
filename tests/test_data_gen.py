"""Reproducibility, schema, and realism tests for matcher.data_gen."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from matcher.data_gen import (
    DEFAULT_SEED,
    NUM_CANDIDATES,
    NUM_JOBS,
    NUM_OUTCOMES,
    generate_dataset,
    write_dataset,
)

CANDIDATE_KEYS = {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
JOB_KEYS = {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
OUTCOME_KEYS = {"candidate_id", "job_id", "applied_at", "shortlisted"}


def _parse_utc(timestamp: str) -> datetime:
    assert timestamp.endswith("Z"), f"Expected UTC Z timestamp, got {timestamp}"
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_generate_dataset_is_deterministic() -> None:
    run1 = generate_dataset(seed=DEFAULT_SEED)
    run2 = generate_dataset(seed=DEFAULT_SEED)
    assert run1 == run2


def test_different_seeds_produce_distinct_datasets() -> None:
    run_a = generate_dataset(seed=42)
    run_b = generate_dataset(seed=99)
    assert run_a != run_b


def test_written_jsonl_files_are_byte_identical(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    digests_a = write_dataset(generate_dataset(seed=42), dir_a)
    digests_b = write_dataset(generate_dataset(seed=42), dir_b)

    assert digests_a == digests_b
    for filename in ("candidates.jsonl", "jobs.jsonl", "outcomes.jsonl"):
        bytes_a = (dir_a / filename).read_bytes()
        bytes_b = (dir_b / filename).read_bytes()
        assert b"\r\n" not in bytes_a, f"CRLF detected in {filename}"
        assert bytes_a == bytes_b, f"Mismatch between runs for {filename}"
        assert _sha256(dir_a / filename) == digests_a[filename]


def test_exact_counts_schemas_and_referential_integrity() -> None:
    dataset = generate_dataset(seed=42)
    candidates = dataset["candidates"]
    jobs = dataset["jobs"]
    outcomes = dataset["outcomes"]

    assert len(candidates) == NUM_CANDIDATES == 300
    assert len(jobs) == NUM_JOBS == 60
    assert len(outcomes) == NUM_OUTCOMES == 1200

    candidate_ids = set()
    for row in candidates:
        assert set(row.keys()) == CANDIDATE_KEYS
        assert row["candidate_id"] not in candidate_ids
        candidate_ids.add(row["candidate_id"])
        assert isinstance(row["city"], str) and row["city"]
        assert isinstance(row["years_exp"], int) and 0 <= row["years_exp"] <= 10
        assert isinstance(row["raw_skills"], list) and len(row["raw_skills"]) >= 1
        assert isinstance(row["resume_text"], str) and len(row["resume_text"]) >= 25

    job_ids = set()
    for row in jobs:
        assert set(row.keys()) == JOB_KEYS
        assert row["job_id"] not in job_ids
        job_ids.add(row["job_id"])
        assert isinstance(row["title"], str) and row["title"]
        assert isinstance(row["required_skills"], list) and len(row["required_skills"]) >= 1
        assert isinstance(row["preferred_skills"], list) and len(row["preferred_skills"]) >= 1
        _parse_utc(row["created_at"])

    seen_pairs = set()
    shortlisted_values = set()
    for row in outcomes:
        assert set(row.keys()) == OUTCOME_KEYS
        assert row["candidate_id"] in candidate_ids
        assert row["job_id"] in job_ids
        pair = (row["candidate_id"], row["job_id"])
        assert pair not in seen_pairs, f"Duplicate outcome pair {pair}"
        seen_pairs.add(pair)
        assert row["shortlisted"] in (0, 1)
        shortlisted_values.add(row["shortlisted"])

    assert shortlisted_values == {0, 1}


def test_six_month_timestamp_span_and_causal_ordering() -> None:
    dataset = generate_dataset(seed=42)
    job_created = {row["job_id"]: _parse_utc(row["created_at"]) for row in dataset["jobs"]}

    applied_times = []
    for row in dataset["outcomes"]:
        applied_dt = _parse_utc(row["applied_at"])
        applied_times.append(applied_dt)
        assert applied_dt >= job_created[row["job_id"]], (
            f"Candidate {row['candidate_id']} applied before {row['job_id']} was created"
        )

    span_days = (max(applied_times) - min(applied_times)).days
    assert 150 <= span_days <= 185, f"Expected ~6-month span, got {span_days} days"


def test_realistic_messiness_aliases_and_fresh_grads() -> None:
    dataset = generate_dataset(seed=42)
    candidates = dataset["candidates"]

    all_skills = [skill for row in candidates for skill in row["raw_skills"]]
    for job in dataset["jobs"]:
        all_skills.extend(job["required_skills"])
        all_skills.extend(job["preferred_skills"])

    # Mixed casing and trailing/leading whitespace realism
    assert any(skill != skill.strip() for skill in all_skills)
    assert any(skill.islower() for skill in (s.strip() for s in all_skills))
    assert "Python" in all_skills and "python " in all_skills

    # Alias variation realism
    assert "Node.js" in all_skills and "NodeJS" in all_skills
    assert "React" in all_skills and "React.js" in all_skills
    assert "PostgreSQL" in all_skills and "Postgres" in all_skills
    assert "Machine Learning" in all_skills and "ML" in all_skills

    # Sparse fresh-graduate profiles
    fresh_grads = [row for row in candidates if row["years_exp"] == 0]
    assert len(fresh_grads) >= 40
    assert all(1 <= len(row["raw_skills"]) <= 3 for row in fresh_grads)


def test_committed_synthetic_jsonl_matches_generator() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data" / "synthetic"
    expected = generate_dataset(seed=DEFAULT_SEED)

    for split in ("candidates", "jobs", "outcomes"):
        path = data_dir / f"{split}.jsonl"
        assert path.exists(), f"Missing committed dataset file: {path}"
        lines = path.read_text(encoding="utf-8").splitlines()
        loaded = [json.loads(line) for line in lines]
        assert loaded == expected[split], f"Committed {split}.jsonl drifted from seed=42"
