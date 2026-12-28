"""Integrity, slice coverage, and anti-leakage tests for Golden Eval Set v1.0.0."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_JSONL = REPO_ROOT / "data" / "golden" / "golden_eval_v1.jsonl"
GOLDEN_SHA = REPO_ROOT / "data" / "golden" / "golden_eval_v1.sha256"
SYNTH_CANDIDATES = REPO_ROOT / "data" / "synthetic" / "candidates.jsonl"
TAXONOMY_JSON = REPO_ROOT / "data" / "taxonomy.json"

REQUIRED_KEYS = {
    "pair_id",
    "role_family",
    "job_title",
    "required_skills",
    "preferred_skills",
    "candidate_years_exp",
    "candidate_raw_skills",
    "resume_text",
    "relevance_label",
    "is_hard_negative",
    "experience_tier",
    "resume_length_bucket",
    "has_seniority_gap",
    "rationale",
    "dataset_version",
}


def _load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_JSONL.read_text(encoding="utf-8").splitlines()]


def test_golden_eval_sha256_lockfile_matches() -> None:
    expected_digest = GOLDEN_SHA.read_text(encoding="utf-8").strip().split()[0]
    raw_bytes = GOLDEN_JSONL.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF detected in golden_eval_v1.jsonl"
    actual_digest = hashlib.sha256(raw_bytes).hexdigest()
    assert actual_digest == expected_digest, "Frozen golden eval set checksum drifted!"


def test_golden_eval_counts_families_labels_and_hard_negatives() -> None:
    rows = _load_golden()
    assert 100 <= len(rows) <= 150
    assert len(rows) == 120

    pair_ids = set()
    for row in rows:
        assert set(row.keys()) == REQUIRED_KEYS
        assert row["pair_id"].startswith("GOLD-")
        assert row["pair_id"] not in pair_ids
        pair_ids.add(row["pair_id"])
        assert row["relevance_label"] in (0, 1, 2, 3)
        assert row["is_hard_negative"] == (row["relevance_label"] == 0)

    families = Counter(row["role_family"] for row in rows)
    assert len(families) >= 4
    assert all(count == 30 for count in families.values())

    labels = Counter(row["relevance_label"] for row in rows)
    assert set(labels.keys()) == {0, 1, 2, 3}

    hard_neg_ratio = sum(1 for r in rows if r["is_hard_negative"]) / len(rows)
    assert hard_neg_ratio >= 0.20, f"Expected >=20% hard negatives, got {hard_neg_ratio:.1%}"


def test_golden_eval_covers_required_slices_and_fresh_grads() -> None:
    rows = _load_golden()
    tiers = Counter(r["experience_tier"] for r in rows)
    lengths = Counter(r["resume_length_bucket"] for r in rows)
    assert tiers["fresh_grad"] >= 20
    assert tiers["experienced"] >= 50
    assert lengths["short"] >= 40
    assert lengths["long"] >= 40
    assert sum(1 for r in rows if r["has_seniority_gap"]) >= 20


def test_golden_eval_is_disjoint_from_synthetic_training_ids() -> None:
    golden_ids = {r["pair_id"] for r in _load_golden()}
    synth_ids = {json.loads(line)["candidate_id"] for line in SYNTH_CANDIDATES.read_text(encoding="utf-8").splitlines()}
    assert golden_ids.isdisjoint(synth_ids)


def test_golden_eval_canonical_skills_exist_in_taxonomy() -> None:
    canonical_skills = set(json.loads(TAXONOMY_JSON.read_text(encoding="utf-8")).keys())
    for row in _load_golden():
        missing = [
            skill
            for skill in row["required_skills"] + row["preferred_skills"]
            if skill not in canonical_skills
        ]
        assert not missing, f"{row['pair_id']} uses unknown canonical skills: {missing}"
