"""Deterministic synthetic dataset generator for Smart Resume-to-Job Matching Assistant.

Uses an isolated ``random.Random(seed)`` instance, a fixed UTC 6-month timestamp
anchor, sorted compact JSONL serialization, and LF newlines so outputs are
byte-identical across repeated runs and operating systems with zero API keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_SEED = 42
NUM_CANDIDATES = 300
NUM_JOBS = 60
NUM_OUTCOMES = 1200

# Fixed UTC window spanning exactly 183 days (~6 months) so repeated runs on
# different dates remain byte-identical.
WINDOW_START = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 11, 30, 23, 59, 59, tzinfo=timezone.utc)
JOB_POST_MAX_DAY_OFFSET = 160

CITIES: tuple[str, ...] = (
    "Karachi",
    "Lahore",
    "Islamabad",
    "Rawalpindi",
    "Faisalabad",
    "Multan",
    "Peshawar",
    "Hyderabad",
    "Remote",
)

# Canonical skill key -> realistic messy variants (mixed casing, whitespace, aliases).
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("Python", "python ", " PYTHON", "Python 3", "py"),
    "javascript": ("JavaScript", "JS", "js ", "Javascript"),
    "typescript": ("TypeScript", "TS", "ts ", "Typescript"),
    "nodejs": ("Node.js", "NodeJS", "node js", "node "),
    "react": ("React", "React.js", "ReactJS", "react "),
    "fastapi": ("FastAPI", "fast api", "fastapi "),
    "sql": ("SQL", "sql ", "SQL queries", "sql"),
    "postgresql": ("PostgreSQL", "Postgres", "postgres ", "PGSQL"),
    "machine_learning": ("Machine Learning", "ML", "machine learning ", "ml"),
    "nlp": ("NLP", "Natural Language Processing", "nlp "),
    "scikit_learn": ("scikit-learn", "sklearn", "Scikit Learn", "scikit-learn "),
    "pytorch": ("PyTorch", "pytorch ", "Pytorch"),
    "docker": ("Docker", "docker ", "DOCKER"),
    "aws": ("AWS", "Amazon Web Services", "aws "),
    "kubernetes": ("Kubernetes", "K8s", "k8s "),
    "git": ("Git", "git ", "GitHub"),
    "pandas": ("Pandas", "pandas ", "PANDAS"),
    "data_analysis": ("Data Analysis", "data analytics ", "Analytics"),
}

ALL_CANONICAL_SKILLS: tuple[str, ...] = tuple(SKILL_ALIASES.keys())

ROLE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "title": "Junior ML Engineer",
        "min_exp": 0,
        "core": ("python", "machine_learning", "scikit_learn", "pandas"),
        "bonus": ("sql", "nlp", "pytorch", "git", "docker"),
    },
    {
        "title": "NLP Engineer",
        "min_exp": 2,
        "core": ("python", "nlp", "pytorch", "machine_learning"),
        "bonus": ("scikit_learn", "fastapi", "docker", "aws", "git"),
    },
    {
        "title": "Applied AI Engineer",
        "min_exp": 2,
        "core": ("python", "machine_learning", "fastapi", "docker"),
        "bonus": ("nlp", "pytorch", "postgresql", "aws", "kubernetes"),
    },
    {
        "title": "Data Analyst",
        "min_exp": 0,
        "core": ("sql", "pandas", "data_analysis"),
        "bonus": ("python", "postgresql", "git", "scikit_learn"),
    },
    {
        "title": "Backend Python Developer",
        "min_exp": 1,
        "core": ("python", "fastapi", "postgresql", "sql"),
        "bonus": ("docker", "aws", "git", "kubernetes"),
    },
    {
        "title": "Full Stack Engineer (Node/React)",
        "min_exp": 1,
        "core": ("javascript", "nodejs", "react", "git"),
        "bonus": ("typescript", "postgresql", "docker", "aws", "sql"),
    },
    {
        "title": "Data Scientist",
        "min_exp": 2,
        "core": ("python", "pandas", "scikit_learn", "sql"),
        "bonus": ("machine_learning", "nlp", "pytorch", "data_analysis", "git"),
    },
    {
        "title": "MLOps Engineer",
        "min_exp": 3,
        "core": ("python", "docker", "kubernetes", "aws"),
        "bonus": ("git", "fastapi", "postgresql", "machine_learning"),
    },
)

CANDIDATE_TRACK_POOLS: dict[str, tuple[str, ...]] = {
    "ml": ("python", "machine_learning", "scikit_learn", "pandas", "nlp", "pytorch", "sql", "git"),
    "backend": ("python", "fastapi", "sql", "postgresql", "docker", "aws", "kubernetes", "git"),
    "fullstack": ("javascript", "typescript", "nodejs", "react", "postgresql", "sql", "docker", "git"),
    "data": ("sql", "pandas", "data_analysis", "python", "postgresql", "scikit_learn", "git"),
}

FRESH_GRAD_TEMPLATES: tuple[str, ...] = (
    "Recent CS graduate based in {city}. Completed coursework and capstone projects using {skills}. Eager to join an engineering team.",
    "Entry-level developer from {city} with hands-on university lab experience in {skills}. Seeking my first full-time technical role.",
    "Fresh graduate ({city}). Built small portfolio prototypes with {skills} and comfortable learning production workflows.",
)

EXPERIENCED_TEMPLATES: tuple[str, ...] = (
    "{years} years of software and data experience based in {city}. Delivered production workflows using {skills}.",
    "Engineer in {city} with {years} yrs building APIs, pipelines, and applied ML features with {skills}.",
    "Results-focused practitioner ({years}+ years, {city}). Core hands-on stack includes {skills}.",
)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sample_alias(rng: random.Random, canonical_skill: str) -> str:
    return rng.choice(SKILL_ALIASES[canonical_skill])


def _generate_candidates(
    rng: random.Random,
    count: int,
) -> tuple[list[dict[str, Any]], list[frozenset[str]]]:
    candidates: list[dict[str, Any]] = []
    canonical_sets: list[frozenset[str]] = []
    tracks = tuple(CANDIDATE_TRACK_POOLS.keys())

    for idx in range(1, count + 1):
        candidate_id = f"CAND-{idx:04d}"
        city = rng.choice(CITIES)
        is_fresh_grad = rng.random() < 0.24
        if is_fresh_grad:
            years_exp = 0
            skill_count = rng.randint(1, 3)
        else:
            years_exp = rng.randint(1, 10)
            skill_count = rng.randint(3, 8)

        track = rng.choice(tracks)
        primary_pool = list(CANDIDATE_TRACK_POOLS[track])
        rng.shuffle(primary_pool)
        chosen = primary_pool[: min(skill_count, len(primary_pool))]

        # Occasionally add a cross-track skill for realism.
        if len(chosen) < skill_count or (not is_fresh_grad and rng.random() < 0.35):
            extras = [s for s in ALL_CANONICAL_SKILLS if s not in chosen]
            if extras:
                extra_n = min(len(extras), max(1, skill_count - len(chosen)))
                chosen.extend(rng.sample(extras, extra_n))

        raw_skills = [_sample_alias(rng, skill) for skill in chosen]
        readable_skills = ", ".join(s.strip() for s in raw_skills)

        if is_fresh_grad:
            resume_text = rng.choice(FRESH_GRAD_TEMPLATES).format(city=city, skills=readable_skills)
        else:
            resume_text = rng.choice(EXPERIENCED_TEMPLATES).format(
                years=years_exp,
                city=city,
                skills=readable_skills,
            )

        candidates.append(
            {
                "candidate_id": candidate_id,
                "city": city,
                "years_exp": years_exp,
                "raw_skills": raw_skills,
                "resume_text": resume_text,
            }
        )
        canonical_sets.append(frozenset(chosen))

    return candidates, canonical_sets


def _generate_jobs(
    rng: random.Random,
    count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jobs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    max_offset_seconds = JOB_POST_MAX_DAY_OFFSET * 86400

    for idx in range(1, count + 1):
        job_id = f"JOB-{idx:03d}"
        template = rng.choice(ROLE_TEMPLATES)
        core = list(template["core"])
        bonus = list(template["bonus"])

        # Require 3-4 core skills and 1-3 preferred skills with realistic casing/aliases.
        req_count = min(len(core), rng.randint(3, 4))
        req_canonical = rng.sample(core, req_count)
        pref_pool = [s for s in bonus if s not in req_canonical]
        pref_count = min(len(pref_pool), rng.randint(1, 3))
        pref_canonical = rng.sample(pref_pool, pref_count)

        # Anchor first job at day 0 so dataset always spans the full ~6 months.
        if idx == 1:
            created_dt = WINDOW_START + timedelta(hours=9)
        else:
            offset_sec = rng.randint(0, max_offset_seconds)
            created_dt = WINDOW_START + timedelta(seconds=offset_sec)

        jobs.append(
            {
                "job_id": job_id,
                "title": template["title"],
                "required_skills": [_sample_alias(rng, s) for s in req_canonical],
                "preferred_skills": [_sample_alias(rng, s) for s in pref_canonical],
                "created_at": _format_utc(created_dt),
            }
        )
        meta.append(
            {
                "job_id": job_id,
                "min_exp": int(template["min_exp"]),
                "required": frozenset(req_canonical),
                "preferred": frozenset(pref_canonical),
                "created_dt": created_dt,
            }
        )

    return jobs, meta


def _generate_outcomes(
    rng: random.Random,
    candidates: list[dict[str, Any]],
    candidate_skills: list[frozenset[str]],
    job_meta: list[dict[str, Any]],
    count: int,
) -> list[dict[str, Any]]:
    max_pairs = len(candidates) * len(job_meta)
    if count > max_pairs:
        raise ValueError(f"Requested {count} outcomes, exceeding {max_pairs} unique candidate-job pairs.")

    # Choose unique (candidate_idx, job_idx) pairs deterministically.
    chosen_indices = rng.sample(range(max_pairs), count)
    num_jobs = len(job_meta)
    outcomes: list[dict[str, Any]] = []

    for pair_id in chosen_indices:
        c_idx, j_idx = divmod(pair_id, num_jobs)
        cand = candidates[c_idx]
        c_skills = candidate_skills[c_idx]
        j_info = job_meta[j_idx]

        created_dt: datetime = j_info["created_dt"]
        earliest_apply = created_dt + timedelta(minutes=5)
        span_seconds = max(60, int((WINDOW_END - earliest_apply).total_seconds()))
        applied_dt = earliest_apply + timedelta(seconds=rng.randint(0, span_seconds))

        # Weak realistic hiring signal + noise for downstream Week 3 ML modeling.
        req_total = max(1, len(j_info["required"]))
        pref_total = max(1, len(j_info["preferred"]))
        req_ratio = len(c_skills & j_info["required"]) / req_total
        pref_ratio = len(c_skills & j_info["preferred"]) / pref_total
        exp_fit = 1.0 if cand["years_exp"] >= j_info["min_exp"] else 0.35

        score = 0.55 * req_ratio + 0.15 * pref_ratio + 0.20 * exp_fit
        probability = min(0.90, max(0.05, score + rng.uniform(-0.18, 0.18)))
        shortlisted = 1 if rng.random() < probability else 0

        outcomes.append(
            {
                "candidate_id": cand["candidate_id"],
                "job_id": j_info["job_id"],
                "applied_at": _format_utc(applied_dt),
                "shortlisted": shortlisted,
            }
        )

    outcomes.sort(key=lambda row: (row["applied_at"], row["candidate_id"], row["job_id"]))
    return outcomes


def generate_dataset(
    seed: int = DEFAULT_SEED,
    num_candidates: int = NUM_CANDIDATES,
    num_jobs: int = NUM_JOBS,
    num_outcomes: int = NUM_OUTCOMES,
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic candidates, jobs, and outcomes for the given seed."""
    rng = random.Random(seed)
    candidates, candidate_skills = _generate_candidates(rng, num_candidates)
    jobs, job_meta = _generate_jobs(rng, num_jobs)
    outcomes = _generate_outcomes(rng, candidates, candidate_skills, job_meta, num_outcomes)
    return {
        "candidates": candidates,
        "jobs": jobs,
        "outcomes": outcomes,
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    """Write records as canonical UTF-8 LF JSONL and return file SHA-256 hex digest."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            handle.write(f"{line}\n")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset(dataset: dict[str, list[dict[str, Any]]], output_dir: Path) -> dict[str, str]:
    """Persist dataset splits as byte-identical JSONL files and return SHA-256 digests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}
    for split in ("candidates", "jobs", "outcomes"):
        target = output_dir / f"{split}.jsonl"
        checksums[f"{split}.jsonl"] = _write_jsonl(target, dataset[split])
    return checksums


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic resume-matching JSONL datasets."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Destination directory for JSONL outputs (default: data/synthetic)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = generate_dataset(seed=args.seed)
    checksums = write_dataset(dataset, args.output_dir)
    for split in ("candidates", "jobs", "outcomes"):
        filename = f"{split}.jsonl"
        print(f"{filename}: {len(dataset[split])} rows | sha256={checksums[filename]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
