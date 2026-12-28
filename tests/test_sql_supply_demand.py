"""SQLite verification tests for Week 2 Task 1 (sql/skill_supply_demand.sql)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "skill_supply_demand.sql"


def _run_query(schema_and_seed: str) -> list[dict[str, object]]:
    query = SQL_PATH.read_text(encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(schema_and_seed)
        rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def test_portal_sample_dataset() -> None:
    seed = """
    CREATE TABLE skills (id INT, name TEXT);
    CREATE TABLE candidate_skills (candidate_id INT, skill_id INT, verified INT);
    CREATE TABLE job_skills (job_id INT, skill_id INT, is_active INT);
    INSERT INTO skills VALUES (1,'PyTorch'),(2,'Laravel'),(3,'Rust');
    INSERT INTO candidate_skills VALUES (10,1,1),(11,1,1),(12,1,0),(10,2,1);
    INSERT INTO job_skills VALUES (100,1,1),(101,1,1),(102,1,0),(100,2,1);
    """
    assert _run_query(seed) == [
        {"skill_name": "PyTorch", "verified_candidates": 2, "active_jobs": 2},
        {"skill_name": "Laravel", "verified_candidates": 1, "active_jobs": 1},
        {"skill_name": "Rust", "verified_candidates": 0, "active_jobs": 0},
    ]


def test_handles_duplicates_fanout_nulls_and_ties() -> None:
    seed = """
    CREATE TABLE skills (id INT, name TEXT);
    CREATE TABLE candidate_skills (candidate_id INT, skill_id INT, verified INT);
    CREATE TABLE job_skills (job_id INT, skill_id INT, is_active INT);
    INSERT INTO skills VALUES
        (1, 'Docker'),
        (2, 'Kubernetes'),
        (3, 'Go'),
        (4, 'FastAPI'),
        (5, 'Redis');
    -- Duplicate rows & NULL/0 flags on Docker
    INSERT INTO candidate_skills VALUES
        (10, 1, 1), (10, 1, 1), (11, 1, 1), (12, 1, NULL), (13, 1, 0),
        (20, 2, 0), (21, 2, NULL),
        (30, 3, 1), (31, 3, 1), (32, 3, 1);
    -- Multiple active jobs & duplicate mappings to force M x N fan-out if unguarded
    INSERT INTO job_skills VALUES
        (100, 1, 1), (100, 1, 1), (101, 1, 1), (102, 1, NULL),
        (200, 2, 1), (201, 2, 1),
        (300, 3, 0),
        (400, 4, 1), (401, 4, 1);
    """
    assert _run_query(seed) == [
        {"skill_name": "Docker", "verified_candidates": 2, "active_jobs": 2},
        {"skill_name": "FastAPI", "verified_candidates": 0, "active_jobs": 2},
        {"skill_name": "Kubernetes", "verified_candidates": 0, "active_jobs": 2},
        {"skill_name": "Go", "verified_candidates": 3, "active_jobs": 0},
        {"skill_name": "Redis", "verified_candidates": 0, "active_jobs": 0},
    ]


def test_empty_child_tables_preserve_all_skills() -> None:
    seed = """
    CREATE TABLE skills (id INT, name TEXT);
    CREATE TABLE candidate_skills (candidate_id INT, skill_id INT, verified INT);
    CREATE TABLE job_skills (job_id INT, skill_id INT, is_active INT);
    INSERT INTO skills VALUES (1,'SQL'),(2,'Python');
    """
    assert _run_query(seed) == [
        {"skill_name": "Python", "verified_candidates": 0, "active_jobs": 0},
        {"skill_name": "SQL", "verified_candidates": 0, "active_jobs": 0},
    ]


def test_empty_skills_table_returns_empty_result() -> None:
    seed = """
    CREATE TABLE skills (id INT, name TEXT);
    CREATE TABLE candidate_skills (candidate_id INT, skill_id INT, verified INT);
    CREATE TABLE job_skills (job_id INT, skill_id INT, is_active INT);
    """
    assert _run_query(seed) == []
