"""Automated FastAPI TestClient tests for /healthz and /api/v1/match."""

from __future__ import annotations

from fastapi.testclient import TestClient

from matcher.api.main import MAX_RESUME_CHARS, MAX_SKILLS_COUNT, app


def test_healthz_and_openapi_docs() -> None:
    with TestClient(app) as client:
        resp = client.get("/healthz")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {"status": "ok", "model_version": "hybrid-v1.0.0"}

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200

        schema_resp = client.get("/openapi.json")
        assert schema_resp.status_code == 200
        assert "/api/v1/match" in schema_resp.json()["paths"]


def test_match_happy_path_and_lifespan_singleton() -> None:
    payload = {
        "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git, and Pytest.",
        "candidate_years_exp": 1.5,
        "job_title": "Junior AI Engineer",
        "required_skills": ["python", "fastapi", "sql", "docker"],
        "preferred_skills": ["pytest", "redis"],
    }
    with TestClient(app) as client:
        matcher_first = app.state.matcher
        r1 = client.post("/api/v1/match", json=payload)
        assert r1.status_code == 200
        data = r1.json()

        assert data["matched_required"] == ["fastapi", "python", "sql"]
        assert data["missing_required"] == ["docker"]
        assert data["matched_preferred"] == ["pytest"]
        assert data["guardrail_cap_applied"] is False
        assert data["model_version"] == "hybrid-v1.0.0"
        assert 55.0 < data["score"] <= 100.0
        assert data["latency_ms"] >= 0.0
        assert data["request_id"].startswith("req_")
        assert len(data["request_id"]) == 12

        # Second request reuses the exact same lifespan-loaded matcher instance.
        r2 = client.post("/api/v1/match", json=payload)
        assert r2.status_code == 200
        assert app.state.matcher is matcher_first
        assert r2.json()["request_id"] != data["request_id"]


def test_match_missing_required_skills_triggers_cap() -> None:
    payload = {
        "candidate_resume": "Frontend developer with React, CSS, and HTML.",
        "candidate_years_exp": 3.0,
        "job_title": "Backend AI Engineer",
        "required_skills": ["python", "fastapi", "sql", "docker"],
        "preferred_skills": ["pytest", "redis"],
    }
    with TestClient(app) as client:
        resp = client.post("/api/v1/match", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["guardrail_cap_applied"] is True
        assert data["score"] <= 55.0
        assert data["matched_required"] == []
        assert data["missing_required"] == ["docker", "fastapi", "python", "sql"]


def test_match_rejects_invalid_and_oversized_payloads_with_422() -> None:
    with TestClient(app) as client:
        # 1. Oversized resume (> 50KB / 50,000 chars)
        r_big_text = client.post(
            "/api/v1/match",
            json={
                "candidate_resume": "a" * (MAX_RESUME_CHARS + 1),
                "job_title": "AI Engineer",
                "required_skills": ["python"],
            },
        )
        assert r_big_text.status_code == 422

        # 2. Too many skills (> 100)
        r_too_many_skills = client.post(
            "/api/v1/match",
            json={
                "candidate_resume": "Python engineer",
                "job_title": "AI Engineer",
                "required_skills": [f"skill_{i}" for i in range(MAX_SKILLS_COUNT + 1)],
            },
        )
        assert r_too_many_skills.status_code == 422

        # 3. Blank resume / negative experience / unknown extra field
        r_blank = client.post(
            "/api/v1/match",
            json={
                "candidate_resume": "   ",
                "job_title": "AI Engineer",
                "required_skills": ["python"],
            },
        )
        assert r_blank.status_code == 422

        r_neg_exp = client.post(
            "/api/v1/match",
            json={
                "candidate_resume": "Python developer",
                "candidate_years_exp": -2,
                "job_title": "AI Engineer",
            },
        )
        assert r_neg_exp.status_code == 422

        r_extra = client.post(
            "/api/v1/match",
            json={
                "candidate_resume": "Python developer",
                "job_title": "AI Engineer",
                "unexpected_field": "nope",
            },
        )
        assert r_extra.status_code == 422
