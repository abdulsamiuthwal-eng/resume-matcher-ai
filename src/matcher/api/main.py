"""FastAPI microservice exposing the Resume-to-Job Hybrid Matching Engine.

Loads the config-driven HybridMatcher and compiled taxonomy normalizer once at
application startup via FastAPI's ``lifespan`` context manager, enforces strict
Pydantic v2 request bounds, and returns explainable match scores with
``model_version``, ``latency_ms``, and ``request_id`` observability fields.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from matcher.ranking.hybrid_matcher import ComponentBreakdown, HybridMatcher
from matcher.taxonomy.normalizer import extract_skills

MAX_RESUME_CHARS = 50_000
MAX_SKILLS_COUNT = 100


class HealthResponse(BaseModel):
    """Health-check payload returned by ``GET /healthz``."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    status: str
    model_version: str


class MatchRequest(BaseModel):
    """Strictly validated request contract for ``POST /api/v1/match``."""

    model_config = ConfigDict(extra="forbid")

    candidate_resume: str = Field(..., min_length=1, max_length=MAX_RESUME_CHARS)
    candidate_years_exp: float = Field(default=0.0, ge=0.0, le=70.0)
    job_title: str = Field(..., min_length=1, max_length=200)
    job_description: str | None = Field(default=None, max_length=MAX_RESUME_CHARS)
    required_skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_COUNT)
    preferred_skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_COUNT)
    required_years_exp: float | None = Field(default=None, ge=0.0, le=70.0)

    @field_validator("candidate_resume", "job_title")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank or whitespace-only.")
        return value

    @field_validator("required_skills", "preferred_skills")
    @classmethod
    def validate_skill_items(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in items:
            stripped = item.strip()
            if len(stripped) > 100:
                raise ValueError("Individual skill entry exceeds 100 characters.")
            if stripped:
                cleaned.append(stripped)
        return cleaned


class MatchResponse(BaseModel):
    """Explainable match response returned by ``POST /api/v1/match``."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    score: float = Field(ge=0.0, le=100.0)
    matched_required: list[str] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)
    matched_preferred: list[str] = Field(default_factory=list)
    guardrail_cap_applied: bool
    component_scores: ComponentBreakdown
    model_version: str
    latency_ms: float = Field(ge=0.0)
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load HybridMatcher and warm up compiled taxonomy once at startup."""
    matcher = HybridMatcher()
    # Warm up LRU-cached taxonomy regex compiler before serving traffic.
    extract_skills("python", taxonomy_path=matcher.taxonomy_path)
    app.state.matcher = matcher
    yield


app = FastAPI(
    title="Resume Matcher AI API",
    version="1.0.0",
    description="Explainable hybrid resume-to-job matching microservice.",
    lifespan=lifespan,
)


def _get_matcher(request: Request) -> HybridMatcher:
    matcher = getattr(request.app.state, "matcher", None)
    if matcher is None:
        matcher = HybridMatcher()
        request.app.state.matcher = matcher
    return matcher


@app.get("/healthz", response_model=HealthResponse, tags=["Health"])
def healthz(request: Request) -> HealthResponse:
    """Liveness and model readiness endpoint."""
    matcher = _get_matcher(request)
    return HealthResponse(status="ok", model_version=matcher.config.model_version)


@app.post("/api/v1/match", response_model=MatchResponse, tags=["Matching"])
def match_candidate(payload: MatchRequest, request: Request) -> MatchResponse:
    """Score a candidate resume against job requirements with explainability."""
    t0 = time.perf_counter()
    matcher = _get_matcher(request)

    req_str = ", ".join(payload.required_skills)
    pref_str = ", ".join(payload.preferred_skills)
    extra_desc = f" {payload.job_description.strip()}" if payload.job_description else ""
    job_text = (
        f"{payload.job_title.strip()}."
        f" Required skills: {req_str}."
        f" Preferred skills: {pref_str}."
        f"{extra_desc}"
    )

    result = matcher.score(
        resume_text=payload.candidate_resume,
        job_text=job_text,
        required_skills=payload.required_skills,
        preferred_skills=payload.preferred_skills,
        candidate_years_exp=payload.candidate_years_exp,
        required_years_exp=payload.required_years_exp,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return MatchResponse(
        score=result.final_score,
        matched_required=result.matched_required_skills,
        missing_required=result.missing_required_skills,
        matched_preferred=result.matched_preferred_skills,
        guardrail_cap_applied=result.guardrail_cap_applied,
        component_scores=result.component_scores,
        model_version=result.model_version,
        latency_ms=latency_ms,
        request_id=f"req_{uuid4().hex[:8]}",
    )
