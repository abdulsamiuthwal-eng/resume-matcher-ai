"""Validate embedded API JSON contracts inside docs/RFC-001-matching-pipeline.md."""

from __future__ import annotations

import json
import re
from pathlib import Path

RFC_PATH = Path(__file__).resolve().parents[1] / "docs" / "RFC-001-matching-pipeline.md"

REQUIRED_RESPONSE_KEYS = {
    "candidate_id",
    "job_id",
    "score",
    "raw_score",
    "cap_applied",
    "cap_reason",
    "matched_required",
    "missing_required",
    "matched_preferred",
    "missing_preferred",
    "unmapped_skills",
    "score_breakdown",
    "model_version",
    "fallback_used",
    "latency_ms",
    "upskilling_tip",
    "warnings",
}


def _extract_json_blocks(markdown: str) -> list[dict]:
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", markdown, flags=re.DOTALL)
    return [json.loads(block) for block in blocks]


def test_rfc_exists_and_contains_valid_json_contracts() -> None:
    text = RFC_PATH.read_text(encoding="utf-8")
    payloads = _extract_json_blocks(text)
    assert len(payloads) == 3, f"Expected 1 request + 2 response JSON blocks, got {len(payloads)}"

    request_payload, strong_resp, capped_resp = payloads
    assert {"candidate_id", "job_id", "years_exp", "raw_skills", "resume_text"} <= set(request_payload)

    for resp in (strong_resp, capped_resp):
        assert REQUIRED_RESPONSE_KEYS <= set(resp.keys())
        assert 0.0 <= resp["score"] <= 100.0
        assert set(resp["score_breakdown"].keys()) == {
            "required_skills",
            "preferred_skills",
            "experience_fit",
            "text_similarity",
        }
        assert isinstance(resp["model_version"], str) and resp["model_version"]
        assert isinstance(resp["upskilling_tip"], str) and resp["upskilling_tip"]
        assert abs(sum(resp["score_breakdown"].values()) - resp["raw_score"]) < 0.05

    assert strong_resp["cap_applied"] is False
    assert strong_resp["score"] == strong_resp["raw_score"]
    assert capped_resp["cap_applied"] is True
    assert capped_resp["score"] <= 45.0
    assert capped_resp["raw_score"] > capped_resp["score"]
    assert len(capped_resp["missing_required"]) >= 2
