"""Unit tests for canonical skill taxonomy and boundary-safe normalizer."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from matcher.taxonomy.normalizer import (
    CompiledTaxonomy,
    DEFAULT_TAXONOMY_PATH,
    SkillExtractionResult,
    extract_skills,
    load_taxonomy,
    normalize_skill_list,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_taxonomy_meets_minimum_scale_and_integrity() -> None:
    taxonomy = load_taxonomy(DEFAULT_TAXONOMY_PATH)
    assert len(taxonomy) >= 60, f"Expected >=60 canonical skills, got {len(taxonomy)}"
    total_aliases = sum(len(aliases) for aliases in taxonomy.values())
    assert total_aliases >= 80, f"Expected >=80 aliases, got {total_aliases}"
    # Compiling validates no cross-skill alias collisions or empty keys.
    compiled = CompiledTaxonomy(taxonomy)
    assert len(compiled.alias_to_canonical) == total_aliases


def test_matches_punctuation_skills_accurately() -> None:
    text = "Experience with C++, C#, .NET, Node.js, React.js, Vue.js, Next.js, and CI/CD."
    result = extract_skills(text)
    assert result["canonical_skills"] == [
        "ci-cd",
        "cpp",
        "csharp",
        "dotnet",
        "nextjs",
        "nodejs",
        "react",
        "vue",
    ]


def test_matches_punctuation_skills_at_end_of_sentence() -> None:
    text = "Built APIs in Node.js. Migrated legacy services to C++. Maintained enterprise .NET."
    result = extract_skills(text)
    assert set(result["canonical_skills"]) == {"cpp", "dotnet", "nodejs"}


def test_no_false_positive_go_in_google_or_good() -> None:
    text = "Proficient in Google Sheets, Google Analytics, good leadership, and ongoing projects."
    result = extract_skills(text)
    assert "go" not in result["canonical_skills"]


def test_matches_real_go_and_golang() -> None:
    assert extract_skills("Built microservices in Go and PostgreSQL.")["canonical_skills"] == [
        "go",
        "postgresql",
    ]
    assert extract_skills("Backend engineer using Golang")["canonical_skills"] == ["go"]


def test_no_false_positive_r_in_react_redis_rest() -> None:
    text = "React, Redis, Rust, RESTful patterns, and reporting across remote teams."
    result = extract_skills(text)
    assert "r" not in result["canonical_skills"]
    assert {"react", "redis", "rust", "rest-api"} <= set(result["canonical_skills"])


def test_matches_standalone_r_language() -> None:
    result = extract_skills("Statistical modeling in R, Python, and SQL.")
    assert result["canonical_skills"] == ["python", "r", "sql"]


def test_no_false_positive_c_inside_cpp_csharp_css_or_cloud() -> None:
    text = "Expert in C++, C#, CSS3, Cloud, and CI/CD automation."
    result = extract_skills(text)
    assert "c" not in result["canonical_skills"]
    assert {"cpp", "csharp", "css", "ci-cd"} <= set(result["canonical_skills"])


def test_matches_standalone_c_language() -> None:
    result = extract_skills("Embedded systems in C and Linux.")
    assert result["canonical_skills"] == ["c", "linux"]


def test_no_false_positive_ai_or_short_lowercase_in_prose() -> None:
    text = "Send an email to main domain. We trained fair models and kept happy lists of tests."
    result = extract_skills(text)
    for token in ("ai", "python", "typescript", "javascript", "tensorflow", "deep-learning", "numpy"):
        assert token not in result["canonical_skills"]


def test_matches_uppercase_ai_and_ml_acronyms() -> None:
    result = extract_skills("Applied AI, ML, NLP, and LLM evaluation pipelines.")
    assert result["canonical_skills"] == ["ai", "llm", "machine-learning", "nlp"]


def test_handles_messy_aliases_and_extra_whitespace() -> None:
    text = "  NodeJS ,  Vue   3 ,   sklearn ,  Postgres / psql ,  k8s ,  Fast   API ,  PyTorch "
    result = extract_skills(text)
    assert result["canonical_skills"] == [
        "fastapi",
        "kubernetes",
        "nodejs",
        "postgresql",
        "pytorch",
        "scikit-learn",
        "vue",
    ]


def test_deduplicates_canonical_and_raw_aliases_and_sorts_deterministically() -> None:
    text = "Python, python, PYTHON3, py, scikit-learn, sklearn, Scikit Learn, node.js, NodeJS"
    result = extract_skills(text)
    assert result["canonical_skills"] == ["nodejs", "python", "scikit-learn"]
    assert len(result["matched_aliases"]) == len({a.lower() for a in result["matched_aliases"]})


def test_handles_unicode_nfkc_and_multiline_resumes() -> None:
    text = "Skills:\n\t• Ｐｙｔｈｏｎ\n\t• ＦａｓｔＡＰＩ\n\t• Docker\r\n"
    result = extract_skills(text)
    assert result["canonical_skills"] == ["docker", "fastapi", "python"]


def test_empty_and_whitespace_text_return_empty_lists() -> None:
    for blank in ("", "   ", "\n\t\r\n"):
        assert extract_skills(blank) == {"canonical_skills": [], "matched_aliases": []}


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        extract_skills(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        extract_skills(["python"])  # type: ignore[arg-type]


def test_file_paths_in_dot_extensions_do_not_trigger_false_positives() -> None:
    text = "Check config.py, server.js, styles.css, main.go, and script.r in the repo."
    result = extract_skills(text)
    assert result["canonical_skills"] == []


def test_normalize_skill_list_reports_unmapped_skills() -> None:
    res = normalize_skill_list(["python ", "Postgres", "ProprietaryToolX", "  ", "Vue3"])
    assert res["canonical_skills"] == ["postgresql", "python", "vue"]
    assert res["unmapped_skills"] == ["ProprietaryToolX"]


def test_pydantic_result_model_is_frozen_and_typed() -> None:
    model = SkillExtractionResult(canonical_skills=["python"], matched_aliases=["Python"])
    assert model.model_dump() == {"canonical_skills": ["python"], "matched_aliases": ["Python"]}
    with pytest.raises(Exception):
        model.canonical_skills = ["rust"]  # type: ignore[misc]


def test_duplicate_alias_across_canonical_keys_fails_loudly() -> None:
    bad_taxonomy = {"python": ["py"], "pytest": ["py"]}
    with pytest.raises(ValueError, match="Duplicate alias"):
        CompiledTaxonomy(bad_taxonomy)


def test_missing_taxonomy_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_taxonomy(tmp_path / "missing.json")


def test_smoke_extracts_all_300_synthetic_candidates_fast() -> None:
    cand_path = REPO_ROOT / "data" / "synthetic" / "candidates.jsonl"
    resumes = [json.loads(line)["resume_text"] for line in cand_path.read_text(encoding="utf-8").splitlines()]
    assert len(resumes) == 300

    started = time.perf_counter()
    extracted = [extract_skills(text) for text in resumes]
    elapsed = time.perf_counter() - started

    assert all(len(item["canonical_skills"]) >= 1 for item in extracted)
    assert elapsed < 1.0, f"Extraction took too long for 300 resumes: {elapsed:.3f}s"
