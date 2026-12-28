"""Build deterministic 120-pair Golden Evaluation Set (v1.0.0) and SHA-256 lockfile.

Pairs use isolated GOLD-XXXX identifiers so they never overlap with synthetic
training/validation splits (CAND-XXXX / JOB-XXX), cover 4 role families evenly,
and include 26.7% hard negatives plus sparse fresh-graduate resumes.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SEED = 2027
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "golden"
JSONL_PATH = OUT_DIR / "golden_eval_v1.jsonl"
SHA_PATH = OUT_DIR / "golden_eval_v1.sha256"

ROLE_SPECS: dict[str, dict[str, object]] = {
    "ai-ml": {
        "job_title": "Junior AI/ML Engineer",
        "required": ["python", "machine-learning", "scikit-learn"],
        "preferred": ["pytorch", "nlp", "docker"],
        "label_3_skills": [
            ["Python", "Machine Learning", "scikit-learn", "PyTorch", "NLP", "Docker"],
            ["python ", "ML", "sklearn", "PyTorch", "Docker", "FastAPI"],
        ],
        "label_2_skills": [
            ["Python", "Machine Learning", "scikit-learn", "Pandas"],
            ["Python", "ML", "PyTorch", "NumPy"],
        ],
        "label_1_skills": [
            ["Python", "Pandas", "SQL", "Data Analysis"],
            ["Python", "NumPy", "Matplotlib"],
        ],
        "hard_neg_titles": [
            "AI/ML Team Coordinator",
            "Machine Learning Operations Support",
            "AI Content Specialist",
        ],
        "hard_neg_skills": [
            ["Excel", "PowerPoint", "Project Management", "Jira"],
            ["Google Sheets", "Copywriting", "SEO", "Canva"],
            ["Manual QA", "Selenium", "Postman", "SQL"],
        ],
    },
    "backend": {
        "job_title": "Python/FastAPI Backend Engineer",
        "required": ["python", "fastapi", "postgresql"],
        "preferred": ["docker", "pytest", "redis"],
        "label_3_skills": [
            ["Python", "FastAPI", "PostgreSQL", "Docker", "Pytest", "Redis"],
            ["python ", "Fast API", "Postgres", "Docker", "pytest"],
        ],
        "label_2_skills": [
            ["Python", "Django", "PostgreSQL", "REST API"],
            ["Python", "Flask", "psql", "Docker"],
        ],
        "label_1_skills": [
            ["Python", "Pandas", "SQL", "Git"],
            ["Node.js", "Express", "PostgreSQL"],
        ],
        "hard_neg_titles": [
            "Senior Backend Engineer",
            "Backend API Developer",
            "Platform Backend Engineer",
        ],
        "hard_neg_skills": [
            ["Java", "Spring Boot", "Oracle", "Maven"],
            ["PHP", "Laravel", "MySQL", "Apache"],
            ["C#", ".NET Core", "SQL Server", "IIS"],
        ],
    },
    "frontend": {
        "job_title": "React/TypeScript Frontend Engineer",
        "required": ["react", "typescript", "css"],
        "preferred": ["nextjs", "tailwind", "playwright"],
        "label_3_skills": [
            ["React", "TypeScript", "CSS3", "Next.js", "Tailwind CSS", "Playwright"],
            ["React.js", "TS", "CSS", "Next.js", "Tailwind"],
        ],
        "label_2_skills": [
            ["Vue.js", "TypeScript", "CSS3", "Tailwind"],
            ["React", "JavaScript", "HTML5", "CSS"],
        ],
        "label_1_skills": [
            ["HTML", "CSS", "JavaScript"],
            ["WordPress", "HTML5", "CSS3"],
        ],
        "hard_neg_titles": [
            "Frontend UI Specialist",
            "Senior Frontend Developer",
            "Web Frontend Engineer",
        ],
        "hard_neg_skills": [
            ["Figma", "Photoshop", "Illustrator", "Branding"],
            ["Swift", "UIKit", "iOS", "CoreData"],
            ["Kotlin", "Android", "Jetpack Compose", "Gradle"],
        ],
    },
    "data": {
        "job_title": "SQL & Analytics Data Engineer",
        "required": ["sql", "python", "pandas"],
        "preferred": ["airflow", "dbt", "postgresql"],
        "label_3_skills": [
            ["SQL", "Python", "Pandas", "Airflow", "dbt", "PostgreSQL"],
            ["sql ", "Python3", "Pandas", "Postgres", "dbt", "Docker"],
        ],
        "label_2_skills": [
            ["SQL", "Python", "NumPy", "MySQL"],
            ["SQL", "PySpark", "Pandas", "PostgreSQL"],
        ],
        "label_1_skills": [
            ["Excel", "SQL", "Power BI"],
            ["Tableau", "Google Sheets", "Analytics"],
        ],
        "hard_neg_titles": [
            "Data Entry Specialist",
            "Senior Data Engineer (Mainframe)",
            "Database Support Associate",
        ],
        "hard_neg_skills": [
            ["Excel", "Typing", "Data Entry", "CRM"],
            ["COBOL", "JCL", "DB2", "Mainframe"],
            ["WordPress", "PHP", "cPanel", "SEO"],
        ],
    },
}

# Exact counts per role family (4 x 30 = 120 pairs; 32 hard negatives = 26.7%)
LABEL_PLAN = [3] * 7 + [2] * 8 + [1] * 7 + [0] * 8


def _make_resume_text(
    role_family: str,
    label: int,
    years_exp: int,
    skills: list[str],
    is_short: bool,
    rng: random.Random,
    hard_neg_title: str,
) -> str:
    joined = ", ".join(s.strip() for s in skills)
    if is_short:
        if label == 0:
            return f"{hard_neg_title}. Skills: {joined}."
        return f"Skills: {joined}. Exp: {years_exp}y."

    exp_phrase = "fresh-graduate capstone work" if years_exp == 0 else f"{years_exp} year{'s' if years_exp != 1 else ''}"
    if label == 3:
        return (
            f"Delivered {role_family} applications across {exp_phrase} "
            f"using {joined}. Owned automated tests, documentation, monitoring, and API latency optimization "
            f"in agile sprints with measurable delivery outcomes."
        )
    if label == 2:
        return (
            f"Delivered team projects across {exp_phrase} using {joined}. Comfortable ramping "
            f"up on adjacent frameworks quickly, reviewing pull requests, writing unit tests, and collaborating "
            f"with product stakeholders on weekly release milestones."
        )
    if label == 1:
        return (
            f"Worked on coursework and adjacent technical tasks ({exp_phrase}) involving "
            f"{joined}. Interested in transitioning into a dedicated {role_family} position and expanding "
            f"core engineering depth through mentorship and structured onboarding."
        )
    return (
        f"Profiled as {hard_neg_title} ({exp_phrase}) focusing strictly on {joined}. "
        f"Led client coordination, scheduling, troubleshooting, and reporting deliverables for cross-functional "
        f"stakeholders without direct exposure to the target core stack."
    )


def build_records(seed: int = SEED) -> list[dict[str, object]]:
    rng = random.Random(seed)
    records: list[dict[str, object]] = []
    pair_num = 1

    for family, spec in ROLE_SPECS.items():
        labels = list(LABEL_PLAN)
        for idx, label in enumerate(labels):
            pair_id = f"GOLD-{pair_num:04d}"
            pair_num += 1

            # Ensure balanced fresh_grad (~30% overall) and short vs long resumes
            is_fresh_grad = (idx % 3 == 0)
            is_short = (idx % 2 == 0)
            years_exp = 0 if is_fresh_grad else rng.randint(1, 7)

            hard_neg_title = ""
            if label == 3:
                skills = list(rng.choice(spec["label_3_skills"]))
                rationale = "Matches all required skills plus preferred depth for direct shortlist."
                has_seniority_gap = False
            elif label == 2:
                skills = list(rng.choice(spec["label_2_skills"]))
                rationale = "Strong core match with transferable stack; minor ramp-up needed."
                has_seniority_gap = is_fresh_grad
            elif label == 1:
                skills = list(rng.choice(spec["label_1_skills"]))
                rationale = "Adjacent foundation only; missing key mandatory role skills."
                has_seniority_gap = True
            else:
                skills = list(rng.choice(spec["hard_neg_skills"]))
                hard_neg_title = rng.choice(spec["hard_neg_titles"])
                rationale = "Hard negative: title/domain similarity but wrong core technology stack."
                has_seniority_gap = is_fresh_grad

            resume_text = _make_resume_text(
                family, label, years_exp, skills, is_short, rng, hard_neg_title
            )
            records.append(
                {
                    "pair_id": pair_id,
                    "role_family": family,
                    "job_title": spec["job_title"],
                    "required_skills": spec["required"],
                    "preferred_skills": spec["preferred"],
                    "candidate_years_exp": years_exp,
                    "candidate_raw_skills": skills,
                    "resume_text": resume_text,
                    "relevance_label": label,
                    "is_hard_negative": label == 0,
                    "experience_tier": "fresh_grad" if is_fresh_grad else "experienced",
                    "resume_length_bucket": "short" if is_short else "long",
                    "has_seniority_gap": has_seniority_gap,
                    "rationale": rationale,
                    "dataset_version": "golden-eval-v1.0.0",
                }
            )

    return records


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = build_records(SEED)
    with JSONL_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            line = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            handle.write(f"{line}\n")

    digest = hashlib.sha256(JSONL_PATH.read_bytes()).hexdigest()
    SHA_PATH.write_text(f"{digest}  {JSONL_PATH.name}\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(records)} pairs to {JSONL_PATH}")
    print(f"SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
