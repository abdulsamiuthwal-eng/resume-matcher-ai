# Smart Resume-to-Job Matching Assistant (`resume-matcher-ai`)

Reproducible, CPU-friendly Python ML repository for the **Placement.pk Applied AI & Machine Learning Internship (Cohort 2027)** — zero paid API keys required.

## Repository Layout

```text
resume-matcher-ai/
├── .github/workflows/ci.yml   # Automated pytest + byte-identical regeneration check
├── data/
│   ├── taxonomy.json          # Week 2 Task 2: 85 canonical skills / 185 aliases
│   ├── golden/                # Week 2 Task 3: frozen 120-pair eval set + SHA-256 lock
│   │   ├── golden_eval_v1.jsonl
│   │   └── golden_eval_v1.sha256
│   └── synthetic/             # Committed deterministic JSONL outputs (seed=42)
│       ├── candidates.jsonl   # 300 candidate profiles
│       ├── jobs.jsonl         # 60 job postings
│       └── outcomes.jsonl     # 1,200 unique candidate-job application outcomes
├── docs/
│   ├── RFC-001-matching-pipeline.md # Week 1 Task 2: two-stage architecture RFC
│   └── GOLDEN-EVAL-SET-SPEC.md      # Week 2 Task 3: 0-3 rubric & governance spec
├── scripts/
│   └── build_golden_eval.py   # Deterministic builder for golden_eval_v1.jsonl
├── sql/
│   └── skill_supply_demand.sql # Week 2 Task 1: fan-out-safe skill supply/demand query
├── src/matcher/
│   ├── __init__.py
│   ├── data_gen.py            # Week 1: deterministic synthetic dataset generator
│   ├── taxonomy/
│   │   └── normalizer.py      # Week 2: lookaround-safe skill extractor & normalizer
│   ├── ranking/               # Week 3: hybrid candidate-to-job matcher
│   ├── safety/                # Week 4: fairness & prompt-injection guardrails
│   └── api/                   # Week 3: FastAPI routes & Pydantic schemas
├── tests/
│   ├── test_data_gen.py       # Determinism, byte-identity, schema & realism tests
│   ├── test_golden_eval.py    # Frozen checksum, slices, hard negatives & anti-leakage
│   ├── test_normalizer.py     # Lookaround boundary, alias, and edge-case tests
│   ├── test_rfc_contract.py   # RFC-001 JSON contract & arithmetic checks
│   └── test_sql_supply_demand.py # SQLite fan-out & zero-match tests
├── pyproject.toml             # PEP 621 src/ layout & pytest/ruff configuration
├── requirements.txt           # Pinned runtime & test dependencies
├── .env.example               # Placeholder configuration only (no secrets)
├── .gitattributes             # Enforces LF line endings across OSes
└── .gitignore
```

## 3-Step Local Setup & Verification

Requires **Python 3.10+**.

```bash
# 1. Clone, create a virtual environment, and install pinned dependencies
git clone https://github.com/abdulsamiuthwal-eng/resume-matcher-ai.git
cd resume-matcher-ai
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

# 2. Regenerate the deterministic synthetic dataset (seed=42)
python -m matcher.data_gen --seed 42 --output-dir data/synthetic

# 3. Run the verification test suite
pytest -v

# 4. Start the FastAPI matching microservice locally (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn matcher.api.main:app --reload
```

### FastAPI Endpoints (`src/matcher/api/main.py`)
- `GET /healthz` → `{"status": "ok", "model_version": "hybrid-v1.0.0"}`
- `POST /api/v1/match` → strict Pydantic v2 validation (`<= 100` skills, `<= 50,000` chars, `422` on malformed/oversized input):
```bash
curl -X POST http://127.0.0.1:8000/api/v1/match \
  -H "Content-Type: application/json" \
  -d '{"candidate_resume":"BSCS grad skilled in Python, SQL, FastAPI, Git, and Pytest.","candidate_years_exp":1.5,"job_title":"Junior AI Engineer","required_skills":["python","fastapi","sql","docker"],"preferred_skills":["pytest","redis"]}'
```

## Synthetic Dataset Summary (`seed=42`)

| File | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `data/synthetic/candidates.jsonl` | `300` | `85,217` | `ea2ba1faa5ce0c04341ae9d59f4b24baa3f91057f60ce8c2da2d93bfcfaeb05e` |
| `data/synthetic/jobs.jsonl` | `60` | `10,955` | `3ad719ba2fd83996cc3bd87b1d98d95f298537dd6609cbd2148321ff87a83454` |
| `data/synthetic/outcomes.jsonl` | `1,200` | `120,000` | `d84633d180ddfc7b0e2999d8b4c53f7cc0111678d8fd0e91395ea4ebe931a144` |

### Key Reproducibility & Realism Properties
- **Isolated RNG:** Uses a local `random.Random(seed)` instance instead of mutating global `random` state.
- **Byte-identical JSONL:** Fixed UTC 6-month window (`2026-06-01` → `2026-11-30`), `sort_keys=True`, compact separators `(",", ":")`, `ensure_ascii=True`, and forced LF (`\n`) endings enforced by both Python and `.gitattributes`.
- **Realistic noise & edge cases:** Mixed casing/whitespace (`"Python"`, `"python "`, `" PYTHON"`), skill aliases (`"Node.js"` vs `"NodeJS"`, `"React.js"` vs `"React"`, `"PostgreSQL"` vs `"Postgres"`, `"Machine Learning"` vs `"ML"`), and **`59 / 300` (`19.7%`) fresh-graduate profiles** (`years_exp = 0`, 1–3 sparse skills).
- **Causal & referential integrity:** Unique candidate/job IDs, zero duplicate `(candidate_id, job_id)` pairs, `applied_at >= job.created_at` for every row (`2026-06-01T22:26:25Z` → `2026-11-30T20:16:24Z`), and balanced outcomes (**`516 / 1,200` shortlisted = `43.0%`**).

## Configuration & Security
- Copy `.env.example` to `.env` if overriding local defaults (`DATA_SEED`, `SYNTHETIC_DATA_DIR`, `API_HOST`, `API_PORT`).
- `.env` is gitignored; zero API keys or PII are stored in this repository.

## 6-Week Roadmap
- **Week 1:** Repo bootstrap & synthetic dataset (`feat/w1-repo-bootstrap`, PR #1 merged) · Engineering RFC ([docs/RFC-001-matching-pipeline.md](docs/RFC-001-matching-pipeline.md))
- **Week 2:** SQL skill supply/demand analytics ([sql/skill_supply_demand.sql](sql/skill_supply_demand.sql)), canonical skill taxonomy/normalizer ([data/taxonomy.json](data/taxonomy.json), [src/matcher/taxonomy/normalizer.py](src/matcher/taxonomy/normalizer.py)), and frozen Golden Eval Set v1.0.0 ([docs/GOLDEN-EVAL-SET-SPEC.md](docs/GOLDEN-EVAL-SET-SPEC.md), [data/golden/golden_eval_v1.jsonl](data/golden/golden_eval_v1.jsonl))
- **Week 3:** Config-driven hybrid ranking engine (`hybrid-v1.0.0`, [config/hybrid_matcher.json](config/hybrid_matcher.json), [src/matcher/ranking/hybrid_matcher.py](src/matcher/ranking/hybrid_matcher.py), [docs/HYBRID-BENCHMARK-REPORT.md](docs/HYBRID-BENCHMARK-REPORT.md)), transparent skill-match & gap scorer ([src/matcher/ranking/skill_gap_scorer.py](src/matcher/ranking/skill_gap_scorer.py)), & FastAPI microservice ([src/matcher/api/main.py](src/matcher/api/main.py), [tests/test_api.py](tests/test_api.py))
- **Week 4:** Fairness audits & prompt-injection guardrails (`src/matcher/safety/`)
- **Week 5:** Quality, latency & regression tests
- **Week 6:** Final release & Exit Viva
