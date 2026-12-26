# RFC-001: Explainable Two-Stage Resume-to-Job Matching Pipeline

| Field | Value |
| --- | --- |
| **Status** | Proposed (Week 1 • Task 2 — Core Milestone) |
| **Author** | Abdul Sami Uthwal |
| **System Scale** | `50,000` candidates · `5,000` active jobs |
| **Latency SLO** | **`p95 < 150 ms`** end-to-end (`Stage 1 < 25 ms` + `Stage 2 < 125 ms`) |
| **Target Modules** | `src/matcher/taxonomy/`, `src/matcher/ranking/`, `src/matcher/safety/`, `src/matcher/api/` |

## Context & Problem Statement

Recruiters and fresh graduates distrust opaque scores such as `"64% Match"` with no explanation of why a score was assigned or what skills are missing. This RFC specifies an **explainable, deterministic, bias-audited, two-stage matching pipeline** running on commodity CPU infrastructure with zero paid LLM API calls in the serving hot path.

---

## 1. Two-Stage Architecture Flow & Latency Budget

```text
Offline / Write-Time Ingestion
  Candidate / Job JSON
        |
        v
  [PII Redactor + Taxonomy Normalizer]  (strips names, emails, uni, grad year;
        |                                maps aliases -> canonical skill IDs)
        +---> Inverted Skill Index (skill_id -> active job_ids)
        +---> Vector Index (384-d float32 normalized embeddings, ~7.7 MB for 5k jobs)
        +---> TF-IDF Fallback Matrix (fit ONLY on chronological Train split)

Online Request: POST /v1/match (p95 SLO: < 150 ms)
        |
        v
  [Validation & Input Guards] (Pydantic v2: <= 20 KB, non-empty, active jobs only)
        |
        v
  [STAGE 1: Fast Candidate Recall] ---------> target: <= 20 ms (hard ceiling < 25 ms)
     5,000 active jobs -> Top-100 candidates
     Union of: (a) Inverted skill-index match on required canonical skills
               (b) Dense ANN / cosine top-K vector recall (catches paraphrases)
     Filter: drop expired/closed jobs & optional explicit remote/relocation flag
        |
        v
  [STAGE 2: Explainable Re-Ranker] ---------> target: <= 110 ms (hard ceiling < 125 ms)
     Top-100 -> Calibrated 0-100 scores + attribution + upskilling tip
     Deterministic blend: required (55%) + preferred (15%) + exp (20%) + text (10%)
     Hard-Gate Cap: missing_required >= 50% -> max score 45.0 (cap_applied=true)
     Zero-Required Match -> max score 25.0
     Upskilling Tip: template built strictly from missing_required (no LLM hallucination)
        |
        v
  [Explainable JSON Response] (score, breakdown, matched/missing, model_version, latency)
```

### Scale & Memory Footprint (`50,000` candidates / `5,000` active jobs)
- **Active job embeddings (`384`-d `float32`):** `5,000 × 384 × 4 B ≈ 7.7 MB` (fits in CPU L3/RAM).
- **Candidate embeddings (`384`-d `float32`):** `50,000 × 384 × 4 B ≈ 76.8 MB` (single container).
- **Inverted skill index:** `< 2 MB` in memory (`dict[str, set[str]]` over canonical skill tokens).

### End-to-End `p95` Latency Budget (`< 150 ms` ceiling)

| Stage / Step | Target (ms) | Hard Ceiling (ms) | Notes |
| --- | ---: | ---: | --- |
| Request validation & PII redaction | `4` | `6` | Pydantic v2 + precompiled regex |
| Query skill normalization (`O(k)`) | `2` | `4` | Hash lookup against canonical alias map |
| **Stage 1: Inverted index + vector recall (`5,000 -> 100`)** | **`14`** | **`25`** | Set intersection + normalized dot product / ANN |
| **Stage 2: Feature extraction + re-ranking (`100 -> top-N`)** | **`75`** | **`110`** | Deterministic vectorized scoring + hard-gate cap |
| Attribution, upskilling template & JSON serialization | `10` | `15` | Zero LLM calls on hot path |
| **Total (p95)** | **`105 ms`** | **`< 150 ms`** | `45 ms` headroom for GC/network jitter |

*(Stage-1 + Stage-2 ceilings remain within `25 ms` recall + `125 ms` re-ranking = `150 ms` total.)*

---

## 2. Canonical Skill Taxonomy Design

### Deterministic 6-Step Normalization Pipeline
1. **Unicode NFKC normalization** and collapse repeated internal whitespace.
2. **Trim leading/trailing spaces** and **lowercase** (`" python "` -> `"python"`).
3. **Safe punctuation handling:** strip trailing dots/commas while **preserving meaningful symbols** (`c++`, `c#`, `.net`, `node.js`).
4. **Exact canonical lookup** in versioned alias dictionary (`taxonomy/aliases.v1.json`).
5. **Deduplicate** canonical IDs per profile/job while preserving raw strings for audit transparency.
6. **Preserve unknowns:** never drop unrecognized skills silently; return them in `unmapped_skills` and log aggregate counts (no PII) for human taxonomy review.

### Concrete Alias Mappings (14 Mappings)

| Raw Input Variants | Canonical ID | Category |
| --- | --- | --- |
| `Python`, `python `, ` PYTHON`, `Python 3`, `py` | `python` | Language |
| `Node.js`, `NodeJS`, `node js`, `node ` | `nodejs` | Runtime |
| `Vue3`, `Vue.js`, `VueJS`, `vue 3` | `vue` | Frontend |
| `React`, `React.js`, `ReactJS`, `react ` | `react` | Frontend |
| `scikit-learn`, `sklearn`, `Scikit Learn`, `scikit-learn ` | `scikit-learn` | ML Library |
| `Postgres`, `PostgreSQL`, `postgres `, `PGSQL` | `postgresql` | Database |
| `JavaScript`, `JS`, `js `, `Javascript` | `javascript` | Language |
| `TypeScript`, `TS`, `ts `, `Typescript` | `typescript` | Language |
| `Machine Learning`, `ML`, `machine learning `, `Supervised ML` | `machine-learning` | AI / ML |
| `Natural Language Processing`, `NLP`, `nlp ` | `nlp` | AI / ML |
| `Kubernetes`, `K8s`, `k8s ` | `kubernetes` | DevOps |
| `AWS`, `Amazon Web Services`, `aws ` | `aws` | Cloud |
| `FastAPI`, `fast api`, `fastapi ` | `fastapi` | Backend |
| `C++`, `cpp`, `c++ ` | `cpp` | Language |

### Mandatory vs. Nice-to-Have Weighting & Hard-Gate Penalty

| Component | Weight | Formula / Policy | Edge-Case Handling |
| --- | ---: | --- | --- |
| **Mandatory (`required_skills`)** | `55%` | `len(matched_req) / len(job_req)` | If `job_req` is empty (invalid posting), reject at ingestion (`422`); if `missing_required_ratio >= 0.50`, **cap total score at `45.0`**; if `0` required matched, **cap at `25.0`** |
| **Nice-to-Have (`preferred_skills`)** | `15%` | `len(matched_pref) / len(job_pref)` | If `job_pref` is empty, redistribute `15%` weight to `required_skills` (no division by zero) |
| **Experience Fit (`years_exp`)** | `20%` | `1.0` if `years_exp >= min_exp`, else `max(0.25, years_exp / min_exp)` | For fresh-grad roles (`min_exp == 0`), `years_exp == 0` scores **`1.0`** (prevents fresh-grad penalty) |
| **Lexical / Semantic Similarity** | `10%` | Normalized cosine similarity (`[0, 1]`) on PII-redacted text | Contributes max `10` pts so high resume prose similarity can **never** override missing mandatory skills |

---

## 3. Explainable API JSON Contract (`POST /v1/match`)

Designed for Week 3 modular FastAPI serving (`src/matcher/api/routes.py` + Pydantic v2 schemas). Request payloads must pass strict boundaries: non-empty `resume_text`, `<= 20 KB` body, `years_exp` in `[0, 50]`, valid `job_id` (returns `422 Unprocessable Entity` otherwise).

### Example Request

```json
{
  "candidate_id": "CAND-0042",
  "job_id": "JOB-017",
  "years_exp": 1,
  "raw_skills": ["python ", "FastAPI", "Postgres", "Docker", "Vue3"],
  "resume_text": "Built REST APIs in FastAPI backed by Postgres and Dockerized deployments."
}
```

### Response Example A — Strong Qualified Match (`cap_applied: false`)

```json
{
  "candidate_id": "CAND-0042",
  "job_id": "JOB-017",
  "score": 84.2,
  "raw_score": 84.2,
  "cap_applied": false,
  "cap_reason": null,
  "matched_required": ["python", "fastapi", "postgresql"],
  "missing_required": [],
  "matched_preferred": ["docker"],
  "missing_preferred": ["kubernetes"],
  "unmapped_skills": [],
  "score_breakdown": {
    "required_skills": 55.0,
    "preferred_skills": 7.5,
    "experience_fit": 15.0,
    "text_similarity": 6.7
  },
  "model_version": "hybrid-v1.0.0",
  "fallback_used": false,
  "latency_ms": 48.3,
  "upskilling_tip": "You meet all required skills. Adding kubernetes would boost your preferred-skill score by up to +7.5 points.",
  "warnings": []
}
```

### Response Example B — Hard-Gate Cap Triggered (`missing_required >= 50%`)

When a candidate has strong prose overlap (`text_similarity: 8.4`) and full experience fit (`20.0`) but is missing `2 of 3` mandatory skills (`66.7%` missing), the uncalibrated weighted sum (`54.2`) is **explicitly capped at `45.0`** so recruiters are not misled by polished prose:

```json
{
  "candidate_id": "CAND-0108",
  "job_id": "JOB-017",
  "score": 45.0,
  "raw_score": 54.2,
  "cap_applied": true,
  "cap_reason": "Missing 2 of 3 required skills (66.7% >= 50% threshold); score capped at 45.0.",
  "matched_required": ["python"],
  "missing_required": ["fastapi", "postgresql"],
  "matched_preferred": ["docker"],
  "missing_preferred": ["kubernetes"],
  "unmapped_skills": ["GraphQL-lite"],
  "score_breakdown": {
    "required_skills": 18.3,
    "preferred_skills": 7.5,
    "experience_fit": 20.0,
    "text_similarity": 8.4
  },
  "model_version": "hybrid-v1.0.0",
  "fallback_used": false,
  "latency_ms": 51.7,
  "upskilling_tip": "Prioritize learning fastapi and postgresql first to clear the 50% mandatory-skill gate.",
  "warnings": ["1 unrecognized skill logged for taxonomy review: GraphQL-lite"]
}
```

Every component in `score_breakdown` sums exactly to `raw_score` (`18.3 + 7.5 + 20.0 + 8.4 = 54.2`), and the final `score` reflects the `45.0` hard-gate cap for full auditability.

---

## 4. Anti-Leakage Split, Fairness & Fallback Policy

### Chronological Train / Validation / Test Split (Anti-Leakage)
For our committed 6-month synthetic dataset (`2026-06-01` → `2026-11-30`):

| Split | Date Window | Approx. Share | Equivalent H1 Window | Usage |
| --- | --- | ---: | --- | --- |
| **Train** | `2026-06-01` – `2026-09-30` | `~67%` (4 mo) | `Jan–Apr` | Fit TF-IDF vectorizer, scalers, and re-ranker weights **only** here |
| **Validation** | `2026-10-01` – `2026-10-31` | `~16%` (1 mo) | `May` | Tune thresholds, blend weights, and probability calibration |
| **Test** | `2026-11-01` – `2026-11-30` | `~17%` (1 mo) | `Jun` | One-time locked evaluation (NDCG@10, Recall@100, calibration ECE) |

- **Why NOT random split?** Random splitting leaks future hiring patterns, evolving job templates, and repeat candidate/job interactions into training — inflating offline metrics via **temporal leakage** and hiding cold-start degradation.
- **Additional leakage guards:** assert `applied_at >= job.created_at` on all rows; fit all encoders/IDF statistics strictly inside the Train split; track unseen-candidate and unseen-job cold-start slices separately.

### Fairness & Protected-Attribute / Proxy Exclusion Policy

| Excluded Feature / Proxy | Policy | Why |
| --- | --- | --- |
| `gender`, `marital_status`, `religion`, `ethnicity`, `disability` | **Hard excluded** from ingestion & scoring | Protected attributes — zero business validity |
| `age`, `date_of_birth`, graduation year | **Hard excluded**; strip year patterns from raw text | Age proxy discrimination risk |
| `name`, `email`, `phone`, `photo` | **Redacted** before vectorization | Prevents indirect demographic/name bias |
| `city` / neighborhood stereotypes | **Excluded from ML score** (only opt-in hard filter if employer requires onsite relocation) | Avoids regional bias against non-metro fresh grads |
| `university_name` / prestige tier | **Excluded** from scoring & embeddings | Focuses evaluation strictly on verified skills and relevant work |

- **Offline Fairness Monitoring (Week 4 — `src/matcher/safety/`):** Audit Disparate Impact Ratio (**`DIR >= 0.80`**) and false-negative rate gap across city groups and experience cohorts (`fresh_grad` vs `experienced`) before every model promotion.

### 3-Tier Failure Modes & Deterministic Fallback Policy

| Tier | Trigger / Failure Mode | Active Path & `model_version` | User / Ops Behavior |
| --- | --- | --- | --- |
| **Tier 1 (Primary)** | Healthy startup (`/readyz` green) | Inverted index + Dense Embeddings -> Calibrated Re-Ranker (`hybrid-v1.0.0`) | Normal response (`fallback_used: false`) |
| **Tier 2 (Embedding Failure)** | Embedding weights missing/corrupt, OOM, or Stage-1 vector search > `25 ms` timeout | Inverted index + Train-fit TF-IDF Cosine -> Rule-Weighted Re-Ranker (`tfidf-fallback-v1.0.0`) | HTTP `200`, `fallback_used: true`, warning emitted + alert logged |
| **Tier 3 (Full ML Failure)** | TF-IDF/scikit-learn artifact corrupt or inference circuit breaker trips (`> 100 ms`) | Pure Canonical Skill-Overlap + Experience Fit + Hard-Gate Cap (`rules-fallback-v1.0.0`) | HTTP `200`, `fallback_used: true`, deterministic & fully explainable |
| **Input / Boundary Errors** | Empty resume, `> 20 KB` payload, invalid `years_exp`, unknown/expired `job_id` | Pydantic validation boundary | Fail loud with HTTP `422` / `404` (never silently return `0%` or garbage) |

- **Operational checks:** `/healthz` reports liveness; `/readyz` verifies taxonomy + model artifact SHA-256 checksums before accepting traffic.
- **No black-box LLM tips:** `upskilling_tip` is deterministically rendered from verified `missing_required` / `missing_preferred` skills so guidance never hallucinates unrequested credentials.
