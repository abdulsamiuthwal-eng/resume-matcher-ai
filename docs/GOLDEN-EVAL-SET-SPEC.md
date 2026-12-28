# Golden Evaluation Set Specification (`golden-eval-v1.0.0`)

Deterministic, frozen benchmark specification for measuring Smart Resume-to-Job Matching Assistant ranking quality before and after model changes. All `120` evaluation pairs live in `data/golden/golden_eval_v1.jsonl` (`84,955` bytes, `seed=2027`), locked with SHA-256 checksum verification in `data/golden/golden_eval_v1.sha256` and automated `pytest` guards in `tests/test_golden_eval.py`.

## 1. 4-Tier Graded Relevance Rubric (`0` to `3`)

Every `(candidate_resume, job_posting)` pair receives an integer relevance label from `0` to `3` based strictly on normalized canonical skills (aligned 100% with `data/taxonomy.json`) and explicit task evidence — never on demographic proxies or keyword density.

| Label | Tier | Objective Criteria | Action / Shortlist Interpretation |
| --- | --- | --- | --- |
| `3` | Ideal Shortlist | Matches all `3/3` required canonical skills **plus** at least `2/3` preferred skills (or equivalent verified production/capstone depth on the target stack). | Immediate recruiter shortlist candidate. |
| `2` | Strong Match | Matches all `3/3` required skills with limited preferred skills, **or** matches `2/3` required skills with directly transferable stack (e.g., Django/Flask for FastAPI, Vue/TypeScript for React/TypeScript). | Worth interviewing; minor onboarding ramp. |
| `1` | Adjacent / Stretch | Partial overlap only (`1/3` required skills or related fundamentals such as Excel/SQL/BI for a Python+Pandas Data role), missing core mandatory engineering tools. | Stretch/upskilling candidate; do not rank above `2` or `3`. |
| `0` | Hard Negative / Mismatch | Shares misleading title or domain words (`Backend`, `Frontend`, `AI/ML`, `Data`), **but** lacks the required core technology stack (`0/3` mandatory stack alignment). | Must not enter top shortlist; catches title-over-stack bias. |

### Boundary Decision Rules (Disambiguating Adjacent Tiers)
1. **Hard Gate (`0` vs `1`):** If a candidate's primary stack belongs to a different ecosystem (e.g., Java/Spring Boot vs Python/FastAPI) or non-engineering function (e.g., Data Entry, Copywriting, Branding), assign `0` even if the job title contains matching words.
2. **Core vs Transferable (`1` vs `2`):** General-purpose languages alone (`Python` with only `Pandas` for a `FastAPI` backend job) cap at `1`. Demonstrating a direct framework peer in the same layer (`Django`/`Flask` for `FastAPI`, `PySpark` + `SQL` for `Pandas` ETL) earns `2`.
3. **Depth Requirement (`2` vs `3`):** Meeting `3/3` required skills without preferred depth stays `2`; meeting `3/3` required plus preferred skills (`>= 2/3`) earns `3`.
4. **Prose Immunity:** Short skill-dense resumes and long narrative resumes are scored identically on canonical evidence; verbosity never upgrades a label.

### Inter-Annotator Agreement Protocol
- **Dual Independent Review:** Two reviewers independently label every pair without seeing each other's scores or model outputs.
- **Agreement Target:** Exact label agreement `>= 85%` (target `>= 90%` on `0` vs `2/3` shortlist boundaries) and Quadratic Weighted Kappa (`QWK`) `>= 0.80`.
- **Adjudication:** Any pair differing by `1` tier goes to a 5-minute tie-break citing the exact missing required skill. Any pair differing by `>= 2` tiers triggers rubric clarification before updating the dataset version.
- **Blind Spot Checks:** Reviewers re-score a hidden `10%` (`12`-pair) calibration sample between minor versions to verify label drift remains `< 5%`.

## 2. Dataset Composition, Hard Negatives & Concrete Examples

`golden_eval_v1.jsonl` contains **`120` synthetic pairs** (`30` per role family across `4` engineering tracks) generated deterministically via `scripts/build_golden_eval.py` (`seed=2027`, LF line endings, compact sorted-key JSONL). All required and preferred canonical skill IDs exist in `data/taxonomy.json` (`85` canonical skills / `185` aliases).

### Role Family × Relevance Distribution

| Role Family | Target Role | Label `3` | Label `2` | Label `1` | Label `0` (Hard Neg) | Total | Fresh Grad | Short Resume |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ai-ml` | Junior AI/ML Engineer | 7 | 8 | 7 | 8 | 30 | 10 | 15 |
| `backend` | Python/FastAPI Backend Engineer | 7 | 8 | 7 | 8 | 30 | 10 | 15 |
| `data` | SQL & Analytics Data Engineer | 7 | 8 | 7 | 8 | 30 | 10 | 15 |
| `frontend` | React/TypeScript Frontend Engineer | 7 | 8 | 7 | 8 | 30 | 10 | 15 |
| **Total** | **4 role families** | **28 (23.3%)** | **32 (26.7%)** | **28 (23.3%)** | **32 (26.7%)** | **120** | **40 (33.3%)** | **60 (50.0%)** |

### Hard-Negative Design (`32 / 120 = 26.7%`, Exceeds `>= 20%` Target)
Hard negatives target the single most common failure mode of embedding-based resume matchers: over-scoring similar job titles when the core programming stack mismatches.
- **Backend (`8` pairs):** `"Senior Backend Engineer"` / `"Backend API Developer"` / `"Platform Backend Engineer"` using `Java + Spring Boot + Oracle`, `PHP + Laravel + MySQL`, or `C# + .NET Core + SQL Server` against a `Python + FastAPI + PostgreSQL` role.
- **Frontend (`8` pairs):** `"Frontend UI Specialist"` / `"Senior Frontend Developer"` / `"Web Frontend Engineer"` using `Figma + Photoshop`, `Swift + UIKit (iOS)`, or `Kotlin + Jetpack Compose (Android)` against a `React + TypeScript + CSS` role.
- **Data (`8` pairs):** `"Data Entry Specialist"` / `"Senior Data Engineer (Mainframe)"` / `"Database Support Associate"` using `Excel + Typing`, `COBOL + JCL + DB2`, or `WordPress + cPanel` against a `SQL + Python + Pandas` role.
- **AI/ML (`8` pairs):** `"AI/ML Team Coordinator"` / `"Machine Learning Operations Support"` / `"AI Content Specialist"` using `Excel + Jira`, `Copywriting + SEO`, or `Manual QA + Selenium` against a `Python + ML + scikit-learn` role.

### Representative Pairs from `golden_eval_v1.jsonl`
- **`GOLD-0001` (`ai-ml`, Label `3`, fresh grad, short):** `Junior AI/ML Engineer` vs `"Skills: Python, Machine Learning, scikit-learn, PyTorch, NLP, Docker. Exp: 0y."` -> Immediate shortlist despite zero formal experience and concise phrasing.
- **`GOLD-0053` (`backend`, Label `0`, experienced, short, hard negative):** `Python/FastAPI Backend Engineer` vs `"Platform Backend Engineer. Skills: Java, Spring Boot, Oracle, Maven."` -> Title matches `"Backend Engineer"`, core stack fails `0/3`.
- **`GOLD-0019` (`ai-ml`, Label `1`, fresh grad, short, seniority gap):** `Junior AI/ML Engineer` vs `"Skills: Python, Pandas, SQL, Data Analysis. Exp: 0y."` -> Adjacent analytics base, missing `machine-learning` and `scikit-learn`.

## 3. Evaluation Slices & Week 3 Acceptance Gates

Aggregate metrics can hide fairness and robustness regressions. Every Week 3 ranking experiment reports **overall** metrics plus **per-slice** breakdowns on the frozen set:

| Slice Dimension | Buckets & Counts | Why This Slice Matters |
| --- | --- | --- |
| Role Family | `ai-ml` (`30`), `backend` (`30`), `data` (`30`), `frontend` (`30`) | Detects overfitting to Python/backend roles while failing frontend or data jobs. |
| Experience Tier | `fresh_grad` (`40`, `33.3%`), `experienced` (`80`, `66.7%`) | Verifies sparse `0`-year profiles with matching skills are not unfairly suppressed. |
| Resume Length | `short` (`60`, `50.0%`), `long` (`60`, `50.0%`) | Ensures TF-IDF/embedding length bias does not reward verbose prose over compact skill lists. |
| Hard Negatives | `is_hard_negative=true` (`32`, `26.7%`) | Measures title-similarity traps where wrong core stacks must rank below true matches. |
| Seniority Gap | `has_seniority_gap=true` (`44`, `36.7%`) | Audits stretch/junior transitions so missing mandatory skills remain capped transparently. |

### Target Regression Thresholds (Enforced in Week 3)
- **Overall Ranking Quality:** `NDCG@10 >= 0.85` and `PR-AUC >= 0.80` (for binary shortlist relevance `label >= 2`).
- **Hard-Negative Guard:** `<= 10%` of `label == 0` pairs may score above the shortlist threshold (or outrank any `label == 3` pair within the same role family).
- **Slice Parity:** No role family, experience tier, or length bucket may trail the overall `NDCG@10` by more than `0.08`.

## 4. Governance, Anti-Leakage Isolation & Versioning

### Frozen Artifact Integrity (SHA-256 Lockfile)
- **Artifact:** `data/golden/golden_eval_v1.jsonl` (`120` rows, `84,955` bytes, LF line endings)
- **Lockfile:** `data/golden/golden_eval_v1.sha256`
- **SHA-256 Digest:** `dba8c550812ca7234ef87d96380ec395dcf9cca15473990d690e1721ad30cf37`
- **Generator:** `python scripts/build_golden_eval.py` (`SEED = 2027`, verified byte-identical across repeated runs)
- **CI Enforcement:** `tests/test_golden_eval.py` asserts exact SHA-256 checksum match, LF-only bytes, exact `120`-row schema, balanced slices, hard-negative ratio `>= 20%`, taxonomy skill alignment, and disjoint IDs against `data/synthetic/candidates.jsonl`.

### Strict Anti-Leakage Rules
1. **Disjoint ID Namespace:** Golden pairs use `GOLD-0001` through `GOLD-0120` and never reuse `CAND-<id>` or `JOB-<id>` records from `data/synthetic/`.
2. **Zero Training or Tuning Usage:** Golden pairs are read-only evaluation inputs. Neither TF-IDF vocabularies, embedding fine-tuning, logistic-regression weights, nor hyperparameter thresholds may fit on `data/golden/`.
3. **Zero PII & Proxy Exclusion:** All profiles are fully synthetic; zero names, emails, CNICs, addresses, genders, ages, universities, or city stereotypes appear in any pair record.

### Semantic Versioning & Change Control
- **PATCH (`v1.0.x`):** Typo or rationale wording fix only; never changes `relevance_label`, IDs, or skill sets.
- **MINOR (`v1.x.0`):** Adds new pairs or role slices while keeping all existing `v1.0.0` pairs and labels unchanged for historical comparability.
- **MAJOR (`v2.0.0`):** Modifies the `0-3` rubric definition or relabels existing pairs; requires a new file (`golden_eval_v2.jsonl`), new `.sha256` lockfile, PR sign-off, and side-by-side baseline re-benchmarking.
- **Immutability:** Never overwrite `golden_eval_v1.jsonl` in place after baseline scoring begins in Week 3.
