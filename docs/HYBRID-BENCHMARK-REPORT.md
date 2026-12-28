# Hybrid Matcher Offline Benchmark Report

- **Dataset:** `data/golden/golden_eval_v1.jsonl` (`120` pairs, `4` role families, `32` hard negatives)
- **Config:** `config/hybrid_matcher.json` (`hybrid-v1.0.0`, weights `55/20/15/10`, mandatory cap `<= 55.0` when coverage `< 0.50`)
- **Runtime:** `0.439s` total (`3.66 ms/pair` on CPU, budget `< 10.0s`)

## Full Golden Benchmark (120 Pairs)

| Model | Precision@5 | NDCG@10 | Hard-Negative Rejection (<=55.0) |
| --- | ---: | ---: | ---: |
| Baseline (Pure Keyword Overlap) | 1.0000 | 1.0000 | 100.0% |
| **Hybrid Matcher (`hybrid-v1.0.0`)** | **1.0000** | **1.0000** | **100.0%** |
| Delta (Hybrid - Baseline) | +0.0000 | +0.0000 | +0.0 pp |

## Deterministic Dev (70) / Holdout (50) Split

| Split | Pairs | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 | Hybrid HN Rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 70 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| Holdout | 50 | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 100.0% |

## Slice Check (Fresh-Grad & Short-Resume Trade-off)

| Slice | Pairs | Baseline Mean Score | Hybrid Mean Score | Delta |
| --- | ---: | ---: | ---: | ---: |
| `length:long` | 60 | 25.83 | 42.68 | +16.85 |
| `length:short` | 60 | 29.44 | 47.10 | +17.66 |
| `tier:experienced` | 80 | 26.87 | 43.48 | +16.61 |
| `tier:fresh_grad` | 40 | 29.17 | 47.71 | +18.54 |

## Mandatory Cap Ablation (`55.0` Task Spec vs `45.0` RFC-001)

| Cap Setting | Precision@5 | NDCG@10 | Hard-Negative Rejection (<=55.0) |
| --- | ---: | ---: | ---: |
| `cap = 55.0` (Task Spec Default) | 1.0000 | 1.0000 | 100.0% |
| `cap = 45.0` (RFC-001 Strict) | 1.0000 | 1.0000 | 100.0% |

## Key Notes
- `sublinear_tf=True` with `ngram_range=(1, 2)` and `stop_words="english"` dampens repeated keyword stuffing.
- Canonical taxonomy normalization resolves aliases (`ML` -> `machine-learning`, `sklearn` -> `scikit-learn`) that pure keyword overlap misses.
- Zero-penalty `experience_alignment` on junior roles (`required_years_exp=0`) protects fresh graduates from unfair down-ranking.
- Both `cap=55.0` and `cap=45.0` preserve ranking order while rejecting mandatory-skill-deficient hard negatives.
