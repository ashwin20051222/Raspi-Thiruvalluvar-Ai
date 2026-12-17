# Raspi Thiruvalluvar v1.2.0 — Dual-Layer Evaluation Report

## Layer A — Retrieval & Routing Metrics (`ai_cli eval` + LangChain Pipeline)

| Dataset | Cases | Recall@1 | Recall@5 | Recall@15 | MRR@10 | Exact ID Acc | Exact p50 (ms) | Semantic p95 (ms) | OOS F1 |
|---------|------:|---------:|---------:|----------:|-------:|-------------:|---------------:|------------------:|-------:|
| `golden_eval_v1.jsonl` (baseline compat) | 380 | 0.803 | 0.912 | 0.938 | 0.851 | 0.978 | 0.10 | 25.16 | 0.753 |
| `golden_eval_v2.jsonl` (all) | 440 | 0.932 | 0.976 | 0.978 | 0.954 | 0.994 | 0.09 | 14.38 | 0.714 |
| `golden_eval_v2_dev.jsonl` (dev 50%) | 220 | 0.946 | 0.990 | 0.990 | 0.967 | 1.000 | 0.10 | 12.16 | 0.667 |
| `golden_eval_v2_holdout.jsonl` (holdout 50%) | 220 | 0.917 | 0.961 | 0.966 | 0.941 | 0.989 | 0.12 | 21.12 | 0.759 |

### Exact Lookup Breakdown (`golden_eval_v2.jsonl`)

- `digits_exact`: 70/70 (`1.000`)
- `number_words`: 70/70 (`1.000`)
- `ordinals`: 39/40 (`0.975`)
- `deictic_active`: 22/30 (`0.733`)

## Layer B — Grounded Answer, Guardrail & Bilingual Parity Audit

- **SQLite Citation Grounding Rate**: `1.000`
- **Age-Tier Format Accuracy (Kids/Youth/Adult)**: `1.000`
- **LangChain `ThirukkuralSqliteRetriever` Recall@15 (230 cases)**: `0.900`
- **Kids `Inbam` Redirect Rate (40 cases)**: `1.000`
- **Tamil / English Parity (`semantic_ta` vs `semantic_en` R@15)**: `0.926` vs `0.990` (gap `0.063`)
- **Semantic p95 Latency Gate (`<= 35.0 ms`)**: `14.38 ms` (`within_budget=True`)
- **Live `llama-server` Probe**: `probed=False`, `zero_think_leaks=True`
