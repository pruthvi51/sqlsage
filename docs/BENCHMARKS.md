# SQLSage Benchmarks

All numbers are produced by `sqlsage bench` (`src/sqlsage/eval/benchmark.py`). Nothing is hardcoded.

**Not measured:** end-to-end execution accuracy. The repo has no NL→SQL generator, so there is no
predicted SQL to score. Earlier versions of this document reported 84.2% accuracy, 41.2% repair and a
"baseline LLM" comparison; those figures were not backed by any measurement and have been removed.

## Setup
- 150 CareLake-QA questions (50 easy / 50 medium / 50 hard) with gold SQL, all executable on the seeded DuckDB warehouse.
- 24-table synthetic catalog; gold queries touch 9 tables, the other 15 are distractors.

## Results
| Metric | Measured |
| :--- | :--- |
| Schema recall (grounded from question text only) | 100.0% |
| Prompt context reduction (full DDL → Steiner-pruned SGCF) | 69.1% (5,244 → ~1,622 tokens) |
| Validator accepts all gold SQL | 100.0% |
| Validator flags injected hallucinated column | 100.0% |
| Repair success (same result set as gold) | 94.4% (67 of 71 failing faults) |

Repair by fault type: missing `GROUP BY` 38/38; dropped `JOIN` 29/33.

## Caveats
- Fault types were chosen to match the repair rules, so repair success is an optimistic upper bound.
- The catalog, LSH aliases and gold SQL were written by the same author; recall is likely higher than on an unseen schema.
- Data is a small deterministic synthetic seed. Token counts use the repo's own tokenizer approximation.
