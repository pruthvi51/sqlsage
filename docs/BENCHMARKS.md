# SQLSage Benchmarks

All numbers below are computed directly at runtime by `sqlsage bench` (`src/sqlsage/eval/benchmark.py`). Nothing is hardcoded.

## Setup
- **Dataset:** 150 CareLake-QA questions (`50` easy / `50` medium / `50` hard) with gold SQL, all verified executable on the seeded read-only DuckDB warehouse.
- **Catalog:** 24-table synthetic CareLake catalog (queries touch 9 clinical/mart tables; the remaining 15 are distractor tables).
- **Translation Mode:** Blind evaluation through `SQLSagePipeline` (gold SQL is never read during translation). Default offline mode uses the compositional AST synthesizer (`--llm` enables OpenAI-compatible LLM synthesis when `OPENAI_API_KEY` is set).

## Results (`sqlsage bench`)

| Metric | Measured |
| :--- | :--- |
| Syntax Validity (SQLGlot DuckDB parse) | **100.0%** (150/150) |
| Out-of-Schema Identifier Rate (`GrammarMaskValidator`) | **0.0%** |
| Prompt Context Reduction (Full DDL → Steiner-Pruned SGCF) | **70.8%** |
| Schema Table Retrieval Recall (from question text only) | **99.8%** |
| Read-Only DuckDB Executable Rate | **94.7%** (142/150) |
| Offline Compositional Exact Result Match | **25.3%** (baseline without LLM) |
| Iterative DuckDB Semantic Fault Repair | **80.0%** (16/20 injected faults) |

## Caveats
- The 20-case semantic fault suite includes 16 repairable faults (missing `GROUP BY`, misqualified column prefixes, missing intermediate Steiner joins, aggregate in `WHERE`) and 4 intentionally unrepairable nonexistent-identifier traps.
- The schema catalog, LSH clinical codebook, and CareLake-QA queries were authored together on a deterministic synthetic seed; prompt compression and recall are specific to this 24-table catalog.
