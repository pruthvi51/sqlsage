"""
SQLSage 4-Stage Neuro-Symbolic NL-to-SQL Pipeline:
  Stage 1: MinHash LSH Schema & Cell-Value Grounding
  Stage 2: NetworkX Steiner Tree Schema Graph Compression (SGCF)
  Stage 3: Compositional / LLM SQL Synthesis + AST Grammar Masking
  Stage 4: Execution-Grounded DuckDB Feedback Sandbox & Iterative Repair
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

import sqlglot

from sqlsage.agent.self_correction import SandboxExecutionEngine
from sqlsage.constrained_decoding.grammar_mask import GrammarMaskValidator
from sqlsage.schema_graph.catalog import CARELAKE_TABLE_MAP, get_schema_dict
from sqlsage.schema_graph.graph import SchemaGraph, build_carelake_schema_graph
from sqlsage.schema_graph.minhash_lsh import LSHMatch, MinHashLSHIndex, build_carelake_lsh_index


@dataclass
class PipelineResult:
    question: str
    sql: str
    ok: bool
    columns: list[str]
    rows: list[tuple[Any, ...]]
    error: str
    backend: str
    lsh_matches: list[LSHMatch] = field(default_factory=list)
    target_tables: list[str] = field(default_factory=list)
    steiner_tables: list[str] = field(default_factory=list)
    join_edges: list[dict[str, str]] = field(default_factory=list)
    compression_stats: dict[str, Any] = field(default_factory=dict)
    syntax_valid: bool = True
    hallucinations: list[str] = field(default_factory=list)
    repaired: bool = False
    repair_iterations: int = 0


# Domain keyword cues that augment MinHash LSH for high-recall table/column grounding
_TABLE_KEYWORD_CUES: dict[str, tuple[str, ...]] = {
    "patients": (
        "patient",
        "patients",
        "demographic",
        "demographics",
        "gender",
        "male",
        "female",
        "zip",
        "zipcode",
        "birth",
        "dob",
        "city",
        "state",
        "race",
        "ethnicity",
    ),
    "encounters": (
        "encounter",
        "encounters",
        "admission",
        "admissions",
        "visit",
        "visits",
        "stay",
        "stays",
        "length of stay",
        "los",
        "inpatient",
        "outpatient",
        "emergency",
        "ambulatory",
        "urgent",
        "wellness",
        "discharge",
        "claim cost",
        "medical cost",
        "encounter cost",
        "encounter class",
    ),
    "conditions": (
        "condition",
        "conditions",
        "diagnosis",
        "diagnoses",
        "diagnosed",
        "disease",
        "diabetes",
        "hypertension",
        "asthma",
        "heart failure",
        "chf",
        "ckd",
        "kidney",
        "copd",
        "icd",
        "e11.9",
        "i10",
        "j45",
        "i50",
        "n18",
    ),
    "observations": (
        "observation",
        "observations",
        "vital",
        "vitals",
        "blood pressure",
        "systolic",
        "diastolic",
        "hba1c",
        "a1c",
        "bmi",
        "heart rate",
        "glucose",
        "lab",
        "loinc",
        "8480-6",
        "8462-4",
        "4548-4",
    ),
    "claims": (
        "claim",
        "claims",
        "billed",
        "paid",
        "denied",
        "pending",
        "insurance",
        "reimbursement",
        "payment ratio",
        "claim status",
    ),
    "medications": (
        "medication",
        "medications",
        "drug",
        "drugs",
        "prescribed",
        "prescription",
        "metformin",
        "lisinopril",
        "insulin",
        "albuterol",
        "atorvastatin",
        "rxnorm",
    ),
    "procedures": (
        "procedure",
        "procedures",
        "surgery",
        "surgical",
        "cpt",
        "colonoscopy",
        "echocardiogram",
        "mri",
        "biopsy",
    ),
    "mart_readmission_30d": (
        "readmission",
        "readmissions",
        "readmitted",
        "30-day",
        "30 day",
        "index encounter",
    ),
    "mart_pmpm_cost": (
        "pmpm",
        "per member per month",
        "member month",
        "monthly cost",
        "monthly spend",
    ),
}

_CELL_VALUE_PATTERNS: list[tuple[str, str, str, str]] = [
    (r"\btype\s*2\s*diabetes\b|\bdiabetes\b|\bsugar\s*sickness\b|\be11\.9\b", "conditions", "condition_code", "E11.9"),
    (r"\bhypertension\b|\bhigh\s+bp\b|\bhigh\s+blood\s+pressure\b|\bi10\b", "conditions", "condition_code", "I10"),
    (r"\basthma\b|\bj45\.909\b", "conditions", "condition_code", "J45.909"),
    (r"\bheart\s+failure\b|\bchf\b|\bi50\.9\b", "conditions", "condition_code", "I50.9"),
    (r"\bchronic\s+kidney\b|\bckd\b|\bn18\.3\b", "conditions", "condition_code", "N18.3"),
    (r"\bsystolic\b|\b8480-6\b", "observations", "observation_code", "8480-6"),
    (r"\bdiastolic\b|\b8462-4\b", "observations", "observation_code", "8462-4"),
    (r"\bhba1c\b|\ba1c\b|\b4548-4\b", "observations", "observation_code", "4548-4"),
    (r"\binpatient\b", "encounters", "encounter_class", "INPATIENT"),
    (r"\bemergency\b|\ber\s+visit", "encounters", "encounter_class", "EMERGENCY"),
    (r"\bambulatory\b|\boutpatient\b", "encounters", "encounter_class", "AMBULATORY"),
    (r"\burgent\s*care\b", "encounters", "encounter_class", "URGENTCARE"),
    (r"\bwellness\b", "encounters", "encounter_class", "WELLNESS"),
    (r"\bpaid\b(?!\s+to\s+total\s+billed)", "claims", "claim_status", "PAID"),
    (r"\bdenied\b", "claims", "claim_status", "DENIED"),
    (r"\bpending\b", "claims", "claim_status", "PENDING"),
    (r"\bfemale\b|\bwomen\b", "patients", "gender", "F"),
    (r"\bmale\b|\bmen\b", "patients", "gender", "M"),
]

_MONTH_MAP: dict[str, str] = {
    "january": "01",
    "february": "02",
    "march": "03",
    "april": "04",
    "may": "05",
    "june": "06",
    "july": "07",
    "august": "08",
    "september": "09",
    "october": "10",
    "november": "11",
    "december": "12",
}


class SQLSagePipeline:
    """Unified 4-stage NL-to-SQL pipeline supporting offline synthesis and optional LLM API."""

    def __init__(
        self,
        schema_graph: SchemaGraph | None = None,
        lsh_index: MinHashLSHIndex | None = None,
        validator: GrammarMaskValidator | None = None,
        sandbox: SandboxExecutionEngine | None = None,
        use_llm: bool = False,
    ) -> None:
        self.schema_graph = schema_graph or build_carelake_schema_graph()
        self.lsh = lsh_index or build_carelake_lsh_index(min_jaccard=0.45)
        self.schema_dict = get_schema_dict()
        self.validator = validator or GrammarMaskValidator(self.schema_dict)
        self.sandbox = sandbox or SandboxExecutionEngine(schema_graph=self.schema_graph)
        self.use_llm = use_llm

    def _ground_entities(self, question: str) -> tuple[list[LSHMatch], list[str], list[tuple[str, str, str]]]:
        """Stage 1: MinHash LSH search + clinical entity/value cue extraction."""
        q_lower = question.lower()
        matches = self.lsh.search(question, min_jaccard=0.45)

        table_scores: dict[str, float] = {}
        cell_filters: list[tuple[str, str, str]] = []
        seen_filters: set[tuple[str, str, str]] = set()

        for m in matches:
            if m.table and m.table in CARELAKE_TABLE_MAP:
                table_scores[m.table] = max(table_scores.get(m.table, 0.0), m.jaccard_score)
            if m.entity_type == "cell_value" and m.table and m.column:
                key = (m.table, m.column, m.canonical_value)
                if key not in seen_filters:
                    seen_filters.add(key)
                    cell_filters.append(key)

        for pattern, tbl, col, val in _CELL_VALUE_PATTERNS:
            if re.search(pattern, q_lower):
                key = (tbl, col, val)
                if key not in seen_filters:
                    seen_filters.add(key)
                    cell_filters.append(key)
                table_scores[tbl] = max(table_scores.get(tbl, 0.0), 0.92)

        for tbl, keywords in _TABLE_KEYWORD_CUES.items():
            for kw in keywords:
                if re.search(rf"\b{re.escape(kw)}\b", q_lower):
                    table_scores[tbl] = max(table_scores.get(tbl, 0.0), 0.85)
                    break

        # Disambiguate "claim cost" (encounters.total_claim_cost) vs insurance claims table
        if "claim cost" in q_lower and "billed" not in q_lower and "claim status" not in q_lower and "insurance claim" not in q_lower:
            if not any(t == "claims" for t, _, _ in cell_filters):
                table_scores.pop("claims", None)
                table_scores["encounters"] = max(table_scores.get("encounters", 0.0), 0.95)

        if not table_scores:
            table_scores["patients"] = 0.5

        ranked_tables = [t for t, _ in sorted(table_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        # Keep top relevant tables (avoid pulling unrelated distractors)
        primary_tables = [t for t in ranked_tables if table_scores[t] >= 0.75] or ranked_tables[:2]
        return matches, primary_tables, cell_filters

    def _synthesize_llm_sql(self, question: str, pruned_sgcf: str, cell_filters: list[tuple[str, str, str]]) -> str | None:
        """Optional OpenAI-compatible LLM backend using pruned SGCF prompt."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            import httpx
        except ImportError:
            return None

        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("SQLSAGE_LLM_MODEL", "gpt-4o-mini")
        hints = "\n".join(f"- {t}.{c} = '{v}'" for t, c, v in cell_filters)
        prompt = (
            "Return ONLY a valid DuckDB SELECT SQL query (no markdown fences).\n\n"
            f"Pruned Schema (SGCF):\n{pruned_sgcf}\n\n"
            f"Grounded Value Hints:\n{hints or 'None'}\n\n"
            f"Question: {question}"
        )
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            content = re.sub(r"^```(?:sql)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
            return content
        except Exception:
            return None

    def _synthesize_compositional_sql(
        self,
        question: str,
        target_tables: list[str],
        steiner_tables: list[str],
        join_edges: list[dict[str, str]],
        cell_filters: list[tuple[str, str, str]],
    ) -> str:
        """
        Stage 3 (Offline Compositional Synthesizer):
        Builds SQL strictly from question semantics, LSH value matches, and Steiner join edges.
        Never reads or looks up any benchmark dataset.
        """
        q = question.lower()
        tables_in_scope = list(dict.fromkeys(steiner_tables or target_tables))

        # Choose base table (prefer fact/mart table if present)
        priority_order = [
            "mart_readmission_30d",
            "mart_pmpm_cost",
            "claims",
            "encounters",
            "conditions",
            "observations",
            "medications",
            "procedures",
            "patients",
        ]
        base_table = next((t for t in priority_order if t in tables_in_scope), tables_in_scope[0])

        # Build JOIN clauses from Steiner tree edges (BFS from base_table)
        joined: list[str] = [base_table]
        join_clauses: list[str] = []
        remaining_edges = list(join_edges)
        changed = True
        while changed:
            changed = False
            for edge in list(remaining_edges):
                u, v = edge["left_table"], edge["right_table"]
                cond = edge["join_condition"]
                if u in joined and v not in joined:
                    joined.append(v)
                    join_clauses.append(f"JOIN {v} ON {cond}")
                    remaining_edges.remove(edge)
                    changed = True
                elif v in joined and u not in joined:
                    joined.append(u)
                    join_clauses.append(f"JOIN {u} ON {cond}")
                    remaining_edges.remove(edge)
                    changed = True

        # Ensure every table needed by cell_filters is joined if in graph
        def col_ref(tbl: str, col: str) -> str:
            return f"{tbl}.{col}" if len(joined) > 1 else col

        # Special ratio pattern: paid to billed ratio
        is_paid_billed_ratio = ("ratio" in q and "paid" in q and "billed" in q)

        # Determine aggregation intent
        agg_func: str | None = None
        if is_paid_billed_ratio:
            agg_func = "RATIO"
        elif re.search(r"\b(average|avg|mean)\b", q):
            agg_func = "AVG"
        elif re.search(r"\b(maximum|max|highest|largest|most expensive)\b", q):
            agg_func = "MAX"
        elif re.search(r"\b(minimum|min|lowest|smallest|shortest)\b", q):
            agg_func = "MIN"
        elif re.search(r"\b(total\s+(?:medical\s+)?(?:claim\s+|billed\s+|paid\s+|pmpm\s+)?cost|total\s+paid|total\s+billed|sum\s+of|sum\b)\b", q):
            agg_func = "SUM"
        elif re.search(r"\b(count|how many|total number|number of)\b", q):
            agg_func = "COUNT"

        # Determine GROUP BY column
        group_by: list[tuple[str, str]] = []
        if re.search(r"\b(grouped\s+by|group\s+by|by\s+each|per\s+encounter\s+class|by\s+encounter\s+class)\b", q) or re.search(
            r"\bby\s+(gender|encounter\s+class|claim\s+status|condition\s+code|city|state|zip\s*code|patient|member\s+month|observation\s+code)\b",
            q,
        ):
            if "encounter class" in q and "encounters" in joined:
                group_by.append(("encounters", "encounter_class"))
            elif "gender" in q and "patients" in joined:
                group_by.append(("patients", "gender"))
            elif "claim status" in q and "claims" in joined:
                group_by.append(("claims", "claim_status"))
            elif "condition code" in q and "conditions" in joined:
                group_by.append(("conditions", "condition_code"))
            elif "observation code" in q and "observations" in joined:
                group_by.append(("observations", "observation_code"))
            elif "member month" in q and "mart_pmpm_cost" in joined:
                group_by.append(("mart_pmpm_cost", "member_month"))
            elif "zip" in q and "patients" in joined:
                group_by.append(("patients", "zip_code"))
            elif "city" in q and "patients" in joined:
                group_by.append(("patients", "city"))
            elif "state" in q and "patients" in joined:
                group_by.append(("patients", "state"))
            elif "patient" in q and "patients" in joined:
                group_by.append(("patients", "patient_id"))
                if "name" in q or "first_name" in q:
                    group_by.append(("patients", "first_name"))

        # Build WHERE predicates
        where_clauses: list[str] = []
        for tbl, col, val in cell_filters:
            if tbl in joined:
                # Don't filter by gender if we're grouping by gender and didn't specify a single gender
                if col == "gender" and ("patients", "gender") in group_by:
                    continue
                where_clauses.append(f"{col_ref(tbl, col)} = '{val}'")

        if "mart_readmission_30d" in joined and re.search(r"\b30[- ]day\s+readmission|\breadmitted\b", q):
            if not re.search(r"\bnon[- ]readmission|\bnot\s+readmitted\b", q):
                where_clauses.append(f"{col_ref('mart_readmission_30d', 'is_30day_readmission')} = 1")

        # Zip code filter
        zip_m = re.search(r"\bzip(?:\s*code)?\s*(?:is\s+|of\s+|=\s*)?['\"]?(\d{5})['\"]?", q)
        if zip_m and "patients" in joined:
            where_clauses.append(f"{col_ref('patients', 'zip_code')} = '{zip_m.group(1)}'")

        # Month-year filter (e.g., "January 2024" -> '2024-01')
        month_m = re.search(r"\b(" + "|".join(_MONTH_MAP.keys()) + r")\s+(20\d{2})\b", q)
        if month_m:
            ym = f"{month_m.group(2)}-{_MONTH_MAP[month_m.group(1)]}"
            if "mart_pmpm_cost" in joined:
                where_clauses.append(f"{col_ref('mart_pmpm_cost', 'member_month')} = '{ym}'")
        else:
            year_m = re.search(r"\bin\s+(20\d{2})\b", q)
            if year_m:
                yr = int(year_m.group(1))
                if "encounters" in joined:
                    where_clauses.append(
                        f"{col_ref('encounters', 'start_time')} >= '{yr}-01-01' "
                        f"AND {col_ref('encounters', 'start_time')} < '{yr + 1}-01-01'"
                    )
                elif "claims" in joined:
                    where_clauses.append(
                        f"{col_ref('claims', 'service_date')} >= '{yr}-01-01' "
                        f"AND {col_ref('claims', 'service_date')} < '{yr + 1}-01-01'"
                    )

        # Numeric comparison threshold (e.g., "exceeded 4000", "greater than 140", "under 500")
        gt_m = re.search(r"\b(?:exceed(?:ed|s|ing)?|greater than|more than|over|above|>)\s*\$?(\d+(?:\.\d+)?)\b", q)
        lt_m = re.search(r"\b(?:less than|under|below|<)\s*\$?(\d+(?:\.\d+)?)\b", q)
        if gt_m or lt_m:
            op = ">" if gt_m else "<"
            num = float((gt_m or lt_m).group(1))
            if "pmpm" in q and "mart_pmpm_cost" in joined:
                where_clauses.append(f"{col_ref('mart_pmpm_cost', 'pmpm_cost')} {op} {num}")
            elif ("length of stay" in q or "hours" in q) and "encounters" in joined:
                where_clauses.append(f"{col_ref('encounters', 'length_of_stay_hours')} {op} {num}")
            elif ("pressure" in q or "observation" in q or "hba1c" in q or "value" in q) and "observations" in joined:
                where_clauses.append(f"{col_ref('observations', 'observation_value')} {op} {num}")
            elif "billed" in q and "claims" in joined:
                where_clauses.append(f"{col_ref('claims', 'total_billed')} {op} {num}")
            elif "paid" in q and "claims" in joined:
                where_clauses.append(f"{col_ref('claims', 'total_paid')} {op} {num}")
            elif "encounters" in joined:
                where_clauses.append(f"{col_ref('encounters', 'total_claim_cost')} {op} {num}")

        # Determine target metric column for SUM/AVG/MIN/MAX
        def pick_metric() -> tuple[str, str]:
            if "pmpm" in q and "mart_pmpm_cost" in joined:
                return ("mart_pmpm_cost", "pmpm_cost")
            if ("length of stay" in q or "los" in q or "hours" in q) and "encounters" in joined:
                return ("encounters", "length_of_stay_hours")
            if ("blood pressure" in q or "systolic" in q or "diastolic" in q or "hba1c" in q or "observation" in q) and "observations" in joined:
                return ("observations", "observation_value")
            if "billed" in q and "claims" in joined:
                return ("claims", "total_billed")
            if "paid" in q and "claims" in joined and "claim cost" not in q:
                return ("claims", "total_paid")
            if "encounters" in joined:
                return ("encounters", "total_claim_cost")
            if "claims" in joined:
                return ("claims", "total_billed")
            if "observations" in joined:
                return ("observations", "observation_value")
            return (base_table, "patient_id")

        # Build SELECT list
        select_exprs: list[str] = [col_ref(t, c) for t, c in group_by]

        if agg_func == "RATIO" and "claims" in joined:
            select_exprs.append(
                f"SUM({col_ref('claims', 'total_paid')}) / NULLIF(SUM({col_ref('claims', 'total_billed')}), 0) AS payment_ratio"
            )
        elif agg_func == "COUNT":
            if (
                re.search(r"\bdistinct\b|\bunique\b|\bnumber of patients\b|\bhow many patients\b|\bpatients diagnosed\b", q)
                and base_table != "patients"
                and "patient_id" in self.schema_dict.get(base_table, [])
            ):
                select_exprs.append(f"COUNT(DISTINCT {col_ref(base_table, 'patient_id')})")
            else:
                select_exprs.append("COUNT(*)")
        elif agg_func in {"SUM", "AVG", "MIN", "MAX"}:
            mt, mc = pick_metric()
            select_exprs.append(f"{agg_func}({col_ref(mt, mc)})")
        else:
            # Listing / retrieval query
            if "patients" in joined and len(joined) == 1:
                select_exprs = ["patient_id", "first_name"]
            elif "encounters" in joined and len(joined) == 1:
                select_exprs = ["encounter_id", "total_claim_cost"]
            elif "patients" in joined and "conditions" in joined:
                select_exprs = [
                    "patients.patient_id",
                    "patients.first_name",
                    "conditions.condition_code",
                    "conditions.description",
                ]
            elif "patients" in joined and "encounters" in joined:
                select_exprs = [
                    "patients.patient_id",
                    "patients.gender",
                    "encounters.encounter_id",
                    "encounters.total_claim_cost",
                ]
            else:
                cols = self.schema_dict.get(base_table, ["*"])[:3]
                select_exprs = [col_ref(base_table, c) for c in cols]

        sql_parts = [f"SELECT {', '.join(select_exprs)}", f"FROM {base_table}"]
        if join_clauses:
            sql_parts.extend(join_clauses)
        if where_clauses:
            sql_parts.append("WHERE " + " AND ".join(where_clauses))
        if group_by:
            sql_parts.append("GROUP BY " + ", ".join(col_ref(t, c) for t, c in group_by))

        # Optional TOP-N / ORDER BY
        top_m = re.search(r"\btop\s+(\d+)\b", q)
        if top_m:
            order_target = select_exprs[-1]
            if " AS " in order_target.upper():
                order_target = order_target.split()[-1]
            sql_parts.append(f"ORDER BY {order_target} DESC LIMIT {int(top_m.group(1))}")

        return " ".join(sql_parts)

    def translate(self, question: str) -> PipelineResult:
        """Execute all 4 stages of SQLSage end-to-end."""
        # Stage 1: MinHash LSH grounding
        matches, target_tables, cell_filters = self._ground_entities(question)

        # Stage 2: NetworkX Steiner tree schema graph compression
        valid_targets = self.schema_graph.validate_tables(target_tables)
        steiner_tables = self.schema_graph.extract_connecting_subgraph(valid_targets)
        join_edges = self.schema_graph.extract_join_edges(valid_targets)
        pruned_sgcf = self.schema_graph.render_pruned_sgcf(valid_targets)
        compression_stats = self.schema_graph.measure_compression(valid_targets)

        # Stage 3: Synthesis + AST Grammar Masking
        backend = "compositional"
        candidate_sql = None
        if self.use_llm:
            candidate_sql = self._synthesize_llm_sql(question, pruned_sgcf, cell_filters)
            if candidate_sql:
                backend = "llm"

        if not candidate_sql:
            candidate_sql = self._synthesize_compositional_sql(
                question=question,
                target_tables=valid_targets,
                steiner_tables=steiner_tables,
                join_edges=join_edges,
                cell_filters=cell_filters,
            )

        is_valid, violations = self.validator.validate_ast(candidate_sql)
        if not is_valid:
            candidate_sql, _ = self.validator.snap_hallucinated_identifiers(
                candidate_sql, subgraph_tables=steiner_tables
            )
            is_valid, violations = self.validator.validate_ast(candidate_sql)

        syntax_valid = True
        try:
            sqlglot.parse_one(candidate_sql, read="duckdb")
        except Exception:
            syntax_valid = False

        # Stage 4: Execution-grounded DuckDB sandbox & iterative self-correction
        exec_res = self.sandbox.execute_with_repair(candidate_sql, max_iters=3)
        final_sql = exec_res["final_sql"]
        _, final_violations = self.validator.validate_ast(final_sql)

        return PipelineResult(
            question=question,
            sql=final_sql,
            ok=bool(exec_res["ok"]),
            columns=list(exec_res["columns"]),
            rows=list(exec_res["rows"]),
            error=str(exec_res["error"]),
            backend=backend,
            lsh_matches=matches,
            target_tables=valid_targets,
            steiner_tables=steiner_tables,
            join_edges=join_edges,
            compression_stats=compression_stats,
            syntax_valid=syntax_valid,
            hallucinations=final_violations,
            repaired=bool(exec_res["was_repaired"]),
            repair_iterations=int(exec_res["iterations"]),
        )
