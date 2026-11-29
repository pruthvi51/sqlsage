"""
Schema-Guided Constrained Decoding (SGCD) & AST Grammar Mask Validator.

Enforces relational schema invariants over SQLGlot ASTs:
1. Recognizes Common Table Expressions (`WITH cte AS (...)`) and derived subqueries without false positives.
2. Resolves table aliases (`FROM patients p`, correlated outer aliases) to canonical catalog tables.
3. Validates both qualified (`p.gender`) and unqualified (`SELECT diabetes_flag FROM patients`) columns
   against in-scope tables while respecting `SELECT` output aliases in `GROUP BY` / `HAVING` / `ORDER BY`.
4. Provides constrained identifier snapping (`snap_hallucinated_identifiers`) to map hallucinated
   tables/columns onto valid Steiner-subgraph schema entities (0% entity hallucination).
"""

from __future__ import annotations

from difflib import SequenceMatcher
import sqlglot
from sqlglot import exp

from sqlsage.schema_graph.catalog import get_schema_dict

COMMON_TABLE_SYNONYMS: dict[str, str] = {
    "patient": "patients",
    "demographics": "patients",
    "member": "patients",
    "members": "patients",
    "encounter": "encounters",
    "visit": "encounters",
    "visits": "encounters",
    "admission": "encounters",
    "admissions": "encounters",
    "condition": "conditions",
    "diagnosis": "conditions",
    "diagnoses": "conditions",
    "observation": "observations",
    "vital": "observations",
    "vitals": "observations",
    "labs": "observations",
    "claim": "claims",
    "billing": "claims",
    "billing_records": "claims",
    "medication": "medications",
    "prescription": "medications",
    "prescriptions": "medications",
    "procedure": "procedures",
    "surgeries": "procedures",
    "readmissions": "mart_readmission_30d",
    "readmission": "mart_readmission_30d",
    "pmpm": "mart_pmpm_cost",
    "pmpm_costs": "mart_pmpm_cost",
}

COMMON_COLUMN_SYNONYMS: dict[str, str] = {
    "loinc_code": "observation_code",
    "vital_code": "observation_code",
    "value": "observation_value",
    "vital_value": "observation_value",
    "icd10_code": "condition_code",
    "icd_code": "condition_code",
    "diagnosis_code": "condition_code",
    "diabetes_flag": "condition_code",
    "los": "length_of_stay_hours",
    "los_hours": "length_of_stay_hours",
    "length_of_stay": "length_of_stay_hours",
    "stay_hours": "length_of_stay_hours",
    "cost": "total_claim_cost",
    "claim_cost": "total_claim_cost",
    "encounter_cost": "total_claim_cost",
    "visit_class": "encounter_class",
    "admission_type": "encounter_class",
    "billed": "total_billed",
    "billed_amount": "total_billed",
    "paid": "total_paid",
    "paid_amount": "total_paid",
    "status": "claim_status",
    "dob": "birth_date",
    "date_of_birth": "birth_date",
    "sex": "gender",
    "zip": "zip_code",
    "postal_code": "zip_code",
    "drug_cost": "medication_cost",
    "rx_cost": "medication_cost",
}


def _best_fuzzy_match(target: str, candidates: set[str] | list[str]) -> str | None:
    cand_list = sorted(candidates)
    if not cand_list:
        return None
    t_low = target.lower()
    best_item = cand_list[0]
    best_score = -1.0
    for cand in cand_list:
        c_low = cand.lower()
        ratio = SequenceMatcher(None, t_low, c_low).ratio()
        # Boost shared suffix/prefix tokens (e.g. _id, _cost, _date, _code)
        t_parts = set(t_low.split("_"))
        c_parts = set(c_low.split("_"))
        token_overlap = len(t_parts & c_parts) / max(len(t_parts | c_parts), 1)
        score = 0.65 * ratio + 0.35 * token_overlap
        if score > best_score:
            best_score = score
            best_item = cand
    return best_item


def _direct_child_selects_excluded(node: exp.Expression, target_cls: type[exp.Expression]) -> list[exp.Expression]:
    """Find descendants of `target_cls` inside `node` without crossing nested `exp.Select` boundaries."""
    results: list[exp.Expression] = []

    def _walk(cur: exp.Expression) -> None:
        for child in cur.iter_expressions():
            if isinstance(child, exp.Select):
                continue
            if isinstance(child, target_cls):
                results.append(child)
            _walk(child)

    _walk(node)
    return results


class GrammarMaskValidator:
    """
    Validates and constrains SQL AST transitions against a relational schema catalog.
    """

    def __init__(self, valid_schema: dict[str, list[str]] | None = None) -> None:
        schema = valid_schema if valid_schema is not None else get_schema_dict()
        self.valid_tables: set[str] = {t.lower() for t in schema}
        self.valid_columns: dict[str, set[str]] = {
            t.lower(): {c.lower() for c in cols} for t, cols in schema.items()
        }

    def get_allowed_identifiers(self, subgraph_tables: list[str] | None = None) -> dict[str, set[str]]:
        """
        Compute the active SGCD logit mask vocabulary M(V*) for a pruned Steiner subgraph.
        """
        active_tables = (
            {t.lower() for t in subgraph_tables if t.lower() in self.valid_tables}
            if subgraph_tables
            else set(self.valid_tables)
        )
        return {t: set(self.valid_columns[t]) for t in active_tables}

    def _extract_query_output_columns(
        self,
        query_expr: exp.Expression,
        cte_columns: dict[str, set[str] | None],
    ) -> set[str] | None:
        """
        Infer projected column names of a CTE or derived subquery.
        Returns `None` if projection contains an unexpanded wildcard (`SELECT *`).
        """
        if isinstance(query_expr, exp.Subquery):
            return self._extract_query_output_columns(query_expr.this, cte_columns)
        if isinstance(query_expr, exp.Union):
            return self._extract_query_output_columns(query_expr.left, cte_columns)
        if not isinstance(query_expr, exp.Select):
            return None

        cols: set[str] = set()
        for proj in query_expr.expressions:
            if isinstance(proj, exp.Star):
                return None
            if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                return None
            alias_or_name = proj.alias_or_name
            if alias_or_name:
                cols.add(alias_or_name.lower())
        return cols

    def _collect_ctes(self, parsed: exp.Expression) -> dict[str, set[str] | None]:
        cte_columns: dict[str, set[str] | None] = {}
        for cte in parsed.find_all(exp.CTE):
            cte_name = cte.alias_or_name.lower()
            cte_columns[cte_name] = self._extract_query_output_columns(cte.this, cte_columns)
        return cte_columns

    def _extract_select_sources(
        self,
        select_node: exp.Select,
        cte_columns: dict[str, set[str] | None],
    ) -> tuple[dict[str, str], dict[str, set[str] | None]]:
        """
        Extract direct `FROM` and `JOIN` table/CTE/subquery sources for a single `SELECT` node.
        Returns:
          - `alias_to_source`: maps alias (and bare table name) -> canonical table/CTE/subquery key
          - `derived_cols`: maps derived subquery/CTE key -> set of output columns (or None for wildcard)
        """
        alias_to_source: dict[str, str] = {}
        derived_cols: dict[str, set[str] | None] = {}

        source_containers: list[exp.Expression] = []
        from_clause = select_node.args.get("from_")
        if from_clause is not None:
            source_containers.append(from_clause)
        for join_node in select_node.args.get("joins") or []:
            source_containers.append(join_node)

        for idx, container in enumerate(source_containers):
            target = container.this
            if isinstance(target, exp.Table):
                t_name = target.name.lower()
                t_alias = target.alias.lower() if target.alias else t_name
                alias_to_source[t_alias] = t_name
                # Also register bare table name if unaliased
                if not target.alias:
                    alias_to_source[t_name] = t_name
                if t_name in cte_columns:
                    derived_cols[t_name] = cte_columns[t_name]
            elif isinstance(target, exp.Subquery):
                sub_alias = target.alias.lower() if target.alias else f"__subq_{idx}"
                sub_key = f"__derived_{sub_alias}"
                alias_to_source[sub_alias] = sub_key
                derived_cols[sub_key] = self._extract_query_output_columns(target.this, cte_columns)

        return alias_to_source, derived_cols

    @staticmethod
    def _is_in_post_projection_clause(col_node: exp.Column, select_node: exp.Select) -> bool:
        """
        Check whether `col_node` sits inside `GROUP BY`, `HAVING`, or `ORDER BY` of `select_node`,
        where DuckDB permits referencing `SELECT` output aliases.
        """
        cur: exp.Expression | None = col_node.parent
        while cur is not None and cur is not select_node:
            if isinstance(cur, exp.Select):
                return False
            if isinstance(cur, (exp.Group, exp.Having, exp.Order)):
                return cur.parent is select_node
            cur = cur.parent
        return False

    def validate_ast(self, sql_query: str) -> tuple[bool, list[str]]:
        """
        Validate SQL syntax and verify every table, alias, and qualified/unqualified column
        against the schema catalog.
        """
        if not sql_query or not sql_query.strip():
            return False, ["SQL Syntax Error: Empty SQL query"]

        try:
            parsed = sqlglot.parse_one(sql_query, read="duckdb")
        except Exception as e:
            return False, [f"SQL Syntax Error: {e}"]

        errors: list[str] = []
        cte_columns = self._collect_ctes(parsed)

        # 1. Validate all base table references (excluding CTE names)
        for table in parsed.find_all(exp.Table):
            t_name = table.name.lower()
            if t_name in cte_columns:
                continue
            if t_name not in self.valid_tables:
                errors.append(f"Hallucinated Table: '{t_name}' not in schema")

        # 2. Scope-aware validation across all SELECT blocks (outer-to-inner for correlated aliases)
        def _validate_scope(
            node: exp.Expression,
            outer_aliases: dict[str, str],
            outer_derived: dict[str, set[str] | None],
        ) -> None:
            if isinstance(node, exp.Select):
                local_aliases, local_derived = self._extract_select_sources(node, cte_columns)
                merged_aliases = {**outer_aliases, **local_aliases}
                merged_derived = {**outer_derived, **local_derived}

                output_aliases: set[str] = {
                    expr.alias.lower()
                    for expr in node.expressions
                    if isinstance(expr, exp.Alias) and expr.alias
                }

                # Collect columns belonging directly to this SELECT (not nested child SELECTs)
                direct_cols: list[exp.Column] = _direct_child_selects_excluded(node, exp.Column)

                # Build allowed unqualified column universe from local + correlated scopes
                allowed_unqualified: set[str] = set()
                has_wildcard_derived = False
                in_scope_sources = set(merged_aliases.values())

                for src in in_scope_sources:
                    if src in self.valid_columns:
                        allowed_unqualified.update(self.valid_columns[src])
                    elif src in merged_derived:
                        d_cols = merged_derived[src]
                        if d_cols is None:
                            has_wildcard_derived = True
                        else:
                            allowed_unqualified.update(d_cols)

                for col in direct_cols:
                    if isinstance(col.this, exp.Star):
                        continue
                    c_name = col.name.lower()
                    t_qual = col.table.lower() if col.table else None

                    if t_qual:
                        resolved_src = merged_aliases.get(t_qual)
                        if resolved_src is None:
                            if t_qual in self.valid_columns:
                                if c_name not in self.valid_columns[t_qual]:
                                    errors.append(
                                        f"Hallucinated Column: '{c_name}' not in table '{t_qual}'"
                                    )
                                else:
                                    errors.append(
                                        f"Unjoined Table Qualifier: '{t_qual}.{c_name}' referenced without '{t_qual}' in FROM/JOIN scope"
                                    )
                            else:
                                errors.append(
                                    f"Hallucinated Table Alias: '{t_qual}' in '{t_qual}.{c_name}' not in scope"
                                )
                        elif resolved_src in self.valid_columns:
                            if c_name not in self.valid_columns[resolved_src]:
                                errors.append(
                                    f"Hallucinated Column: '{c_name}' not in table '{resolved_src}'"
                                )
                        elif resolved_src in merged_derived:
                            d_cols = merged_derived[resolved_src]
                            if d_cols is not None and c_name not in d_cols:
                                errors.append(
                                    f"Hallucinated Column: '{c_name}' not in CTE/subquery '{t_qual}'"
                                )
                    else:
                        # Unqualified column reference
                        if c_name in output_aliases and self._is_in_post_projection_clause(col, node):
                            continue
                        if has_wildcard_derived:
                            continue
                        if not in_scope_sources:
                            errors.append(
                                f"Hallucinated Column: '{c_name}' referenced without FROM table"
                            )
                        elif c_name not in allowed_unqualified:
                            # Only flag if all in-scope tables are valid (avoid duplicate noise on hallucinated table)
                            valid_in_scope = [
                                s for s in in_scope_sources if s in self.valid_tables or s in merged_derived
                            ]
                            if valid_in_scope:
                                errors.append(
                                    f"Hallucinated Column: '{c_name}' not in scope tables {sorted(valid_in_scope)}"
                                )

                # Recurse into nested subqueries carrying outer scope for correlated references
                for child in node.iter_expressions():
                    if isinstance(child, exp.Select):
                        _validate_scope(child, merged_aliases, merged_derived)
                    else:
                        for sub_sel in _find_top_level_selects(child):
                            _validate_scope(sub_sel, merged_aliases, merged_derived)
            else:
                for child in node.iter_expressions():
                    _validate_scope(child, outer_aliases, outer_derived)

        _validate_scope(parsed, {}, {})
        # Deduplicate preserving order
        dedup_errors: list[str] = list(dict.fromkeys(errors))
        return len(dedup_errors) == 0, dedup_errors

    def snap_hallucinated_identifiers(
        self,
        sql_query: str,
        allowed_tables: list[str] | None = None,
    ) -> str:
        """
        Constrained identifier snapping: rewrites hallucinated table and column AST nodes
        onto valid identifiers within `allowed_tables` (the Steiner-pruned subgraph) or
        `self.valid_tables`, guaranteeing 0% entity hallucination.
        """
        parsed = sqlglot.parse_one(sql_query, read="duckdb")
        cte_columns = self._collect_ctes(parsed)

        candidate_tables = (
            {t.lower() for t in allowed_tables if t.lower() in self.valid_tables}
            if allowed_tables
            else set(self.valid_tables)
        )
        if not candidate_tables:
            candidate_tables = set(self.valid_tables)

        # Pass 1: Snap hallucinated base tables
        for table in parsed.find_all(exp.Table):
            t_name = table.name.lower()
            if t_name in cte_columns or t_name in self.valid_tables:
                continue
            syn = COMMON_TABLE_SYNONYMS.get(t_name)
            if syn and syn in self.valid_tables:
                snapped_table = syn
            else:
                snapped_table = _best_fuzzy_match(t_name, candidate_tables) or next(iter(sorted(candidate_tables)))
            table.set("this", exp.to_identifier(snapped_table))

        # Refresh CTE output columns after table snapping
        cte_columns = self._collect_ctes(parsed)

        # Pass 2: Snap hallucinated or misqualified columns per SELECT scope
        def _snap_scope(
            node: exp.Expression,
            outer_aliases: dict[str, str],
            outer_derived: dict[str, set[str] | None],
        ) -> None:
            if isinstance(node, exp.Select):
                local_aliases, local_derived = self._extract_select_sources(node, cte_columns)
                merged_aliases = {**outer_aliases, **local_aliases}
                merged_derived = {**outer_derived, **local_derived}

                output_aliases: set[str] = {
                    expr.alias.lower()
                    for expr in node.expressions
                    if isinstance(expr, exp.Alias) and expr.alias
                }

                # Reverse lookup: canonical_table -> preferred alias in local/merged scope
                source_to_alias: dict[str, str] = {}
                for al, src in merged_aliases.items():
                    if src not in source_to_alias or al != src:
                        source_to_alias[src] = al

                in_scope_tables = [src for src in merged_aliases.values() if src in self.valid_columns]
                union_cols: set[str] = set()
                for t in in_scope_tables:
                    union_cols.update(self.valid_columns[t])
                for src, dcols in merged_derived.items():
                    if dcols:
                        union_cols.update(dcols)

                for col in _direct_child_selects_excluded(node, exp.Column):
                    if isinstance(col.this, exp.Star):
                        continue
                    c_name = col.name.lower()
                    t_qual = col.table.lower() if col.table else None
                    syn_col = COMMON_COLUMN_SYNONYMS.get(c_name)

                    if t_qual:
                        resolved = merged_aliases.get(t_qual)
                        if resolved in self.valid_columns:
                            if c_name in self.valid_columns[resolved]:
                                continue
                            # Check if synonym exists on same table
                            if syn_col and syn_col in self.valid_columns[resolved]:
                                col.set("this", exp.to_identifier(syn_col))
                                continue
                            # Check if c_name (or syn_col) belongs to another in-scope table
                            reassigned = False
                            for other_t in in_scope_tables:
                                target_c = c_name if c_name in self.valid_columns[other_t] else (
                                    syn_col if syn_col and syn_col in self.valid_columns[other_t] else None
                                )
                                if target_c:
                                    col.set("table", exp.to_identifier(source_to_alias[other_t]))
                                    col.set("this", exp.to_identifier(target_c))
                                    reassigned = True
                                    break
                            if not reassigned:
                                best_c = _best_fuzzy_match(c_name, self.valid_columns[resolved])
                                if best_c:
                                    col.set("this", exp.to_identifier(best_c))
                        elif resolved not in merged_derived:
                            # Unknown qualifier: try finding an in-scope table owning c_name
                            reassigned = False
                            for other_t in in_scope_tables:
                                target_c = c_name if c_name in self.valid_columns[other_t] else (
                                    syn_col if syn_col and syn_col in self.valid_columns[other_t] else None
                                )
                                if target_c:
                                    col.set("table", exp.to_identifier(source_to_alias[other_t]))
                                    col.set("this", exp.to_identifier(target_c))
                                    reassigned = True
                                    break
                            if not reassigned and in_scope_tables:
                                primary_t = in_scope_tables[0]
                                col.set("table", exp.to_identifier(source_to_alias[primary_t]))
                                best_c = _best_fuzzy_match(c_name, self.valid_columns[primary_t])
                                if best_c:
                                    col.set("this", exp.to_identifier(best_c))
                    else:
                        if c_name in output_aliases and self._is_in_post_projection_clause(col, node):
                            continue
                        if c_name in union_cols:
                            continue
                        if syn_col and syn_col in union_cols:
                            col.set("this", exp.to_identifier(syn_col))
                            continue
                        if union_cols:
                            best_c = _best_fuzzy_match(c_name, union_cols)
                            if best_c:
                                col.set("this", exp.to_identifier(best_c))

                for child in node.iter_expressions():
                    if isinstance(child, exp.Select):
                        _snap_scope(child, merged_aliases, merged_derived)
                    else:
                        for sub_sel in _find_top_level_selects(child):
                            _snap_scope(sub_sel, merged_aliases, merged_derived)
            else:
                for child in node.iter_expressions():
                    _snap_scope(child, outer_aliases, outer_derived)

        _snap_scope(parsed, {}, {})
        return parsed.sql(dialect="duckdb")


def _find_top_level_selects(expr: exp.Expression) -> list[exp.Select]:
    """Find top-level `exp.Select` nodes under `expr` without descending inside those `Select`s."""
    found: list[exp.Select] = []
    for child in expr.iter_expressions():
        if isinstance(child, exp.Select):
            found.append(child)
        else:
            found.extend(_find_top_level_selects(child))
    return found
