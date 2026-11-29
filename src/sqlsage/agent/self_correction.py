"""
Execution-Grounded Progressive Self-Correction Sandbox Engine (DuckDB).

Provides:
1. Deterministic, idempotent CareLake 24-table synthetic warehouse seeding.
2. Strict read-only `SELECT` / `WITH` AST & keyword guardrails blocking DDL/DML mutations.
3. Iterative execution-grounded semantic repair (`max_iters=3`) resolving real DuckDB
   Binder/Catalog/Conversion errors:
   - Missing `GROUP BY` non-aggregated projections
   - Misqualified `table.column` prefixes (rewriting to owning joined table)
   - Unjoined foreign-key table references (auto-injecting Steiner FK `JOIN` paths)
   - Ambiguous unqualified column references across joined tables
   - Aggregate functions placed inside `WHERE` (migrated to `HAVING`)
   - Temporal `DATE`/`TIMESTAMP` vs integer year comparison mismatches
"""

from __future__ import annotations

import re
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp

from sqlsage.schema_graph.catalog import (
    CARELAKE_TABLES,
    get_schema_dict,
    seed_carelake_duckdb,
)
from sqlsage.schema_graph.graph import SchemaGraph, build_carelake_schema_graph

FORBIDDEN_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "REPLACE",
        "MERGE",
        "COPY",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "CALL",
        "INSTALL",
        "LOAD",
        "EXPORT",
        "IMPORT",
        "GRANT",
        "REVOKE",
    }
)

TEMPORAL_COLUMNS: frozenset[str] = frozenset(
    {
        "birth_date",
        "start_time",
        "stop_time",
        "onset_date",
        "resolved_date",
        "observation_date",
        "service_date",
        "start_date",
        "stop_date",
        "performed_date",
        "hire_date",
        "recorded_date",
        "administered_date",
        "implant_date",
        "supplied_date",
        "ordered_timestamp",
        "event_timestamp",
    }
)

# Priority order when choosing a canonical owner table for a column
CORE_TABLE_PRIORITY: tuple[str, ...] = (
    "patients",
    "encounters",
    "conditions",
    "observations",
    "claims",
    "medications",
    "procedures",
    "mart_readmission_30d",
    "mart_pmpm_cost",
)


class SandboxExecutionEngine:
    """
    Isolated read-only DuckDB execution sandbox with progressive AST semantic repair.
    """

    def __init__(
        self,
        db_con: duckdb.DuckDBPyConnection | None = None,
        schema_graph: SchemaGraph | None = None,
    ) -> None:
        self.con: duckdb.DuckDBPyConnection = db_con if db_con is not None else duckdb.connect(":memory:")
        self.schema_graph: SchemaGraph = schema_graph if schema_graph is not None else build_carelake_schema_graph()
        self.schema_dict: dict[str, list[str]] = get_schema_dict()
        self._col_to_tables: dict[str, list[str]] = self._build_column_owner_index()
        self._init_warehouse()

    def _build_column_owner_index(self) -> dict[str, list[str]]:
        owners: dict[str, list[str]] = {}
        priority_rank = {t: idx for idx, t in enumerate(CORE_TABLE_PRIORITY)}
        for tbl in CARELAKE_TABLES:
            for col in tbl.columns:
                owners.setdefault(col.name.lower(), []).append(tbl.name.lower())
        for col_name, t_list in owners.items():
            t_list.sort(key=lambda t: (priority_rank.get(t, 99), t))
        return owners

    def _init_warehouse(self) -> None:
        seed_carelake_duckdb(self.con)

    @staticmethod
    def validate_readonly_guardrail(sql_query: str) -> tuple[bool, str]:
        """
        Verify `sql_query` is a single read-only `SELECT` / `WITH` analytical query.
        Blocks all DDL/DML/administrative statements.
        """
        if not sql_query or not sql_query.strip():
            return False, "Security Error: Empty SQL statement is not permitted."

        # Fast lexical check outside string literals
        scrubbed = re.sub(r"'[^']*'", "''", sql_query)
        upper_tokens = set(re.findall(r"\b[A-Z_]+\b", scrubbed.upper()))
        blocked = sorted(upper_tokens & FORBIDDEN_SQL_KEYWORDS)
        if blocked:
            return (
                False,
                f"Security Violation: Read-only DuckDB sandbox blocked forbidden keyword(s): {', '.join(blocked)}",
            )

        try:
            statements = [s for s in sqlglot.parse(sql_query, read="duckdb") if s is not None]
        except Exception:
            # Allow syntax errors to pass guardrail so normal parser diagnostics report them
            return True, ""

        if len(statements) != 1:
            return False, "Security Violation: Multi-statement SQL execution is prohibited in read-only sandbox."

        stmt = statements[0]
        if not isinstance(stmt, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
            return (
                False,
                f"Security Violation: Only read-only SELECT/WITH queries are allowed (got {stmt.__class__.__name__}).",
            )
        return True, ""

    def execute_query(self, sql_query: str) -> tuple[bool, list[str], list[tuple[Any, ...]], str]:
        """
        Execute a read-only SQL query and return `(ok, column_names, rows, error_message)`.
        """
        allowed, sec_err = self.validate_readonly_guardrail(sql_query)
        if not allowed:
            return False, [], [], sec_err

        try:
            cursor = self.con.execute(sql_query)
            rows = cursor.fetchall()
            columns = [desc[0] for desc in (cursor.description or [])]
            return True, columns, rows, ""
        except Exception as e:
            return False, [], [], str(e)

    def execute_and_verify(self, sql_query: str) -> tuple[bool, Any, str]:
        """
        Execute a read-only SQL query and return `(ok, rows, error_message)`.
        """
        ok, _cols, rows, err = self.execute_query(sql_query)
        return ok, (rows if ok else None), err

    # ------------------------------------------------------------------
    # AST Repair Passes
    # ------------------------------------------------------------------

    @staticmethod
    def _contains_agg_or_window(node: exp.Expression) -> bool:
        if isinstance(node, (exp.AggFunc, exp.Window)):
            return True
        return any(isinstance(c, (exp.AggFunc, exp.Window)) for c in node.walk())

    @staticmethod
    def _split_conjuncts(condition: exp.Expression) -> list[exp.Expression]:
        if isinstance(condition, exp.And):
            return SandboxExecutionEngine._split_conjuncts(condition.this) + SandboxExecutionEngine._split_conjuncts(
                condition.expression
            )
        return [condition]

    @staticmethod
    def _combine_conjuncts(preds: list[exp.Expression]) -> exp.Expression:
        result = preds[0]
        for nxt in preds[1:]:
            result = exp.and_(result, nxt)
        return result

    def _get_scope_tables(self, select_node: exp.Select) -> dict[str, str]:
        """Return `{alias_or_table: canonical_table}` for direct `FROM` and `JOIN` tables."""
        mapping: dict[str, str] = {}
        from_clause = select_node.args.get("from_")
        if from_clause and isinstance(from_clause.this, exp.Table):
            t_name = from_clause.this.name.lower()
            t_alias = from_clause.this.alias.lower() if from_clause.this.alias else t_name
            mapping[t_alias] = t_name
            mapping[t_name] = t_name
        for j in select_node.args.get("joins") or []:
            if isinstance(j.this, exp.Table):
                t_name = j.this.name.lower()
                t_alias = j.this.alias.lower() if j.this.alias else t_name
                mapping[t_alias] = t_name
                mapping[t_name] = t_name
        return mapping

    def _inject_steiner_joins(self, select_node: exp.Select, needed_table: str) -> None:
        """
        Auto-inject missing foreign-key `JOIN` clauses connecting `select_node`'s existing
        `FROM` table to `needed_table` along the minimum NetworkX Steiner tree path.
        """
        scope_map = self._get_scope_tables(select_node)
        present_tables = list(dict.fromkeys(scope_map.values()))
        if not present_tables or needed_table in present_tables:
            return
        if needed_table not in self.schema_dict or present_tables[0] not in self.schema_dict:
            return

        # Map canonical table -> active alias in query (e.g. patients -> p)
        table_to_alias: dict[str, str] = {}
        from_clause = select_node.args.get("from_")
        if from_clause and isinstance(from_clause.this, exp.Table):
            t = from_clause.this.name.lower()
            table_to_alias[t] = from_clause.this.alias.lower() if from_clause.this.alias else t
        for j in select_node.args.get("joins") or []:
            if isinstance(j.this, exp.Table):
                t = j.this.name.lower()
                table_to_alias[t] = j.this.alias.lower() if j.this.alias else t

        edges = self.schema_graph.extract_join_edges([present_tables[0], needed_table])
        for edge in edges:
            right_t = edge["right_table"]
            if right_t in table_to_alias:
                continue
            cond_sql = edge["join_condition"]
            # Rewrite canonical table names in join condition to existing query aliases
            cond_expr = sqlglot.parse_one(cond_sql, read="duckdb")
            for col in cond_expr.find_all(exp.Column):
                c_tbl = col.table.lower() if col.table else ""
                if c_tbl in table_to_alias:
                    col.set("table", exp.to_identifier(table_to_alias[c_tbl]))
            select_node.join(right_t, on=cond_expr, copy=False)
            table_to_alias[right_t] = right_t

    def _repair_aggregate_in_where(self, select_node: exp.Select) -> bool:
        where_clause = select_node.args.get("where")
        if where_clause is None:
            return False
        conjuncts = self._split_conjuncts(where_clause.this)
        keep_where: list[exp.Expression] = []
        move_having: list[exp.Expression] = []
        for pred in conjuncts:
            if self._contains_agg_or_window(pred):
                move_having.append(pred)
            else:
                keep_where.append(pred)
        if not move_having:
            return False

        if keep_where:
            select_node.set("where", exp.Where(this=self._combine_conjuncts(keep_where)))
        else:
            select_node.set("where", None)

        existing_having = select_node.args.get("having")
        combined_having = self._combine_conjuncts(
            ([existing_having.this] if existing_having else []) + move_having
        )
        select_node.set("having", exp.Having(this=combined_having))
        self._repair_missing_group_by(select_node)
        return True

    def _repair_missing_group_by(self, select_node: exp.Select) -> bool:
        has_agg = any(
            self._contains_agg_or_window(proj) and not isinstance(proj.find(exp.Window), exp.Window)
            for proj in select_node.expressions
        ) or (select_node.args.get("having") is not None)
        if not has_agg:
            return False

        non_agg_exprs: list[exp.Expression] = []
        for proj in select_node.expressions:
            if self._contains_agg_or_window(proj):
                continue
            target_expr = proj.this if isinstance(proj, exp.Alias) else proj
            if isinstance(target_expr, exp.Star):
                continue
            non_agg_exprs.append(target_expr.copy())

        if not non_agg_exprs:
            return False

        existing_group = select_node.args.get("group")
        existing_sqls = (
            {g.sql(dialect="duckdb").lower() for g in existing_group.expressions}
            if existing_group
            else set()
        )
        added = False
        for expr_item in non_agg_exprs:
            key = expr_item.sql(dialect="duckdb").lower()
            if key not in existing_sqls:
                select_node.group_by(expr_item, copy=False)
                existing_sqls.add(key)
                added = True
        return added

    def _repair_misqualified_and_unjoined_columns(self, select_node: exp.Select) -> bool:
        changed = False
        cte_names = {
            cte.alias_or_name.lower()
            for cte in (select_node.root().find_all(exp.CTE) if select_node.root() else [])
        }
        output_aliases = {
            proj.alias.lower()
            for proj in select_node.expressions
            if isinstance(proj, exp.Alias) and proj.alias
        }

        # Collect direct columns in this SELECT (ignoring nested subqueries)
        direct_cols: list[exp.Column] = []

        def _collect(cur: exp.Expression) -> None:
            for ch in cur.iter_expressions():
                if isinstance(ch, exp.Select):
                    continue
                if isinstance(ch, exp.Column):
                    direct_cols.append(ch)
                _collect(ch)

        _collect(select_node)

        for col in direct_cols:
            if isinstance(col.this, exp.Star):
                continue
            c_name = col.name.lower()
            t_qual = col.table.lower() if col.table else None
            scope_map = self._get_scope_tables(select_node)
            in_scope_canonical = list(dict.fromkeys(scope_map.values()))

            # Reverse map: canonical_table -> preferred alias in query
            canon_to_alias: dict[str, str] = {}
            for al, can in scope_map.items():
                if can not in canon_to_alias or al != can:
                    canon_to_alias[can] = al

            if t_qual:
                if t_qual in cte_names:
                    continue
                resolved = scope_map.get(t_qual)
                if resolved and resolved in self.schema_dict:
                    if c_name in {c.lower() for c in self.schema_dict[resolved]}:
                        continue
                    # Column does NOT belong to `resolved`! Find joined table or catalog owner
                    joined_owners = [
                        t for t in in_scope_canonical
                        if t in self.schema_dict and c_name in {c.lower() for c in self.schema_dict[t]}
                    ]
                    if joined_owners:
                        col.set("table", exp.to_identifier(canon_to_alias[joined_owners[0]]))
                        changed = True
                    else:
                        owners = self._col_to_tables.get(c_name, [])
                        if len(owners) == 1:
                            owner_t = owners[0]
                            self._inject_steiner_joins(select_node, owner_t)
                            col.set("table", exp.to_identifier(owner_t))
                            changed = True
                else:
                    # `t_qual` is not in FROM/JOIN scope at all!
                    if t_qual in self.schema_dict and c_name in {c.lower() for c in self.schema_dict[t_qual]}:
                        self._inject_steiner_joins(select_node, t_qual)
                        changed = True
                    else:
                        joined_owners = [
                            t for t in in_scope_canonical
                            if t in self.schema_dict and c_name in {c.lower() for c in self.schema_dict[t]}
                        ]
                        if joined_owners:
                            col.set("table", exp.to_identifier(canon_to_alias[joined_owners[0]]))
                            changed = True
                        else:
                            owners = self._col_to_tables.get(c_name, [])
                            if len(owners) == 1:
                                owner_t = owners[0]
                                self._inject_steiner_joins(select_node, owner_t)
                                col.set("table", exp.to_identifier(owner_t))
                                changed = True
            else:
                # Unqualified column: check if it exists in any in-scope table
                if c_name in output_aliases:
                    continue
                if any(t in cte_names for t in in_scope_canonical):
                    continue
                in_scope_cols = {
                    c.lower()
                    for t in in_scope_canonical
                    if t in self.schema_dict
                    for c in self.schema_dict[t]
                }
                if in_scope_canonical and c_name not in in_scope_cols:
                    owners = self._col_to_tables.get(c_name, [])
                    if len(owners) == 1:
                        owner_t = owners[0]
                        self._inject_steiner_joins(select_node, owner_t)
                        col.set("table", exp.to_identifier(owner_t))
                        changed = True
        return changed

    def _repair_ambiguous_columns(self, select_node: exp.Select, error_msg: str) -> bool:
        match = re.search(r'Ambiguous reference to column name "([^"]+)"', error_msg, re.IGNORECASE)
        ambig_col = match.group(1).lower() if match else None

        scope_map = self._get_scope_tables(select_node)
        from_clause = select_node.args.get("from_")
        if not from_clause or not isinstance(from_clause.this, exp.Table):
            return False
        primary_table = from_clause.this.name.lower()
        primary_alias = from_clause.this.alias.lower() if from_clause.this.alias else primary_table

        changed = False
        for col in select_node.find_all(exp.Column):
            if col.table:
                continue
            c_name = col.name.lower()
            if ambig_col and c_name != ambig_col:
                continue
            # Check how many joined tables own `c_name`
            owning_in_scope = [
                t for t in dict.fromkeys(scope_map.values())
                if t in self.schema_dict and c_name in {c.lower() for c in self.schema_dict[t]}
            ]
            if len(owning_in_scope) > 1:
                chosen_t = primary_table if primary_table in owning_in_scope else owning_in_scope[0]
                chosen_alias = primary_alias if chosen_t == primary_table else chosen_t
                col.set("table", exp.to_identifier(chosen_alias))
                changed = True
        return changed

    def _repair_temporal_integer_comparisons(self, parsed: exp.Expression) -> bool:
        """
        Repair `temporal_col >= 2024` -> `EXTRACT(YEAR FROM temporal_col) >= 2024`.
        """
        changed = False
        cmp_types = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)
        for node in list(parsed.find_all(cmp_types)):
            left, right = node.this, node.expression
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and not right.is_string:
                c_name = left.name.lower()
                if c_name in TEMPORAL_COLUMNS:
                    try:
                        yr = int(right.this)
                    except ValueError:
                        continue
                    if 1900 <= yr <= 2100:
                        extract_expr = sqlglot.parse_one(
                            f"EXTRACT(YEAR FROM {left.sql(dialect='duckdb')})",
                            read="duckdb",
                        )
                        node.set("this", extract_expr)
                        changed = True
        return changed

    def repair_query(self, failed_sql: str, error_msg: str) -> str:
        """
        Apply AST-driven semantic repair passes grounded on DuckDB error diagnostics.
        """
        try:
            parsed = sqlglot.parse_one(failed_sql, read="duckdb")
        except Exception:
            return failed_sql

        err_lower = error_msg.lower()

        for select_node in parsed.find_all(exp.Select):
            if "where clause cannot contain aggregates" in err_lower or "aggregate" in err_lower:
                self._repair_aggregate_in_where(select_node)

            if (
                "does not have a column" in err_lower
                or "does not exist" in err_lower
                or "not found in from clause" in err_lower
                or "referenced table" in err_lower
                or "referenced column" in err_lower
            ):
                self._repair_misqualified_and_unjoined_columns(select_node)

            if "ambiguous" in err_lower:
                self._repair_ambiguous_columns(select_node, error_msg)

            if "group by" in err_lower:
                self._repair_missing_group_by(select_node)

        if "cannot mix values" in err_lower or "conversion error" in err_lower or "binder error" in err_lower:
            self._repair_temporal_integer_comparisons(parsed)

        return parsed.sql(dialect="duckdb")

    def execute_with_repair(self, sql_query: str, max_iters: int = 3) -> dict[str, Any]:
        """
        Execute `sql_query` in the read-only DuckDB sandbox and iteratively repair
        runtime semantic faults for up to `max_iters` rounds.
        """
        current_sql = sql_query
        history: list[dict[str, str]] = []

        ok, cols, rows, err = self.execute_query(current_sql)
        if ok or err.startswith("Security Violation:"):
            return {
                "ok": ok,
                "initial_sql": sql_query,
                "final_sql": current_sql,
                "columns": cols,
                "rows": rows,
                "error": err,
                "was_repaired": False,
                "iterations": 0,
                "repair_history": history,
            }

        for step in range(1, max_iters + 1):
            repaired_sql = self.repair_query(current_sql, err)
            history.append({"iteration": str(step), "failed_sql": current_sql, "error": err, "repaired_sql": repaired_sql})
            if repaired_sql.strip() == current_sql.strip():
                break
            current_sql = repaired_sql
            ok, cols, rows, err = self.execute_query(current_sql)
            if ok:
                return {
                    "ok": True,
                    "initial_sql": sql_query,
                    "final_sql": current_sql,
                    "columns": cols,
                    "rows": rows,
                    "error": "",
                    "was_repaired": True,
                    "iterations": step,
                    "repair_history": history,
                }

        return {
            "ok": False,
            "initial_sql": sql_query,
            "final_sql": current_sql,
            "columns": [],
            "rows": [],
            "error": err,
            "was_repaired": False,
            "iterations": len(history),
            "repair_history": history,
        }
