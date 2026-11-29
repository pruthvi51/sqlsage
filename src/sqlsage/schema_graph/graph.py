"""
NetworkX Relational Schema Graph, Steiner Tree Subgraph Extractor, and SGCF Prompt Renderer.
"""

from __future__ import annotations

import networkx as nx
from networkx.algorithms.approximation import steiner_tree

from sqlsage.schema_graph.catalog import (
    CARELAKE_DOMAIN_VALUES,
    CARELAKE_FOREIGN_KEYS,
    CARELAKE_TABLES,
    TableSpec,
    count_prompt_tokens,
)

SHARED_PROMPT_PREAMBLE = """-- ============================================================================
-- SQLSage Enterprise Clinical & Actuarial Text-to-SQL Specification (DuckDB)
-- ============================================================================
-- Dialect & Execution Rules:
-- 1. Target Engine: DuckDB ANSI/Analytical SQL (read-only SELECT / WITH queries only).
-- 2. Aggregation Safety: Every non-aggregated expression in SELECT must appear in GROUP BY.
-- 3. Division Safety: Guard denominators with NULLIF(expr, 0) and cast integer division via 100.0 * x / y.
-- 4. Temporal Formatting: Use ISO-8601 literals ('YYYY-MM-DD') and strftime(ts, '%Y-%m') for month buckets.
-- 5. Entity Grounding: Emit ONLY verified table and column identifiers from the schema catalog below.
--    Never invent uncatalogued flags (e.g. diabetes_flag); join diagnostic/vital tables on canonical codes.
-- 6. Window Functions: Support OVER (PARTITION BY ... ORDER BY ...) with SUM, RANK, ROW_NUMBER, and LAG.
--
-- Canonical Clinical & Revenue Cycle Codebook Reference:
"""


class SchemaGraph:
    """
    Weighted relational schema graph supporting exact/2-approx NetworkX Steiner tree
    subgraph pruning and Schema Graph Compression Format (SGCF) prompt rendering.
    """

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self.table_graph: nx.Graph = nx.Graph()
        self._table_specs: dict[str, TableSpec] = {}
        self._fk_by_pair: dict[frozenset[str], list[str]] = {}

    def add_table(
        self,
        table_name: str,
        columns: list[str],
        *,
        spec: TableSpec | None = None,
    ) -> None:
        t_clean = table_name.strip().lower()
        cols_clean = [c.strip() for c in columns]
        self.graph.add_node(t_clean, type="table", columns=cols_clean)
        self.table_graph.add_node(t_clean, columns=cols_clean)
        if spec is not None:
            self._table_specs[t_clean] = spec
        for col in cols_clean:
            node_id = f"{t_clean}.{col.lower()}"
            self.graph.add_node(node_id, type="column", table=t_clean, column=col.lower())
            self.graph.add_edge(t_clean, node_id, weight=1.0, relation="has_column")

    def add_foreign_key(
        self,
        from_table: str,
        to_table: str,
        join_condition: str,
        *,
        weight: float = 1.0,
    ) -> None:
        u = from_table.strip().lower()
        v = to_table.strip().lower()
        cond = join_condition
        if "=" not in cond and cond.isidentifier():
            cond = f"{u}.{cond} = {v}.{cond}"

        pair = frozenset({u, v})
        self._fk_by_pair.setdefault(pair, [])
        if cond not in self._fk_by_pair[pair]:
            self._fk_by_pair[pair].append(cond)

        if self.table_graph.has_edge(u, v):
            existing = self.table_graph[u][v]
            if weight < existing.get("weight", 2.0):
                existing["weight"] = weight
                existing["join_condition"] = cond
        else:
            self.table_graph.add_edge(u, v, weight=weight, join_condition=cond)

        self.graph.add_edge(u, v, weight=weight, join_condition=cond, relation="foreign_key")

    @property
    def tables(self) -> list[str]:
        return sorted(self.table_graph.nodes)

    def validate_tables(self, target_tables: list[str]) -> list[str]:
        cleaned = [t.strip().lower() for t in target_tables if t and t.strip()]
        if not cleaned:
            raise ValueError("At least one target table must be specified.")
        unknown = [t for t in cleaned if t not in self.table_graph]
        if unknown:
            raise ValueError(
                f"Unknown table(s) {unknown} not found in CareLake schema graph. "
                f"Valid tables: {', '.join(self.tables)}"
            )
        # Preserve unique order
        deduped: list[str] = []
        for t in cleaned:
            if t not in deduped:
                deduped.append(t)
        return deduped

    def extract_connecting_subgraph(self, target_tables: list[str]) -> list[str]:
        """
        Compute the minimum-weight Steiner tree connecting `target_tables` via
        `networkx.algorithms.approximation.steiner_tree`.
        """
        terminals = self.validate_tables(target_tables)
        if len(terminals) == 1:
            return terminals

        # Verify connectivity across terminals
        first = terminals[0]
        for other in terminals[1:]:
            if not nx.has_path(self.table_graph, first, other):
                raise ValueError(f"No relational foreign-key join path connects '{first}' and '{other}'.")

        tree = steiner_tree(self.table_graph, terminals, weight="weight")
        return sorted(tree.nodes)

    def extract_join_edges(self, target_tables: list[str]) -> list[dict[str, str]]:
        """
        Extract ordered foreign-key JOIN predicates spanning the Steiner tree over `target_tables`.
        """
        terminals = self.validate_tables(target_tables)
        if len(terminals) <= 1:
            return []

        tree = steiner_tree(self.table_graph, terminals, weight="weight")
        root = terminals[0]
        edges_out: list[dict[str, str]] = []
        for u, v in nx.bfs_edges(tree, source=root):
            edge_data = self.table_graph.get_edge_data(u, v) or {}
            cond = edge_data.get("join_condition", "")
            edges_out.append(
                {
                    "left_table": u,
                    "right_table": v,
                    "join_condition": cond,
                }
            )
        return edges_out

    def _render_domain_codebook(self) -> str:
        lines = [SHARED_PROMPT_PREAMBLE.rstrip()]
        for dv in CARELAKE_DOMAIN_VALUES:
            alias_preview = ", ".join(dv.aliases[:4])
            lines.append(
                f"--   * {dv.table}.{dv.column} = '{dv.canonical_value}' ({dv.label}; terms: {alias_preview})"
            )
        lines.append("-- ============================================================================")
        return "\n".join(lines)

    def _render_table_ddl(self, table_name: str) -> str:
        spec = self._table_specs.get(table_name)
        if spec is None:
            cols = self.table_graph.nodes[table_name].get("columns", [])
            col_lines = ",\n".join(f"    {c} VARCHAR" for c in cols)
            return f"CREATE TABLE {table_name} (\n{col_lines}\n);"

        lines = [
            f"-- Table: {spec.name} | Domain: {spec.domain}",
            f"-- Purpose: {spec.description}",
            f"CREATE TABLE {spec.name} (",
        ]
        for idx, col in enumerate(spec.columns):
            pk_tag = " PRIMARY KEY" if col.is_pk else ""
            samples = f" [examples: {', '.join(col.sample_values)}]" if col.sample_values else ""
            comma = "," if idx < len(spec.columns) - 1 else ""
            lines.append(f"    {col.name} {col.dtype}{pk_tag}{comma} -- {col.description}{samples}")
        lines.append(");")
        return "\n".join(lines)

    def render_full_ddl(self) -> str:
        """Render complete prompt context containing all catalog tables and FK constraints."""
        sections = [self._render_domain_codebook(), "-- Full Warehouse DDL Catalog:"]
        for t_name in self.tables:
            sections.append(self._render_table_ddl(t_name))

        fk_lines = ["-- Warehouse Foreign-Key Join Constraints:"]
        for u, v, data in sorted(self.table_graph.edges(data=True)):
            fk_lines.append(f"--   FOREIGN KEY JOIN: {data.get('join_condition', f'{u} <-> {v}')}")
        sections.append("\n".join(fk_lines))
        return "\n\n".join(sections)

    def render_pruned_sgcf(
        self,
        tables: list[str],
        value_hints: list[str] | None = None,
    ) -> str:
        """
        Render Schema Graph Compression Format (SGCF) prompt context restricted to
        the Steiner-pruned subgraph tables, verified FK join paths, and LSH value hints.
        """
        steiner_tables = self.extract_connecting_subgraph(tables)
        join_edges = self.extract_join_edges(steiner_tables)

        sections = [
            self._render_domain_codebook(),
            f"-- SGCF Pruned Steiner Subgraph ({len(steiner_tables)}/{len(self.tables)} tables active): {', '.join(steiner_tables)}",
        ]
        for t_name in steiner_tables:
            sections.append(self._render_table_ddl(t_name))

        if join_edges:
            j_lines = ["-- Verified Steiner Foreign-Key Join Path:"]
            for edge in join_edges:
                j_lines.append(
                    f"--   JOIN {edge['right_table']} ON {edge['join_condition']}"
                )
            sections.append("\n".join(j_lines))

        if value_hints:
            h_lines = ["-- MinHash LSH Grounded Predicate Hints:"]
            for hint in value_hints:
                h_lines.append(f"--   {hint}")
            sections.append("\n".join(h_lines))

        return "\n\n".join(sections)

    def measure_compression(
        self,
        terminal_tables: list[str],
        value_hints: list[str] | None = None,
    ) -> dict[str, int | float | list[str]]:
        """
        Measure exact token counts and prompt context reduction achieved by Steiner pruning.
        """
        steiner_tables = self.extract_connecting_subgraph(terminal_tables)
        full_ddl = self.render_full_ddl()
        pruned_sgcf = self.render_pruned_sgcf(steiner_tables, value_hints=value_hints)

        full_tokens = count_prompt_tokens(full_ddl)
        pruned_tokens = count_prompt_tokens(pruned_sgcf)
        saved = max(0, full_tokens - pruned_tokens)
        pct = round((saved / full_tokens) * 100.0, 1) if full_tokens > 0 else 0.0

        return {
            "terminal_tables": self.validate_tables(terminal_tables),
            "steiner_tables": steiner_tables,
            "full_tokens": full_tokens,
            "pruned_tokens": pruned_tokens,
            "tokens_saved": saved,
            "compression_pct": pct,
        }


def build_carelake_schema_graph() -> SchemaGraph:
    """Instantiate the canonical 24-table CareLake `SchemaGraph`."""
    sg = SchemaGraph()
    for tbl in CARELAKE_TABLES:
        sg.add_table(tbl.name, tbl.column_names, spec=tbl)
    for fk in CARELAKE_FOREIGN_KEYS:
        sg.add_foreign_key(
            fk.from_table,
            fk.to_table,
            fk.join_condition,
            weight=fk.weight,
        )
    return sg
