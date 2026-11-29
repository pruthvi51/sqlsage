"""
SQLSage Interactive Neuro-Symbolic NL-to-SQL Workbench (Streamlit).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from sqlsage.agent.pipeline import SQLSagePipeline

st.set_page_config(page_title="SQLSage NL-to-SQL Workbench", layout="wide")


@st.cache_resource
def _get_pipeline() -> SQLSagePipeline:
    return SQLSagePipeline(use_llm=False)


def _load_qa_dataset() -> list[dict]:
    for p in (
        Path("data/carelake_qa_dataset.json"),
        Path(__file__).resolve().parent.parent / "data" / "carelake_qa_dataset.json",
    ):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return []


pipeline = _get_pipeline()
qa_items = _load_qa_dataset()

st.title("SQLSage — Neuro-Symbolic Enterprise NL-to-SQL Workbench")
st.caption(
    "4-Stage Pipeline: MinHash LSH Value Grounding → NetworkX Steiner Tree Compression → "
    "SQLGlot AST Grammar Masking → Read-Only DuckDB Execution & Iterative Repair"
)

tab_query, tab_dataset = st.tabs(["Interactive Translator", f"CareLake-QA Explorer ({len(qa_items)} Queries)"])

with tab_query:
    presets = [
        "Calculate the average length of stay in hours for emergency admissions.",
        "What is the total medical claim cost for inpatient encounters?",
        "Count the number of patients diagnosed with type 2 diabetes.",
        "Calculate total claim costs grouped by encounter class.",
        "Calculate ratio of total paid to total billed across claims by patient gender.",
    ]
    selected = st.selectbox("Sample Clinical Questions", presets)
    user_q = st.text_input("Or enter a custom clinical question:", value=selected)

    if st.button("Translate & Execute", type="primary"):
        res = pipeline.translate(user_q)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Steiner Tables", len(res.steiner_tables))
        c2.metric("Prompt Compression", f"-{res.compression_stats.get('compression_pct', 0.0)}%")
        c3.metric("AST Hallucinations", len(res.hallucinations))
        c4.metric("Sandbox Status", "VERIFIED" if res.ok else "FAILED")

        st.subheader("Generated DuckDB SQL")
        st.code(res.sql, language="sql")

        st.caption(
            f"Steiner Subgraph: {res.steiner_tables} | "
            f"Tokens: {res.compression_stats.get('full_tokens', 0)} → {res.compression_stats.get('pruned_tokens', 0)} | "
            f"Repaired: {res.repaired} ({res.repair_iterations} iters)"
        )

        if res.ok:
            df = pd.DataFrame(res.rows, columns=res.columns or None)
            st.subheader("Execution Results")
            st.dataframe(df, use_container_width=True)
        else:
            st.error(res.error)

with tab_dataset:
    if qa_items:
        tier = st.selectbox("Filter Complexity", ["ALL", "EASY", "MEDIUM", "HARD"])
        filtered = [q for q in qa_items if tier == "ALL" or q.get("complexity") == tier]
        st.dataframe(pd.DataFrame(filtered), use_container_width=True)
    else:
        st.warning("CareLake-QA dataset not found.")
