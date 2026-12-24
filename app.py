"""Streamlit dashboard upgrade for the merged papeer + temporal_graphrag project.

Preserves the existing Streamlit workspace ergonomics while adding a Temporal
GraphRAG tab that queries the FastAPI bridge (`/health`, `/api/v1/capabilities`,
`/api/v1/query`, `/api/v1/graph/neighbors`) or falls back to direct local
`retrieve_temporal_context` calls via `backend/rag_graph_temporal_hook.py`.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rag_graph_temporal_hook import (  # noqa: E402
    build_default_bridge,
    retrieve_temporal_context,
)
from backend.temporal_graphrag_bridge import RetrievalHit  # noqa: E402

DEFAULT_API_URL = os.getenv("PAPEER_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 8.0) -> dict[str, Any]:
    """Perform a lightweight JSON request to the local FastAPI backend."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _render_sidebar() -> dict[str, Any]:
    """Render sidebar controls for API routing, Neo4j status, and hybrid weights."""
    st.sidebar.header("Temporal GraphRAG Controls")
    api_url = st.sidebar.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")
    use_api = st.sidebar.toggle("Use FastAPI Backend", value=True)
    reference_year = st.sidebar.number_input("Reference Year", min_value=1900, max_value=2100, value=2026)
    top_k = st.sidebar.slider("Top-K Fused Hits", min_value=1, max_value=25, value=8)

    with st.sidebar.expander("Hybrid Score Weights", expanded=False):
        alpha_vector = st.slider("Vector (alpha)", 0.0, 1.0, 0.50, 0.05)
        beta_graph = st.slider("Graph (beta)", 0.0, 1.0, 0.30, 0.05)
        gamma_temporal = st.slider("Temporal Decay (gamma)", 0.0, 1.0, 0.20, 0.05)

    return {
        "api_url": api_url,
        "use_api": use_api,
        "reference_year": float(reference_year),
        "top_k": int(top_k),
        "alpha_vector": float(alpha_vector),
        "beta_graph": float(beta_graph),
        "gamma_temporal": float(gamma_temporal),
    }


def _render_health_panel(api_url: str, use_api: bool) -> None:
    """Display FastAPI health/capability diagnostics or local bridge fallback."""
    if use_api:
        try:
            health = _http_json("GET", f"{api_url}/health")
            col1, col2 = st.columns(2)
            col1.metric("API Status", health.get("status", "unknown"))
            col2.metric("Neo4j Connected", "Yes" if health.get("neo4j_connected") else "No")
            st.caption(f"Temporal Root: `{health.get('temporal_root', '')}`")
            st.json(health.get("capabilities", {}))
            return
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            st.warning(f"FastAPI unreachable ({exc}); showing local bridge capabilities.")

    bridge = build_default_bridge(PROJECT_ROOT)
    try:
        neo4j_ok = bridge.connect_neo4j()
        st.metric("Neo4j Connected (Local)", "Yes" if neo4j_ok else "No")
        st.json(bridge.capabilities())
    finally:
        bridge.close()


def _render_temporal_tab(cfg: dict[str, Any]) -> None:
    """Render the interactive Temporal GraphRAG query and Neo4j neighbor tab."""
    st.subheader("Temporal Hybrid GraphRAG Query & Evolution")
    _render_health_panel(cfg["api_url"], cfg["use_api"])

    st.divider()
    query = st.text_input(
        "Research Query",
        value="How has multimodal retrieval-augmented summarization evolved with temporal graphs?",
    )
    include_demo = st.checkbox("Include fallback/demo vector & graph seeds", value=True)

    if st.button("Run Hybrid Retrieval", type="primary"):
        payload = {
            "query": query,
            "top_k": cfg["top_k"],
            "reference_year": cfg["reference_year"],
            "include_vector_demo": include_demo,
            "alpha_vector": cfg["alpha_vector"],
            "beta_graph": cfg["beta_graph"],
            "gamma_temporal": cfg["gamma_temporal"],
        }

        hits: list[dict[str, Any]] = []
        if cfg["use_api"]:
            try:
                resp = _http_json("POST", f"{cfg['api_url']}/api/v1/query", payload=payload)
                st.success(f"Completed in {resp.get('elapsed_ms', 0)} ms via FastAPI router.")
                hits = resp.get("hits", [])
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                st.warning(f"API query failed ({exc}); running local hook fallback.")

        if not hits:
            seeds = (
                [
                    RetrievalHit(
                        doc_id="1706.03762",
                        content=f"Transformer context relevant to: {query}",
                        source="faiss_text",
                        score=0.82,
                        timestamp=2017.0,
                        metadata={"arxiv_id": "1706.03762"},
                    ),
                    RetrievalHit(
                        doc_id="2510.23642",
                        content=f"Recent temporal/multimodal RAG evidence for: {query}",
                        source="faiss_text",
                        score=0.77,
                        timestamp=2025.0,
                        metadata={"arxiv_id": "2510.23642"},
                    ),
                ]
                if include_demo
                else []
            )
            graph_seeds = (
                [
                    RetrievalHit(
                        doc_id="2510.23642",
                        content="Connected via CITES / EXTENDS temporal edges in Neo4j.",
                        source="neo4j",
                        score=0.90,
                        timestamp=2025.0,
                        metadata={"hop": 1},
                    )
                ]
                if include_demo
                else []
            )
            bundle = retrieve_temporal_context(
                query=query,
                seed_hits=seeds,
                graph_hits=graph_seeds,
                reference_year=cfg["reference_year"],
                top_k=cfg["top_k"],
            )
            hits = [
                {
                    "doc_id": h.doc_id,
                    "content": h.content,
                    "source": h.source,
                    "score": round(h.score, 4),
                    "timestamp": h.timestamp,
                    "metadata": h.metadata,
                }
                for h in bundle.hits
            ]

        if hits:
            st.dataframe(hits, use_container_width=True)
        else:
            st.info("No hits returned.")

    st.divider()
    st.subheader("Neo4j Citation / Neighbor Probe")
    doc_id = st.text_input("Paper / arXiv ID", value="2510.23642")
    if st.button("Inspect Neighbors"):
        if not cfg["use_api"]:
            st.info("Enable 'Use FastAPI Backend' to probe `/api/v1/graph/neighbors`.")
            return
        try:
            neighbor_resp = _http_json(
                "GET",
                f"{cfg['api_url']}/api/v1/graph/neighbors?doc_id={urllib.parse.quote(doc_id)}&limit=10",
            )
            st.json(neighbor_resp)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            st.error(f"Neighbor probe failed: {exc}")


def main() -> None:
    """Entrypoint for running the upgraded papeer Streamlit dashboard."""
    st.set_page_config(
        page_title="Papeer — Temporal Hybrid GraphRAG",
        layout="wide",
    )
    st.title("Papeer — Temporal Hybrid GraphRAG Workbench")
    st.caption(
        "Bridges your existing `graph_rag_2` workspace with `temporal_graphrag` retrieval, "
        "Neo4j temporal graphs, and FastAPI endpoints."
    )

    cfg = _render_sidebar()
    tab_temporal, tab_artifacts = st.tabs(["Temporal GraphRAG", "Workspace Artifacts"])

    with tab_temporal:
        _render_temporal_tab(cfg)

    with tab_artifacts:
        graph_img = PROJECT_ROOT / "graph.png"
        if graph_img.exists():
            st.image(str(graph_img), caption="Existing LangGraph Topology (`graph.png`)")
        docs_dir = PROJECT_ROOT / "documents"
        pdfs = sorted(p.name for p in docs_dir.glob("*.pdf")) if docs_dir.exists() else []
        st.write("**Documents in `documents/`:**", pdfs or "None")
        eval_file = PROJECT_ROOT / "eval_results.json"
        st.write("**Evaluation artifact present:**", eval_file.exists())


if __name__ == "__main__":
    main()