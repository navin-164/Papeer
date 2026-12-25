"""Integration hook connecting `backend/rag_graph.py` to `TemporalGraphRAGBridge`.

Provides an async-friendly helper that runs hybrid vector + Neo4j graph +
temporal-decay ranking through `TemporalGraphRAGBridge` and formats evidence
for prompts, citations, or Streamlit/FastAPI consumers, with safe fallbacks
when optional retrievers or Neo4j are unavailable.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.temporal_graphrag_bridge import (
    BridgeConfig,
    RetrievalHit,
    TemporalGraphRAGBridge,
)

from pathlib import Path
from dotenv import load_dotenv

def load_project_env(project_root: Path | None = None) -> None:
    root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    candidates = [root / ".env"]
    for env_path in candidates:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TemporalContextBundle:
    """Structured evidence payload returned to `rag_graph.py` or callers."""

    query: str
    neo4j_connected: bool
    capabilities: dict[str, bool]
    hits: list[RetrievalHit]
    formatted_context: str


def build_default_bridge(project_root: Path | None = None) -> TemporalGraphRAGBridge:
    """Construct a `TemporalGraphRAGBridge` using environment overrides if set."""
    load_project_env(project_root)
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    cfg = BridgeConfig.from_project_root(root)

    temporal_override = os.getenv("TEMPORAL_GRAPHRAG_ROOT", "").strip()
    if temporal_override:
        cfg.temporal_root = Path(temporal_override)

    index_override = os.getenv("VECTOR_INDEX_DIR", "").strip()
    if index_override:
        cfg.vector_index_dir = Path(index_override)

    cfg.neo4j_uri = os.getenv("NEO4J_URI", cfg.neo4j_uri)
    cfg.neo4j_user = os.getenv("NEO4J_USERNAME", os.getenv("NEO4J_USER", cfg.neo4j_user))
    cfg.neo4j_password = os.getenv("NEO4J_PASSWORD", cfg.neo4j_password)
    return TemporalGraphRAGBridge(cfg)


def _format_hits(hits: list[RetrievalHit], max_chars: int = 4000) -> str:
    """Render ranked `RetrievalHit` items into a compact, citation-ready block."""
    lines: list[str] = []
    used = 0
    for idx, hit in enumerate(hits, start=1):
        year_tag = f" ({int(hit.timestamp)})" if hit.timestamp is not None else ""
        entry = (
            f"[{idx}] {hit.doc_id}{year_tag} "
            f"[source={hit.source}, score={hit.score:.4f}]: {hit.content.strip()}"
        )
        if used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
    return "\n".join(lines) if lines else "No temporal GraphRAG evidence retrieved."


def retrieve_temporal_context(
    query: str,
    *,
    bridge: TemporalGraphRAGBridge | None = None,
    seed_hits: list[RetrievalHit] | None = None,
    graph_hits: list[RetrievalHit] | None = None,
    reference_year: float = 2026.0,
    top_k: int = 8,
    max_context_chars: int = 4000,
    connect_if_needed: bool = False,
) -> TemporalContextBundle:
    """Fuse vector/seed hits with Neo4j/temporal decay via `TemporalGraphRAGBridge`."""
    owns_bridge = bridge is None
    active_bridge = bridge or build_default_bridge()
    neo4j_ok = getattr(active_bridge, "_neo4j_client", None) is not None

    if connect_if_needed and not neo4j_ok:
        neo4j_ok = active_bridge.connect_neo4j()

    vector_candidates = list(seed_hits or [])
    graph_candidates = list(graph_hits or [])

    # Try calling an optional live retriever method if the bridge has been extended.
    live_retriever = getattr(active_bridge, "retrieve_hybrid", None)
    if callable(live_retriever) and not vector_candidates and not graph_candidates:
        try:
            raw_hits = live_retriever(query=query, top_k=top_k, reference_year=reference_year)
            if isinstance(raw_hits, list):
                vector_candidates = [
                    item for item in raw_hits if isinstance(item, RetrievalHit)
                ]
        except Exception as exc:
            logger.warning("Live bridge retrieval failed, falling back to fusion: %s", exc)

    try:
        fused = active_bridge.score_hybrid(
            vector_hits=vector_candidates,
            graph_hits=graph_candidates,
            reference_year=reference_year,
            top_k=top_k,
        )
        return TemporalContextBundle(
            query=query,
            neo4j_connected=neo4j_ok,
            capabilities=active_bridge.capabilities(),
            hits=fused,
            formatted_context=_format_hits(fused, max_chars=max_context_chars),
        )
    finally:
        if owns_bridge:
            active_bridge.close()


async def retrieve_temporal_context_async(
    query: str,
    **kwargs: Any,
) -> TemporalContextBundle:
    """Run `retrieve_temporal_context` in a worker thread for async FastAPI/LangGraph callers."""
    return await asyncio.to_thread(retrieve_temporal_context, query, **kwargs)