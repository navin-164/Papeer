"""Safe integration adapter for wiring temporal GraphRAG into `backend/rag_graph.py`.

Exposes `augment_rag_state` so your existing LangGraph workflow can inject
fused vector + Neo4j + temporal-decay evidence into the state dictionary
without mutating existing node names or checkpoint schemas.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.rag_graph_temporal_hook import (
    TemporalContextBundle,
    retrieve_temporal_context,
)
from backend.temporal_graphrag_bridge import RetrievalHit, TemporalGraphRAGBridge

logger = logging.getLogger(__name__)


def augment_rag_state(
    state: dict[str, Any],
    *,
    bridge: TemporalGraphRAGBridge | None = None,
    reference_year: float = 2026.0,
    top_k: int = 8,
    max_context_chars: int = 4000,
) -> dict[str, Any]:
    """Attach fused temporal GraphRAG evidence to a LangGraph state mapping.

    Reads `question` or `query` from `state`, optionally converts existing
    `documents` / `retrieved_docs` entries into `RetrievalHit` seeds, and
    returns a shallow state update dict containing `temporal_context` and
    `temporal_hits`.
    """
    query = str(state.get("question") or state.get("query") or "").strip()
    if not query:
        return {
            "temporal_context": "",
            "temporal_hits": [],
            "temporal_neo4j_connected": False,
        }

    seed_hits: list[RetrievalHit] = []
    raw_docs = state.get("documents") or state.get("retrieved_docs") or []
    if isinstance(raw_docs, list):
        for idx, doc in enumerate(raw_docs):
            if isinstance(doc, RetrievalHit):
                seed_hits.append(doc)
            elif isinstance(doc, dict):
                meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
                content = str(doc.get("page_content") or doc.get("content") or "")
                doc_id = str(meta.get("doc_id") or meta.get("source") or f"rag_doc_{idx}")
                score = float(meta.get("score", 0.5))
                ts = meta.get("year") or meta.get("timestamp")
                seed_hits.append(
                    RetrievalHit(
                        doc_id=doc_id,
                        content=content,
                        source="papeer_rag",
                        score=score,
                        timestamp=float(ts) if isinstance(ts, (int, float)) else None,
                        metadata=meta,
                    )
                )
            else:
                content = getattr(doc, "page_content", None) or getattr(doc, "content", None)
                if content is not None:
                    meta = getattr(doc, "metadata", {}) or {}
                    doc_id = str(meta.get("doc_id") or meta.get("source") or f"rag_doc_{idx}")
                    seed_hits.append(
                        RetrievalHit(
                            doc_id=doc_id,
                            content=str(content),
                            source="papeer_rag",
                            score=float(meta.get("score", 0.5)),
                            metadata=dict(meta) if isinstance(meta, dict) else {},
                        )
                    )

    try:
        bundle: TemporalContextBundle = retrieve_temporal_context(
            query=query,
            bridge=bridge,
            seed_hits=seed_hits,
            reference_year=reference_year,
            top_k=top_k,
            max_context_chars=max_context_chars,
        )
        return {
            "temporal_context": bundle.formatted_context,
            "temporal_hits": [
                {
                    "doc_id": h.doc_id,
                    "content": h.content,
                    "source": h.source,
                    "score": h.score,
                    "timestamp": h.timestamp,
                    "metadata": h.metadata,
                }
                for h in bundle.hits
            ],
            "temporal_neo4j_connected": bundle.neo4j_connected,
            "temporal_capabilities": bundle.capabilities,
        }
    except Exception as exc:
        logger.warning("augment_rag_state fallback triggered: %s", exc)
        return {
            "temporal_context": "",
            "temporal_hits": [],
            "temporal_neo4j_connected": False,
        }