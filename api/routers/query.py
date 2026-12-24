"""FastAPI router for hybrid temporal GraphRAG queries in the merged papeer project.

Provides modular endpoints for querying the bridge (`POST /api/v1/query`),
inspecting bridge capabilities (`GET /api/v1/capabilities`), and running a
lightweight Neo4j graph-neighborhood probe (`GET /api/v1/graph/neighbors`).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.temporal_graphrag_bridge import (
    RetrievalHit,
    TemporalGraphRAGBridge,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["temporal-graphrag"])


class RouterQueryRequest(BaseModel):
    """Pydantic v2 request payload for router-level hybrid GraphRAG queries."""

    query: str = Field(..., min_length=1, description="Research question or topic.")
    top_k: int = Field(default=8, ge=1, le=50, description="Max fused hits to return.")
    reference_year: float = Field(
        default=2026.0,
        ge=1900.0,
        le=2100.0,
        description="Reference year for temporal decay weighting.",
    )
    include_vector_demo: bool = Field(
        default=True,
        description="Include sample normalized hits when no live index callback is attached.",
    )
    alpha_vector: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional override for vector weight."
    )
    beta_graph: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional override for graph weight."
    )
    gamma_temporal: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Optional override for temporal weight."
    )


class RouterHit(BaseModel):
    """Serialized hit returned by the query router."""

    doc_id: str
    content: str
    source: str
    score: float
    timestamp: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouterQueryResponse(BaseModel):
    """Response schema for `POST /api/v1/query`."""

    query: str
    elapsed_ms: float
    neo4j_connected: bool
    weights: dict[str, float]
    hits: list[RouterHit]


def _get_bridge(request: Request) -> TemporalGraphRAGBridge:
    """Retrieve the initialized `TemporalGraphRAGBridge` from `app.state`."""
    bridge: TemporalGraphRAGBridge | None = getattr(request.app.state, "bridge", None)
    if bridge is None:
        raise HTTPException(
            status_code=503,
            detail="TemporalGraphRAGBridge is not initialized on app.state.",
        )
    return bridge


@router.get("/capabilities")
async def get_capabilities(request: Request) -> dict[str, Any]:
    """Return importable `temporal_graphrag` capabilities and Neo4j status."""
    bridge = _get_bridge(request)
    return {
        "neo4j_connected": bool(getattr(request.app.state, "neo4j_connected", False)),
        "temporal_root": str(bridge.config.temporal_root),
        "vector_index_dir": str(bridge.config.vector_index_dir),
        "capabilities": bridge.capabilities(),
    }


@router.post("/query", response_model=RouterQueryResponse)
async def run_query(payload: RouterQueryRequest, request: Request) -> RouterQueryResponse:
    """Execute hybrid vector + graph + temporal-decay ranking via the bridge."""
    bridge = _get_bridge(request)
    started = time.perf_counter()

    # Temporarily apply per-request weight overrides if supplied.
    prev_weights = (
        bridge.config.alpha_vector,
        bridge.config.beta_graph,
        bridge.config.gamma_temporal,
    )
    if payload.alpha_vector is not None:
        bridge.config.alpha_vector = payload.alpha_vector
    if payload.beta_graph is not None:
        bridge.config.beta_graph = payload.beta_graph
    if payload.gamma_temporal is not None:
        bridge.config.gamma_temporal = payload.gamma_temporal

    try:
        vector_hits: list[RetrievalHit] = []
        graph_hits: list[RetrievalHit] = []

        if payload.include_vector_demo:
            vector_hits = [
                RetrievalHit(
                    doc_id="1706.03762",
                    content=f"Transformer context relevant to: {payload.query}",
                    source="faiss_text",
                    score=0.82,
                    timestamp=2017.0,
                    metadata={"arxiv_id": "1706.03762"},
                ),
                RetrievalHit(
                    doc_id="2510.23642",
                    content=f"Recent temporal/multimodal RAG evidence for: {payload.query}",
                    source="faiss_text",
                    score=0.77,
                    timestamp=2025.0,
                    metadata={"arxiv_id": "2510.23642"},
                ),
            ]
            graph_hits = [
                RetrievalHit(
                    doc_id="2510.23642",
                    content="Connected via CITES / EXTENDS temporal edges in Neo4j.",
                    source="neo4j",
                    score=0.90,
                    timestamp=2025.0,
                    metadata={"hop": 1},
                )
            ]

        fused = bridge.score_hybrid(
            vector_hits=vector_hits,
            graph_hits=graph_hits,
            reference_year=payload.reference_year,
            top_k=payload.top_k,
        )
    finally:
        (
            bridge.config.alpha_vector,
            bridge.config.beta_graph,
            bridge.config.gamma_temporal,
        ) = prev_weights

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return RouterQueryResponse(
        query=payload.query,
        elapsed_ms=round(elapsed_ms, 2),
        neo4j_connected=bool(getattr(request.app.state, "neo4j_connected", False)),
        weights={
            "alpha_vector": prev_weights[0] if payload.alpha_vector is None else payload.alpha_vector,
            "beta_graph": prev_weights[1] if payload.beta_graph is None else payload.beta_graph,
            "gamma_temporal": (
                prev_weights[2] if payload.gamma_temporal is None else payload.gamma_temporal
            ),
        },
        hits=[
            RouterHit(
                doc_id=hit.doc_id,
                content=hit.content,
                source=hit.source,
                score=round(hit.score, 4),
                timestamp=hit.timestamp,
                metadata=hit.metadata,
            )
            for hit in fused
        ],
    )


@router.get("/graph/neighbors")
async def graph_neighbors(
    request: Request,
    doc_id: str = Query(..., min_length=1, description="Paper or arXiv ID."),
    limit: int = Query(default=10, ge=1, le=100),
) -> dict[str, Any]:
    """Probe the attached Neo4j client safely for neighbor metadata if supported."""
    bridge = _get_bridge(request)
    client = getattr(bridge, "_neo4j_client", None)
    if client is None:
        return {
            "doc_id": doc_id,
            "neo4j_connected": False,
            "neighbors": [],
            "note": "Neo4j client not connected.",
        }

    # Try common helper method names before falling back to a status-only response.
    for method_name in ("get_neighbors", "get_citations", "query_neighbors"):
        method = getattr(client, method_name, None)
        if callable(method):
            try:
                result = method(doc_id, limit=limit)
                return {
                    "doc_id": doc_id,
                    "neo4j_connected": True,
                    "method": method_name,
                    "neighbors": result,
                }
            except Exception as exc:
                logger.warning("Neo4j neighbor probe '%s' failed: %s", method_name, exc)
                raise HTTPException(status_code=502, detail=f"Neo4j query failed: {exc}") from exc

    return {
        "doc_id": doc_id,
        "neo4j_connected": True,
        "neighbors": [],
        "note": "Neo4jClient connected, but no neighbor helper method was exposed.",
    }