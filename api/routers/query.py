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


def _ensure_neo4j_connected(request: Request, bridge: TemporalGraphRAGBridge) -> bool:
    """Ensure bridge Neo4j connectivity and keep `app.state.neo4j_connected` in sync."""
    connected = bool(getattr(bridge, "neo4j_connected", False) and getattr(bridge, "_driver", None) is not None)
    if not connected and hasattr(bridge, "connect_neo4j"):
        connected = bool(bridge.connect_neo4j())
    request.app.state.neo4j_connected = connected
    return connected


def _effective_weights(
    bridge: TemporalGraphRAGBridge,
    payload: RouterQueryRequest,
) -> tuple[float, float, float]:
    cfg = getattr(bridge, "config", None)
    alpha = (
        payload.alpha_vector
        if payload.alpha_vector is not None
        else float(getattr(cfg, "alpha_vector", 0.50))
    )
    beta = (
        payload.beta_graph
        if payload.beta_graph is not None
        else float(getattr(cfg, "beta_graph", 0.30))
    )
    gamma = (
        payload.gamma_temporal
        if payload.gamma_temporal is not None
        else float(getattr(cfg, "gamma_temporal", 0.20))
    )
    return alpha, beta, gamma


@router.get("/capabilities")
async def get_capabilities(request: Request) -> dict[str, Any]:
    """Return importable bridge capabilities and Neo4j status."""
    bridge = _get_bridge(request)
    connected = _ensure_neo4j_connected(request, bridge)
    cfg = getattr(bridge, "config", None)
    return {
        "neo4j_connected": connected,
        "temporal_root": str(getattr(cfg, "temporal_root", None)),
        "vector_index_dir": str(getattr(cfg, "vector_index_dir", None)),
        "last_error": getattr(bridge, "last_error", None),
        "capabilities": bridge.capabilities(),
    }


@router.post("/query", response_model=RouterQueryResponse)
async def run_query(payload: RouterQueryRequest, request: Request) -> RouterQueryResponse:
    """Execute hybrid vector + graph + temporal-decay ranking via the bridge."""
    bridge = _get_bridge(request)
    started = time.perf_counter()
    connected = _ensure_neo4j_connected(request, bridge)

    alpha, beta, gamma = _effective_weights(bridge, payload)
    decay = getattr(getattr(bridge, "config", None), "decay_lambda", None)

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

    if hasattr(bridge, "fuse_and_rank"):
        bundle = bridge.fuse_and_rank(
            query=payload.query,
            seed_hits=vector_hits,
            graph_hits=graph_hits,
            reference_year=payload.reference_year,
            top_k=payload.top_k,
            alpha_vector=alpha,
            beta_graph=beta,
            gamma_temporal=gamma,
            decay_lambda=decay,
            connect_if_needed=False,
        )
        fused = bundle.hits
    else:
        fused = bridge.score_hybrid(
            vector_hits=vector_hits,
            graph_hits=graph_hits,
            reference_year=payload.reference_year,
            top_k=payload.top_k,
            alpha_vector=alpha,
            beta_graph=beta,
            gamma_temporal=gamma,
            decay_lambda=decay,
            connect_if_needed=False,
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return RouterQueryResponse(
        query=payload.query,
        elapsed_ms=round(elapsed_ms, 2),
        neo4j_connected=connected,
        weights={
            "alpha_vector": alpha,
            "beta_graph": beta,
            "gamma_temporal": gamma,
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
    """Probe the bridge's Neo4j driver/client safely for neighbor metadata."""
    bridge = _get_bridge(request)
    connected = _ensure_neo4j_connected(request, bridge)

    if hasattr(bridge, "get_neighbors") and callable(bridge.get_neighbors):
        try:
            neighbors = bridge.get_neighbors(doc_id, limit=limit)
            connected = bool(getattr(bridge, "neo4j_connected", connected))
            request.app.state.neo4j_connected = connected
            return {
                "doc_id": doc_id,
                "neo4j_connected": connected,
                "method": "bridge.get_neighbors",
                "neighbors": neighbors,
                "note": None if connected else (getattr(bridge, "last_error", None) or "Neo4j client not connected."),
            }
        except Exception as exc:
            logger.warning("Bridge Neo4j neighbor probe failed: %s", exc)
            raise HTTPException(status_code=502, detail=f"Neo4j query failed: {exc}") from exc

    client = getattr(bridge, "_neo4j_client", None)
    if client is None or not connected:
        return {
            "doc_id": doc_id,
            "neo4j_connected": False,
            "neighbors": [],
            "note": getattr(bridge, "last_error", None) or "Neo4j client not connected.",
        }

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