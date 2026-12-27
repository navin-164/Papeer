"""Unified async FastAPI entrypoint for the merged papeer + temporal_graphrag project.

Exposes health checks, bridge capability diagnostics, and a query endpoint that
delegates to `TemporalGraphRAGBridge` and can be wired into `graph_rag_2/backend/rag_graph.py`.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.routers.query import router as query_router
from api.routers.sessions import router as sessions_router
from backend.temporal_graphrag_bridge import (
    BridgeConfig,
    RetrievalHit,
    TemporalGraphRAGBridge,
)
from backend.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    """Pydantic v2 request schema for hybrid temporal GraphRAG queries."""

    query: str = Field(..., min_length=1, description="Research question or topic.")
    top_k: int = Field(default=8, ge=1, le=50, description="Max fused hits to return.")
    reference_year: float = Field(
        default=2026.0,
        ge=1900.0,
        le=2100.0,
        description="Reference year for temporal decay weighting.",
    )
    include_vector_demo: bool = Field(
        default=False,
        description="Include sample normalized hits when no live index callback is attached.",
    )


class HitResponse(BaseModel):
    """Serialized retrieval hit."""

    doc_id: str
    content: str
    source: str
    score: float
    timestamp: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Response payload for `/query`."""

    query: str
    elapsed_ms: float
    neo4j_connected: bool
    capabilities: dict[str, bool]
    hits: list[HitResponse]


def _build_bridge_config() -> BridgeConfig:
    """Build `BridgeConfig` from environment variables with safe local defaults."""
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env", override=False)
    cfg = BridgeConfig.from_project_root(project_root)

    temporal_override = os.getenv("TEMPORAL_GRAPHRAG_ROOT", "").strip()
    if temporal_override:
        cfg.temporal_root = Path(temporal_override)

    index_override = os.getenv("VECTOR_INDEX_DIR", "").strip()
    if index_override:
        cfg.vector_index_dir = Path(index_override)

    cfg.neo4j_uri = os.getenv("NEO4J_URI", cfg.neo4j_uri)
    cfg.neo4j_user = os.getenv("NEO4J_USERNAME", os.getenv("NEO4J_USER", cfg.neo4j_user))
    cfg.neo4j_password = os.getenv("NEO4J_PASSWORD", cfg.neo4j_password)
    return cfg


def _build_vector_store_service() -> Any | None:
    """Safely initialize `VectorStoreService` so startup never fails if Qdrant env is absent."""
    try:
        return VectorStoreService()
    except Exception as exc:
        logger.warning("VectorStoreService unavailable at startup: %s", exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize `TemporalGraphRAGBridge` and vector store once per worker."""
    bridge = TemporalGraphRAGBridge(_build_bridge_config())
    neo4j_ok = bridge.connect_neo4j()
    vector_store = _build_vector_store_service()

    app.state.bridge = bridge
    app.state.neo4j_connected = neo4j_ok
    app.state.vector_store = vector_store
    if vector_store is not None:
        setattr(bridge, "vector_store", vector_store)

    logger.info(
        "FastAPI bridge initialized (neo4j_connected=%s, vector_store=%s, temporal_root=%s)",
        neo4j_ok,
        vector_store is not None,
        bridge.config.temporal_root,
    )
    try:
        yield
    finally:
        bridge.close()


app = FastAPI(
    title="Papeer Temporal Hybrid GraphRAG API",
    version="0.2.0",
    description="Async API bridging graph_rag_2 (papeer) with temporal_graphrag retrieval & KG modules.",
    lifespan=lifespan,
)

app.include_router(query_router)
app.include_router(sessions_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return service status, Neo4j connectivity, and importable bridge capabilities."""
    bridge: TemporalGraphRAGBridge | None = getattr(app.state, "bridge", None)
    if bridge is None:
        raise HTTPException(status_code=503, detail="Bridge not initialized.")
    caps = dict(bridge.capabilities())
    caps["vector_store"] = getattr(app.state, "vector_store", None) is not None
    return {
        "status": "ok",
        "neo4j_connected": bool(getattr(app.state, "neo4j_connected", False)),
        "temporal_root": str(bridge.config.temporal_root),
        "vector_index_dir": str(bridge.config.vector_index_dir),
        "capabilities": caps,
    }


@app.post("/query", response_model=QueryResponse)
async def query_graphrag(payload: QueryRequest) -> QueryResponse:
    """Run hybrid vector + graph + temporal scoring through `TemporalGraphRAGBridge`."""
    bridge: TemporalGraphRAGBridge | None = getattr(app.state, "bridge", None)
    if bridge is None:
        raise HTTPException(status_code=503, detail="Bridge not initialized.")

    started = time.perf_counter()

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

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return QueryResponse(
        query=payload.query,
        elapsed_ms=round(elapsed_ms, 2),
        neo4j_connected=bool(getattr(app.state, "neo4j_connected", False)),
        capabilities=bridge.capabilities(),
        hits=[
            HitResponse(
                doc_id=h.doc_id,
                content=h.content,
                source=h.source,
                score=round(h.score, 4),
                timestamp=h.timestamp,
                metadata=h.metadata,
            )
            for h in fused
        ],
    )