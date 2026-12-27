"""FastAPI request/response schemas for the merged papeer + temporal_graphrag API.

Provides Pydantic v2 models for hybrid temporal GraphRAG queries, evidence hits,
graph neighbor probes, and health/capability diagnostics so both `api/main.py`
and `api/routers/query.py` can share a single contract.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class HybridWeights(BaseModel):
    """Score fusion weights for vector, graph, and temporal-decay signals."""

    alpha_vector: float = Field(default=0.50, ge=0.0, le=1.0)
    beta_graph: float = Field(default=0.30, ge=0.0, le=1.0)
    gamma_temporal: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_non_zero_sum(self) -> HybridWeights:
        """Ensure at least one retrieval signal has positive weight."""
        if (self.alpha_vector + self.beta_graph + self.gamma_temporal) <= 0.0:
            raise ValueError(
                "At least one of alpha_vector, beta_graph, or gamma_temporal must be > 0."
            )
        return self


class EvidenceHit(BaseModel):
    """Normalized retrieval hit with provenance and optional temporal metadata."""

    doc_id: str = Field(
        ..., min_length=1, description="Paper ID, arXiv ID, or chunk identifier."
    )
    content: str = Field(..., description="Retrieved text, caption, or graph summary.")
    source: str = Field(
        ..., description="Originating retriever or store (e.g., qdrant_hf384, neo4j_paper, faiss_text)."
    )
    score: float = Field(..., description="Fused or raw retrieval score.")
    timestamp: float | None = Field(
        default=None, description="Publication year or Unix timestamp for decay weighting."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class HybridQueryRequest(BaseModel):
    """Request payload for querying the bridged temporal GraphRAG pipeline."""

    query: str = Field(..., min_length=1, description="Research question or topic.")
    top_k: int = Field(default=8, ge=1, le=50, description="Maximum fused hits to return.")
    reference_year: float = Field(
        default=2026.0,
        ge=1900.0,
        le=2100.0,
        description="Reference year used when computing exponential temporal decay.",
    )
    temporal_decay_lambda: float = Field(
        default=0.05,
        ge=0.0,
        le=5.0,
        description="Decay rate applied to paper age relative to reference_year.",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional active session/namespace ID used to scope Qdrant collections.",
    )
    rel_types: list[str] | None = Field(
        default=None,
        description="Optional Neo4j relationship type filter (e.g., ['CITES', 'EXTENDS']).",
    )
    include_vector_demo: bool = Field(
        default=False,
        description="Fallback to deterministic sample hits when no live retriever callback is wired.",
    )
    include_graph_demo: bool = Field(
        default=False,
        description="Allow synthetic graph seed candidates when Neo4j returns no matches.",
    )
    weights: HybridWeights | None = Field(
        default=None, description="Optional per-request score fusion weight overrides."
    )


class HybridQueryResponse(BaseModel):
    """Response payload for hybrid temporal GraphRAG query endpoints."""

    query: str
    elapsed_ms: float = Field(..., ge=0.0)
    neo4j_connected: bool
    weights: HybridWeights
    capabilities: dict[str, bool] = Field(default_factory=dict)
    hits: list[EvidenceHit] = Field(default_factory=list)
    retrieval_mode: str = Field(
        default="live",
        description="Execution path used: 'live', 'hybrid_fallback', or 'demo_seeds'.",
    )
    warnings: list[str] = Field(default_factory=list)


class GraphNeighborResponse(BaseModel):
    """Response payload for Neo4j citation/entity neighbor probes."""

    doc_id: str
    neo4j_connected: bool
    method: str | None = None
    neighbors: list[dict[str, Any]] | Any = Field(default_factory=list)
    note: str | None = None


class BridgeHealthResponse(BaseModel):
    """Response payload for `/health` and capability inspection routes."""

    status: str = "ok"
    neo4j_connected: bool
    temporal_root: str
    vector_index_dir: str
    capabilities: dict[str, bool] = Field(default_factory=dict)