"""FastAPI router for hybrid temporal GraphRAG queries in the merged papeer project.

Provides modular endpoints for querying the bridge (`POST /api/v1/query`),
inspecting bridge capabilities (`GET /api/v1/capabilities`), and running a
lightweight Neo4j graph-neighborhood probe (`GET /api/v1/graph/neighbors`).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.temporal_graphrag_bridge import (
    RetrievalHit,
    TemporalGraphRAGBridge,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["temporal-graphrag"])

_ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")
_VISUAL_TRIGGER_RE = re.compile(
    r"\b(compare|comparison|lineage|evolution|trend|timeline|score|table|chart|figure|breakdown|vs)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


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
    session_id: str | None = Field(
        default=None,
        description="Optional active session/namespace ID for scoping vector search.",
    )
    rel_types: list[str] | None = Field(
        default=None,
        description="Optional Neo4j relationship type filter (e.g., ['CITES', 'EXTENDS']).",
    )
    include_vector_demo: bool = Field(
        default=False,
        description="Include sample normalized hits when no live index callback is attached.",
    )
    include_visuals: bool | None = Field(
        default=None,
        description="Optional override to force or suppress structured tables/figures.",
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


class ResponseTable(BaseModel):
    """Structured table payload attached to query responses."""

    id: str
    title: str
    columns: list[str]
    rows: list[list[Any]]
    caption: str | None = None


class ResponseFigure(BaseModel):
    """Structured chart/figure specification attached to query responses."""

    id: str
    kind: Literal["bar", "timeline", "score_breakdown"]
    title: str
    x_label: str
    y_label: str
    series: list[dict[str, Any]]
    caption: str | None = None


class RouterQueryResponse(BaseModel):
    """Response schema for `POST /api/v1/query`."""

    query: str
    elapsed_ms: float
    neo4j_connected: bool
    weights: dict[str, float]
    hits: list[RouterHit]
    tables: list[ResponseTable] = Field(default_factory=list)
    figures: list[ResponseFigure] = Field(default_factory=list)
    retrieval_mode: str = "live"
    warnings: list[str] = Field(default_factory=list)


def _needs_visuals(query: str, hits_count: int, override: bool | None = None) -> bool:
    """Decide whether structured tables/figures should be generated for a query."""
    if override is not None:
        return override
    if hits_count < 2:
        return False
    return bool(_VISUAL_TRIGGER_RE.search(query))


def _build_tables_and_figures(
    query: str,
    fused: list[RetrievalHit],
    include_visuals: bool | None = None,
) -> tuple[list[ResponseTable], list[ResponseFigure]]:
    """Build deterministic tables and figures from already-computed fused hits."""
    if not _needs_visuals(query, len(fused), include_visuals):
        return [], []

    table_rows: list[list[Any]] = []
    score_series: list[dict[str, Any]] = []
    timeline_series: list[dict[str, Any]] = []

    for hit in fused:
        meta = hit.metadata or {}
        year_val = int(hit.timestamp) if isinstance(hit.timestamp, (int, float)) else None
        vec_score = round(float(meta.get("vec_score", 0.0) or 0.0), 4)
        graph_score = round(float(meta.get("graph_score", 0.0) or 0.0), 4)
        temporal_score = round(float(meta.get("temporal_score", 0.0) or 0.0), 4)
        total_score = round(float(hit.score), 4)

        table_rows.append(
            [
                hit.doc_id,
                hit.source,
                year_val,
                total_score,
                vec_score,
                graph_score,
                temporal_score,
            ]
        )
        score_series.append(
            {
                "doc_id": hit.doc_id,
                "source": hit.source,
                "score": total_score,
                "vec_score": vec_score,
                "graph_score": graph_score,
                "temporal_score": temporal_score,
            }
        )
        if year_val is not None:
            timeline_series.append(
                {
                    "doc_id": hit.doc_id,
                    "year": year_val,
                    "source": hit.source,
                    "score": total_score,
                    "rel_type": meta.get("rel_type"),
                }
            )

    tables = [
        ResponseTable(
            id="retrieval_comparison",
            title="Hybrid Retrieval Comparison",
            columns=["doc_id", "source", "year", "score", "vec", "graph", "temporal"],
            rows=table_rows,
            caption="Fused vector, Neo4j graph, and temporal decay breakdown.",
        )
    ]

    figures: list[ResponseFigure] = [
        ResponseFigure(
            id="score_breakdown",
            kind="score_breakdown",
            title="Hybrid Score Breakdown",
            x_label="doc_id",
            y_label="score",
            series=score_series,
            caption="Per-hit hybrid scores and component contributions.",
        )
    ]
    if len(timeline_series) >= 2:
        timeline_series.sort(key=lambda item: item["year"])
        figures.append(
            ResponseFigure(
                id="publication_timeline",
                kind="timeline",
                title="Publication & Citation Timeline",
                x_label="year",
                y_label="score",
                series=timeline_series,
                caption="Retrieved papers ordered by publication year.",
            )
        )

    return tables, figures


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
    connected = bool(
        getattr(bridge, "neo4j_connected", False) and getattr(bridge, "_driver", None) is not None
    )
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


def _to_retrieval_hit(item: Any, default_source: str) -> RetrievalHit | None:
    if isinstance(item, RetrievalHit):
        return item
    if not isinstance(item, dict):
        return None
    doc_id = str(item.get("doc_id") or item.get("arxiv_id") or item.get("id") or "").strip()
    if not doc_id:
        return None
    ts_raw = item.get("timestamp", item.get("year"))
    timestamp: float | None = float(ts_raw) if isinstance(ts_raw, (int, float)) else None
    meta = dict(item.get("metadata") or {})
    if item.get("arxiv_id") and "arxiv_id" not in meta:
        meta["arxiv_id"] = item["arxiv_id"]
    return RetrievalHit(
        doc_id=doc_id,
        content=str(item.get("content") or item.get("text") or item.get("title") or ""),
        source=str(item.get("source") or default_source),
        score=float(item.get("score", 0.0)),
        timestamp=timestamp,
        metadata=meta,
    )


def _neo4j_seed_keys(hit: RetrievalHit) -> list[str]:
    """Derive clean Neo4j lookup keys from a vector hit (arXiv ID, cleaned title, or ID)."""
    meta = hit.metadata or {}
    keys: list[str] = []

    for candidate in (
        meta.get("arxiv_id"),
        hit.doc_id,
        meta.get("source"),
    ):
        if isinstance(candidate, str):
            match = _ARXIV_RE.search(candidate)
            if match and match.group(1) not in keys:
                keys.append(match.group(1))

    raw_title = str(meta.get("title") or "").strip()
    cleaned_title = re.sub(
        r"\s*[-–—|]\s*Wikipedia\s*$", "", raw_title, flags=re.IGNORECASE
    ).strip()
    if cleaned_title and cleaned_title not in keys:
        keys.append(cleaned_title)

    if not keys and hit.doc_id and not hit.doc_id.startswith(("http://", "https://")):
        keys.append(hit.doc_id.strip())

    return keys


def _query_search_terms(query: str, vector_hits: list[RetrievalHit]) -> list[str]:
    """Build title/keyword candidates from a non-ID query and top vector hits."""
    terms: list[str] = []
    q = query.strip()
    if q and not _ARXIV_RE.fullmatch(q):
        terms.append(q)

    for h in vector_hits[:3]:
        raw_title = str((h.metadata or {}).get("title") or "").strip()
        cleaned = re.sub(
            r"\s*[-–—|]\s*Wikipedia\s*$", "", raw_title, flags=re.IGNORECASE
        ).strip()
        if cleaned and cleaned not in terms:
            terms.append(cleaned)

    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9\-]{3,}", q.lower())
        if tok not in _STOPWORDS
    ]
    if len(tokens) >= 2:
        bigram = " ".join(tokens[:2])
        if bigram not in terms:
            terms.append(bigram)
    for tok in tokens[:3]:
        if tok not in terms:
            terms.append(tok)

    return terms


def _neo4j_title_seed_ids(
    bridge: TemporalGraphRAGBridge,
    query: str,
    vector_hits: list[RetrievalHit],
    warnings: list[str],
    limit: int = 3,
) -> list[str]:
    """Resolve matching Neo4j `Paper` IDs from a title or free-text query."""
    if not getattr(bridge, "neo4j_connected", False) or getattr(bridge, "_driver", None) is None:
        return []

    terms = _query_search_terms(query, vector_hits)
    if not terms:
        return []

    session_kwargs = {"database": bridge.database} if getattr(bridge, "database", None) else {}
    seed_ids: list[str] = []
    try:
        with bridge._driver.session(**session_kwargs) as session:
            for term in terms[:5]:
                records = session.run(
                    """
                    MATCH (p:Paper)
                    WHERE toLower(coalesce(p.title, '')) CONTAINS toLower($term)
                       OR toLower(coalesce(p.abstract, '')) CONTAINS toLower($term)
                    RETURN coalesce(p.arxiv_id, p.doc_id, '') AS key
                    LIMIT $limit
                    """,
                    term=term,
                    limit=limit,
                )
                for rec in records:
                    key = str(dict(rec).get("key") or "").strip()
                    if key and key not in seed_ids:
                        seed_ids.append(key)
                if len(seed_ids) >= limit:
                    break
    except Exception as exc:
        warnings.append(f"neo4j_title_seed_error: {exc}")
    return seed_ids


def _collect_live_hits(
    request: Request,
    bridge: TemporalGraphRAGBridge,
    payload: RouterQueryRequest,
    connected: bool,
    warnings: list[str],
) -> tuple[list[RetrievalHit], list[RetrievalHit], bool]:
    vector_hits: list[RetrievalHit] = []
    graph_hits: list[RetrievalHit] = []
    used_live = False

    retriever = getattr(request.app.state, "hybrid_retriever", None) or getattr(
        bridge, "search_hybrid", None
    )
    if callable(retriever):
        try:
            raw_hits = retriever(
                query=payload.query,
                top_k=max(payload.top_k * 2, 10),
                session_id=payload.session_id,
            )
            for item in raw_hits or []:
                hit = _to_retrieval_hit(item, default_source="qdrant_hf384")
                if hit is not None:
                    vector_hits.append(hit)
            used_live = bool(vector_hits)
        except TypeError:
            try:
                raw_hits = retriever(payload.query, top_k=max(payload.top_k * 2, 10))
                for item in raw_hits or []:
                    hit = _to_retrieval_hit(item, default_source="qdrant_hf384")
                    if hit is not None:
                        vector_hits.append(hit)
                used_live = bool(vector_hits)
            except Exception as exc:
                warnings.append(f"live_retriever_error: {exc}")
        except Exception as exc:
            warnings.append(f"live_retriever_error: {exc}")

    vector_store = getattr(request.app.state, "vector_store", None) or getattr(
        bridge, "vector_store", None
    )
    if not vector_hits and vector_store is not None:
        for method_name in ("search", "query", "similarity_search"):
            fn = getattr(vector_store, method_name, None)
            if not callable(fn):
                continue
            try:
                raw_hits = fn(
                    payload.query,
                    top_k=max(payload.top_k * 2, 10),
                    session_id=payload.session_id,
                )
                for item in raw_hits or []:
                    hit = _to_retrieval_hit(item, default_source="qdrant_hf384")
                    if hit is not None:
                        vector_hits.append(hit)
                used_live = used_live or bool(vector_hits)
                break
            except TypeError:
                continue
            except Exception as exc:
                warnings.append(f"vector_store_error: {exc}")
                break

    if not vector_hits and connected and getattr(bridge, "_driver", None) is not None:
        clean_q = payload.query.strip()
        session_kwargs = {"database": bridge.database} if getattr(bridge, "database", None) else {}
        try:
            with bridge._driver.session(**session_kwargs) as session:
                records = session.run(
                    """
                    MATCH (p:Paper)
                    WHERE p.doc_id = $q OR p.arxiv_id = $q
                       OR toLower(coalesce(p.title, '')) CONTAINS toLower($q)
                    RETURN coalesce(p.doc_id, p.arxiv_id, '') AS doc_id,
                           coalesce(p.arxiv_id, '') AS arxiv_id,
                           coalesce(p.title, '') AS title,
                           coalesce(p.abstract, '') AS abstract,
                           coalesce(p.year, p.publication_year) AS year
                    LIMIT 5
                    """,
                    q=clean_q,
                )
                for rec in records:
                    row = dict(rec)
                    doc_id = str(row.get("doc_id") or row.get("arxiv_id") or "").strip()
                    if not doc_id:
                        continue
                    yr = row.get("year")
                    ts = float(yr) if isinstance(yr, (int, float)) else None
                    vector_hits.append(
                        RetrievalHit(
                            doc_id=doc_id,
                            content=str(row.get("abstract") or row.get("title") or doc_id),
                            source="neo4j_paper",
                            score=0.65,
                            timestamp=ts,
                            metadata={
                                "arxiv_id": row.get("arxiv_id") or "",
                                "title": row.get("title") or "",
                                "matched_via": "neo4j_seed_fallback",
                            },
                        )
                    )
            if vector_hits:
                used_live = True
        except Exception as exc:
            warnings.append(f"neo4j_seed_fallback_error: {exc}")

    if connected and hasattr(bridge, "get_neighbors") and callable(bridge.get_neighbors):
        seed_keys: list[str] = []
        hit_for_key: dict[str, RetrievalHit] = {}
        for h in vector_hits[:3]:
            for key in _neo4j_seed_keys(h):
                if key not in hit_for_key:
                    hit_for_key[key] = h
                    seed_keys.append(key)

        query_match = _ARXIV_RE.search(payload.query.strip())
        if query_match:
            query_arxiv_id = query_match.group(1)
            if query_arxiv_id not in seed_keys:
                seed_keys.insert(0, query_arxiv_id)

        for seed_id in _neo4j_title_seed_ids(bridge, payload.query, vector_hits, warnings):
            if seed_id not in seed_keys:
                seed_keys.append(seed_id)

        seen_graph_ids: set[str] = set()
        rel_tuple = tuple(payload.rel_types) if payload.rel_types else None
        for seed_key in seed_keys:
            try:
                neighbors = bridge.get_neighbors(seed_key, limit=5, rel_types=rel_tuple)
            except TypeError:
                neighbors = bridge.get_neighbors(seed_key, limit=5)
            except Exception as exc:
                warnings.append(f"neighbor_lookup_error({seed_key}): {exc}")
                continue

            matched_vec_hit = hit_for_key.get(seed_key)
            if neighbors and matched_vec_hit is not None:
                neighbor_count = len(neighbors)
                matched_vec_hit.metadata = {
                    **(matched_vec_hit.metadata or {}),
                    "graph_seed_key": seed_key,
                    "graph_neighbors": neighbor_count,
                }
                graph_hits.append(
                    RetrievalHit(
                        doc_id=matched_vec_hit.doc_id,
                        content=matched_vec_hit.content,
                        source="neo4j_paper",
                        score=min(1.0, neighbor_count / 5.0),
                        timestamp=matched_vec_hit.timestamp,
                        metadata={"seed_key": seed_key, "neighbors": neighbor_count},
                    )
                )

            for nb in neighbors or []:
                nb_id = str(
                    nb.get("neighbor_id") or nb.get("doc_id") or nb.get("arxiv_id") or ""
                ).strip()
                if not nb_id or nb_id in seen_graph_ids:
                    continue
                seen_graph_ids.add(nb_id)
                pub_year = nb.get("year")
                ts = float(pub_year) if isinstance(pub_year, (int, float)) else None
                title = str(nb.get("title") or nb_id)
                graph_hits.append(
                    RetrievalHit(
                        doc_id=nb_id,
                        content=f"{title} ({nb.get('rel_type', 'RELATED')} from {seed_key})",
                        source="neo4j_paper",
                        score=0.75,
                        timestamp=ts,
                        metadata={
                            "arxiv_id": nb.get("arxiv_id") or "",
                            "publication_date": nb.get("publication_date") or "",
                            "authors": nb.get("authors") or [],
                            "rel_type": nb.get("rel_type"),
                            "direction": nb.get("direction"),
                            "seed_key": seed_key,
                        },
                    )
                )
        if graph_hits:
            used_live = True

    return vector_hits, graph_hits, used_live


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
    warnings: list[str] = []

    alpha, beta, gamma = _effective_weights(bridge, payload)
    decay = getattr(getattr(bridge, "config", None), "decay_lambda", None)

    vector_hits, graph_hits, used_live = _collect_live_hits(
        request=request,
        bridge=bridge,
        payload=payload,
        connected=connected,
        warnings=warnings,
    )

    retrieval_mode = "live" if used_live else "empty"
    if not vector_hits and not graph_hits:
        if payload.include_vector_demo:
            vector_hits = [
                RetrievalHit(
                    doc_id="1706.03762",
                    content=f"Transformer context relevant to: {payload.query}",
                    source="faiss_text",
                    score=0.82,
                    timestamp=2017.0,
                    metadata={"arxiv_id": "1706.03762", "demo": True},
                ),
                RetrievalHit(
                    doc_id="2510.23642",
                    content=f"Recent temporal/multimodal RAG evidence for: {payload.query}",
                    source="faiss_text",
                    score=0.77,
                    timestamp=2025.0,
                    metadata={"arxiv_id": "2510.23642", "demo": True},
                ),
            ]
            graph_hits = [
                RetrievalHit(
                    doc_id="2510.23642",
                    content="Connected via CITES / EXTENDS temporal edges in Neo4j.",
                    source="neo4j",
                    score=0.90,
                    timestamp=2025.0,
                    metadata={"hop": 1, "demo": True},
                )
            ]
            retrieval_mode = "demo_seeds"
            warnings.append("Using fallback demo seeds because no live retriever hits were returned.")
        else:
            warnings.append(
                "No live vector or graph hits returned; wire a retriever/vector_store or enable include_vector_demo."
            )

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

    tables, figures = _build_tables_and_figures(
        query=payload.query,
        fused=fused,
        include_visuals=payload.include_visuals,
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
        tables=tables,
        figures=figures,
        retrieval_mode=retrieval_mode,
        warnings=warnings,
    )


@router.get("/graph/neighbors")
async def graph_neighbors(
    request: Request,
    doc_id: str = Query(..., min_length=1, description="Paper or arXiv ID."),
    limit: int = Query(default=10, ge=1, le=100),
    rel_types: list[str] | None = Query(default=None, description="Optional edge types."),
) -> dict[str, Any]:
    """Probe the bridge's Neo4j driver/client safely for neighbor metadata."""
    bridge = _get_bridge(request)
    connected = _ensure_neo4j_connected(request, bridge)

    if hasattr(bridge, "get_neighbors") and callable(bridge.get_neighbors):
        try:
            rel_tuple = tuple(rel_types) if rel_types else None
            try:
                neighbors = bridge.get_neighbors(doc_id, limit=limit, rel_types=rel_tuple)
            except TypeError:
                neighbors = bridge.get_neighbors(doc_id, limit=limit)
            connected = bool(getattr(bridge, "neo4j_connected", connected))
            request.app.state.neo4j_connected = connected
            return {
                "doc_id": doc_id,
                "neo4j_connected": connected,
                "method": "bridge.get_neighbors",
                "neighbors": neighbors,
                "note": None
                if connected
                else (getattr(bridge, "last_error", None) or "Neo4j client not connected."),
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