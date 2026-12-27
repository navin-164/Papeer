"""Self-contained Temporal Hybrid GraphRAG bridge inside `graph_rag_2`."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover
    GraphDatabase = None  # type: ignore[assignment]

try:
    from backend.graph_ingestion_hook import resolve_paper_target
except Exception:  # pragma: no cover
    resolve_paper_target = None  # type: ignore[assignment]


@dataclass
class RetrievalHit:
    doc_id: str
    content: str
    source: str
    score: float
    timestamp: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporalContextBundle:
    query: str
    hits: list[RetrievalHit]
    formatted_context: str
    neo4j_connected: bool
    elapsed_ms: float = 0.0


def load_graph_rag_env(project_root: Path | None = None) -> None:
    """Load `.env` from `graph_rag_2` without overriding explicit process vars."""
    root = project_root or Path(__file__).resolve().parents[1]
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)


@dataclass
class BridgeConfig:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    neo4j_uri: str = ""
    neo4j_username: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str | None = None
    alpha_vector: float = 0.50
    beta_graph: float = 0.30
    gamma_temporal: float = 0.20
    decay_lambda: float = 0.15
    temporal_decay_lambda: float | None = None
    temporal_root: Path | None = None
    vector_index_dir: Path | None = None

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        if self.temporal_decay_lambda is not None:
            self.decay_lambda = float(self.temporal_decay_lambda)
        else:
            self.temporal_decay_lambda = float(self.decay_lambda)
        if self.temporal_root is not None:
            self.temporal_root = Path(self.temporal_root).resolve()
        if self.vector_index_dir is not None:
            self.vector_index_dir = Path(self.vector_index_dir).resolve()

    @property
    def neo4j_user(self) -> str:
        return self.neo4j_username

    @neo4j_user.setter
    def neo4j_user(self, value: str) -> None:
        self.neo4j_username = value

    @classmethod
    def from_project_root(cls, project_root: Path | str | None = None) -> "BridgeConfig":
        root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
        load_graph_rag_env(root)

        def _float_env(name: str, default: float) -> float:
            raw = os.getenv(name)
            if raw is None or not raw.strip():
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        vector_dir_raw = (os.getenv("VECTOR_INDEX_DIR") or "").strip()
        temporal_root_raw = (os.getenv("TEMPORAL_GRAPHRAG_ROOT") or "").strip()

        if temporal_root_raw:
            temporal_root: Path | None = Path(temporal_root_raw).resolve()
        else:
            sibling = root.parent / "temporal_graphrag"
            temporal_root = sibling.resolve() if sibling.is_dir() else None

        if vector_dir_raw:
            vector_index_dir: Path | None = Path(vector_dir_raw).resolve()
        elif temporal_root is not None and (temporal_root / "vector_index").is_dir():
            vector_index_dir = (temporal_root / "vector_index").resolve()
        else:
            vector_index_dir = None

        decay = _float_env("BRIDGE_DECAY_LAMBDA", 0.15)

        return cls(
            project_root=root,
            neo4j_uri=(os.getenv("NEO4J_URI") or "").strip(),
            neo4j_username=(
                os.getenv("NEO4J_USERNAME")
                or os.getenv("NEO4J_USER")
                or "neo4j"
            ).strip(),
            neo4j_password=os.getenv("NEO4J_PASSWORD") or "",
            neo4j_database=(os.getenv("NEO4J_DATABASE") or "").strip() or None,
            alpha_vector=_float_env("BRIDGE_ALPHA_VECTOR", 0.50),
            beta_graph=_float_env("BRIDGE_BETA_GRAPH", 0.30),
            gamma_temporal=_float_env("BRIDGE_GAMMA_TEMPORAL", 0.20),
            decay_lambda=decay,
            temporal_decay_lambda=decay,
            temporal_root=temporal_root,
            vector_index_dir=vector_index_dir,
        )


class TemporalGraphRAGBridge:
    """Native Neo4j + temporal hybrid scorer for `graph_rag_2`."""

    def __init__(
        self,
        project_root: Path | BridgeConfig | None = None,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str | None = None,
        config: BridgeConfig | None = None,
    ) -> None:
        if isinstance(project_root, BridgeConfig) and config is None:
            config = project_root
            project_root = None

        self.config = config
        root = (
            (config.project_root if config else None)
            or project_root
            or Path(__file__).resolve().parents[1]
        )
        self.project_root = Path(root)
        load_graph_rag_env(self.project_root)

        self.uri = (
            uri
            or (config.neo4j_uri if config else None)
            or os.getenv("NEO4J_URI")
            or ""
        ).strip()
        self.username = (
            username
            or (config.neo4j_username if config else None)
            or os.getenv("NEO4J_USERNAME")
            or os.getenv("NEO4J_USER")
            or ""
        ).strip()
        self.password = (
            password
            if password is not None
            else (config.neo4j_password if config else None)
            or os.getenv("NEO4J_PASSWORD")
            or ""
        )
        self.database = (
            database
            or (config.neo4j_database if config else None)
            or os.getenv("NEO4J_DATABASE")
            or ""
        ).strip() or None

        self._driver: Any = None
        self.neo4j_connected: bool = False
        self.last_error: str | None = None

    def capabilities(self) -> dict[str, bool]:
        return {
            "neo4j_driver": GraphDatabase is not None,
            "neo4j_connected": self.neo4j_connected,
            "temporal_scorer": True,
            "hybrid_fusion": True,
            "neighbor_probe": True,
        }

    def connect_neo4j(self) -> bool:
        if GraphDatabase is None:
            self.last_error = "neo4j driver not installed"
            self.neo4j_connected = False
            return False
        if not self.uri or not self.username:
            self.last_error = "NEO4J_URI or NEO4J_USERNAME missing"
            self.neo4j_connected = False
            return False

        self.close()
        try:
            driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
            driver.verify_connectivity()
            self._driver = driver
            self.neo4j_connected = True
            self.last_error = None
            return True
        except Exception as exc:
            self._driver = None
            self.neo4j_connected = False
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None
        self.neo4j_connected = False

    def _query_neighbors_cypher(
        self,
        session: Any,
        where_clause: str,
        params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        cypher = f"""
        MATCH (n:Paper)-[r]-(m:Paper)
        WHERE {where_clause}
        RETURN type(r) AS rel_type,
               CASE
                 WHEN startNode(r) = n THEN 'outgoing'
                 ELSE 'incoming'
               END AS direction,
               labels(m) AS labels,
               coalesce(n.doc_id, n.arxiv_id, '') AS matched_doc_id,
               coalesce(n.title, '') AS matched_title,
               coalesce(m.doc_id, m.arxiv_id, m.id, elementId(m)) AS neighbor_id,
               coalesce(m.arxiv_id, '') AS arxiv_id,
               coalesce(m.title, m.name, '') AS title,
               coalesce(m.publication_date, '') AS publication_date,
               coalesce(m.year, m.publication_year, m.pub_year) AS year,
               coalesce(m.authors, []) AS authors
        ORDER BY year DESC, title ASC
        LIMIT $limit
        """
        return [dict(record) for record in session.run(cypher, **params)]

    def get_neighbors(
        self,
        doc_id: str,
        limit: int = 10,
        rel_types: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.neo4j_connected and not self.connect_neo4j():
            return []
        if self._driver is None:
            return []

        target = (doc_id or "").strip()
        if not target:
            return []

        rel_filter = ""
        base_params: dict[str, Any] = {"target": target, "limit": int(limit)}
        if rel_types:
            rel_filter = " AND type(r) IN $rel_types"
            base_params["rel_types"] = list(rel_types)

        session_kwargs = {"database": self.database} if self.database else {}
        with self._driver.session(**session_kwargs) as session:
            # Resolve to a single canonical Paper node first so partial titles
            # do not mix neighbors from multiple unrelated papers.
            resolved_doc_id: str | None = None
            if callable(resolve_paper_target):
                try:
                    resolved = resolve_paper_target(session, target)
                    if resolved and resolved.get("doc_id"):
                        resolved_doc_id = str(resolved["doc_id"]).strip()
                except Exception:
                    resolved_doc_id = None

            if resolved_doc_id:
                rows = self._query_neighbors_cypher(
                    session,
                    f"(n.doc_id = $resolved_doc_id OR n.arxiv_id = $resolved_doc_id OR n.id = $resolved_doc_id){rel_filter}",
                    {**base_params, "resolved_doc_id": resolved_doc_id},
                )
                if rows:
                    return rows

            # Stage 1: Exact ID match
            rows = self._query_neighbors_cypher(
                session,
                f"(n.doc_id = $target OR n.arxiv_id = $target OR n.id = $target){rel_filter}",
                base_params,
            )
            if rows:
                return rows

            # Stage 2: Exact case-insensitive title match
            rows = self._query_neighbors_cypher(
                session,
                f"toLower(coalesce(n.title, '')) = toLower($target){rel_filter}",
                base_params,
            )
            if rows:
                return rows

            # Stage 3: Partial/typed title match (only if >= 3 chars to avoid overly broad hits)
            if len(target) >= 3:
                return self._query_neighbors_cypher(
                    session,
                    f"toLower(coalesce(n.title, '')) CONTAINS toLower($target){rel_filter}",
                    base_params,
                )

            return []

    def fuse_and_rank(
        self,
        query: str,
        seed_hits: list[RetrievalHit] | None = None,
        graph_hits: list[RetrievalHit] | None = None,
        reference_year: float = 2026.0,
        top_k: int = 8,
        alpha_vector: float | None = None,
        beta_graph: float | None = None,
        gamma_temporal: float | None = None,
        decay_lambda: float | None = None,
        connect_if_needed: bool = True,
    ) -> TemporalContextBundle:
        t0 = time.perf_counter()
        if connect_if_needed and not self.neo4j_connected:
            self.connect_neo4j()

        alpha = (
            alpha_vector
            if alpha_vector is not None
            else (self.config.alpha_vector if self.config else 0.50)
        )
        beta = (
            beta_graph
            if beta_graph is not None
            else (self.config.beta_graph if self.config else 0.30)
        )
        gamma = (
            gamma_temporal
            if gamma_temporal is not None
            else (self.config.gamma_temporal if self.config else 0.20)
        )
        decay = (
            decay_lambda
            if decay_lambda is not None
            else (self.config.decay_lambda if self.config else 0.15)
        )

        seed_doc_ids: set[str] = set()
        graph_doc_ids: set[str] = set()

        merged: dict[str, dict[str, float | RetrievalHit]] = {}
        for hit in seed_hits or []:
            seed_doc_ids.add(hit.doc_id)
            entry = merged.setdefault(
                hit.doc_id, {"vec": 0.0, "graph": 0.0, "hit": hit}
            )
            entry["vec"] = max(float(entry["vec"]), float(hit.score))

        for hit in graph_hits or []:
            graph_doc_ids.add(hit.doc_id)
            entry = merged.setdefault(
                hit.doc_id, {"vec": 0.0, "graph": 0.0, "hit": hit}
            )
            entry["graph"] = max(float(entry["graph"]), float(hit.score))

        ranked: list[RetrievalHit] = []
        for entry in merged.values():
            base_hit: RetrievalHit = entry["hit"]  # type: ignore[assignment]
            vec_s = float(entry["vec"])
            graph_s = float(entry["graph"])
            if base_hit.timestamp is not None:
                age = max(0.0, float(reference_year) - float(base_hit.timestamp))
                temp_s = math.exp(-decay * age)
            else:
                temp_s = 0.5

            fused = alpha * vec_s + beta * graph_s + gamma * temp_s
            ranked.append(
                RetrievalHit(
                    doc_id=base_hit.doc_id,
                    content=base_hit.content,
                    source=base_hit.source,
                    score=fused,
                    timestamp=base_hit.timestamp,
                    metadata={
                        **(base_hit.metadata or {}),
                        "vec_score": vec_s,
                        "graph_score": graph_s,
                        "temporal_score": temp_s,
                        "graph_only": (
                            base_hit.doc_id in graph_doc_ids
                            and base_hit.doc_id not in seed_doc_ids
                        ),
                    },
                )
            )

        ranked.sort(key=lambda h: h.score, reverse=True)
        top_hits = ranked[: max(1, int(top_k))]

        formatted = "\n".join(
            f"[{i + 1}] ({h.doc_id}, source={h.source}, year={h.timestamp}, score={h.score:.4f}) {h.content}"
            for i, h in enumerate(top_hits)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TemporalContextBundle(
            query=query,
            hits=top_hits,
            formatted_context=formatted,
            neo4j_connected=self.neo4j_connected,
            elapsed_ms=elapsed_ms,
        )

    def score_hybrid(
        self,
        vector_hits: list[RetrievalHit] | None = None,
        graph_hits: list[RetrievalHit] | None = None,
        seed_hits: list[RetrievalHit] | None = None,
        query: str = "",
        reference_year: float = 2026.0,
        top_k: int = 8,
        alpha_vector: float | None = None,
        beta_graph: float | None = None,
        gamma_temporal: float | None = None,
        decay_lambda: float | None = None,
        connect_if_needed: bool = False,
        **_: Any,
    ) -> list[RetrievalHit]:
        combined_seeds = list(seed_hits or []) + list(vector_hits or [])
        bundle = self.fuse_and_rank(
            query=query,
            seed_hits=combined_seeds,
            graph_hits=graph_hits,
            reference_year=reference_year,
            top_k=top_k,
            alpha_vector=alpha_vector,
            beta_graph=beta_graph,
            gamma_temporal=gamma_temporal,
            decay_lambda=decay_lambda,
            connect_if_needed=connect_if_needed,
        )
        return bundle.hits