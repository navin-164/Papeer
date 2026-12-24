"""Bridge module integrating temporal_graphrag retrieval and graph modules into papeer/graph_rag_2.

This file provides a single, safe adapter layer for `backend/` in `graph_rag_2` so that
existing Streamlit/LangGraph callers can progressively use `temporal_graphrag`'s
Neo4j knowledge graph client, vector/graph/temporal retrievers, and hybrid scorer
without breaking when optional packages or a local Neo4j instance are unavailable.
"""

from __future__ import annotations

import inspect
import importlib
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RetrievalHit:
    """Normalized retrieval record returned by the hybrid bridge."""

    doc_id: str
    content: str
    source: str
    score: float
    timestamp: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BridgeConfig:
    """Runtime configuration for locating and loading temporal_graphrag."""

    temporal_root: Path
    vector_index_dir: Path
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    temporal_decay_lambda: float = 0.05
    alpha_vector: float = 0.50
    beta_graph: float = 0.30
    gamma_temporal: float = 0.20

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> BridgeConfig:
        """Infer default paths relative to graph_rag_2 (`E:\\...\\Project Phase 2\\graph_rag_2`)."""
        root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        sibling_temporal = root.parent / "temporal_graphrag"
        nested_temporal = root / "src" / "temporal_graphrag"

        temporal_root = sibling_temporal if sibling_temporal.exists() else nested_temporal
        vector_index_dir = (
            temporal_root / "vector_index"
            if (temporal_root / "vector_index").exists()
            else root / "vector_index"
        )
        return cls(
            temporal_root=temporal_root,
            vector_index_dir=vector_index_dir,
        )


class TemporalGraphRAGBridge:
    """Adapter exposing temporal_graphrag graph & hybrid retrieval to graph_rag_2."""

    def __init__(self, config: BridgeConfig | None = None) -> None:
        self.config = config or BridgeConfig.from_project_root()
        self._neo4j_client: Any = None
        self._hybrid_scorer: Any = None
        self._loaded_modules: dict[str, Any] = {}
        self._ensure_import_path()

    def _ensure_import_path(self) -> None:
        """Add temporal_graphrag `src/` (or repo root) to `sys.path` if present."""
        candidates = [
            self.config.temporal_root / "src",
            self.config.temporal_root,
        ]
        for path in candidates:
            if path.exists():
                path_str = str(path.resolve())
                if path_str not in sys.path:
                    sys.path.insert(0, path_str)

    def try_import(self, module_name: str) -> Any | None:
        """Safely import a temporal_graphrag submodule and cache the result."""
        if module_name in self._loaded_modules:
            return self._loaded_modules[module_name]
        try:
            module = importlib.import_module(module_name)
            self._loaded_modules[module_name] = module
            return module
        except Exception as exc:  # pragma: no cover - defensive fallback for Python 3.14
            logger.debug("Optional module '%s' unavailable: %s", module_name, exc)
            self._loaded_modules[module_name] = None
            return None

    def capabilities(self) -> dict[str, bool]:
        """Report which temporal_graphrag subsystems are importable in .venv-2."""
        targets = {
            "neo4j_client": "temporal_graphrag.knowledge_graph.neo4j_client",
            "graph_builder": "temporal_graphrag.knowledge_graph.graph_builder",
            "vector_retriever": "temporal_graphrag.retrieval.vector_retriever",
            "graph_retriever": "temporal_graphrag.retrieval.graph_retriever",
            "temporal_retriever": "temporal_graphrag.retrieval.temporal_retriever",
            "hybrid_scorer": "temporal_graphrag.retrieval.hybrid_scorer",
            "reranker": "temporal_graphrag.retrieval.reranker",
        }
        return {name: self.try_import(mod) is not None for name, mod in targets.items()}

    def connect_neo4j(self) -> bool:
        """Attempt to instantiate Neo4jClient if credentials and driver are available."""
        if not self.config.neo4j_password:
            logger.info("NEO4J_PASSWORD not set; skipping Neo4j connection.")
            return False

        mod = self.try_import("temporal_graphrag.knowledge_graph.neo4j_client")
        client_cls = getattr(mod, "Neo4jClient", None) if mod else None
        if client_cls is None:
            return False

        try:
            import inspect

            sig = inspect.signature(client_cls.__init__)
            params = sig.parameters

            if hasattr(client_cls, "from_env") and len(params) <= 1:
                self._neo4j_client = client_cls.from_env()
            elif "config" in params:
                self._neo4j_client = client_cls(config=self.config)
            else:
                kwargs: dict[str, Any] = {}
                if "uri" in params:
                    kwargs["uri"] = self.config.neo4j_uri
                if "username" in params:
                    kwargs["username"] = self.config.neo4j_user
                elif "user" in params:
                    kwargs["user"] = self.config.neo4j_user
                if "password" in params:
                    kwargs["password"] = self.config.neo4j_password
                self._neo4j_client = client_cls(**kwargs)

            return True
        except Exception as exc:
            logger.warning("Failed to initialize Neo4jClient: %s", exc)
            self._neo4j_client = None
            return False

    def close(self) -> None:
        """Close any active Neo4j client cleanly."""
        if self._neo4j_client is not None and hasattr(self._neo4j_client, "close"):
            try:
                self._neo4j_client.close()
            except Exception as exc:
                logger.debug("Error closing Neo4j client: %s", exc)
            finally:
                self._neo4j_client = None

    def score_hybrid(
        self,
        vector_hits: list[RetrievalHit],
        graph_hits: list[RetrievalHit] | None = None,
        reference_year: float = 2026.0,
        top_k: int = 8,
    ) -> list[RetrievalHit]:
        """Fuse vector, graph, and temporal-decay scores into a ranked list."""
        graph_hits = graph_hits or []
        merged: dict[str, RetrievalHit] = {}

        graph_map = {hit.doc_id: hit for hit in graph_hits}

        for hit in vector_hits:
            g_hit = graph_map.get(hit.doc_id)
            g_score = g_hit.score if g_hit else 0.0

            temporal_score = 1.0
            if hit.timestamp is not None:
                age = max(0.0, reference_year - hit.timestamp)
                temporal_score = math.exp(-self.config.temporal_decay_lambda * age)

            fused = (
                self.config.alpha_vector * hit.score
                + self.config.beta_graph * g_score
                + self.config.gamma_temporal * temporal_score
            )
            merged[hit.doc_id] = RetrievalHit(
                doc_id=hit.doc_id,
                content=hit.content,
                source=f"{hit.source}+graph+temporal" if g_hit else f"{hit.source}+temporal",
                score=fused,
                timestamp=hit.timestamp,
                metadata={
                    **hit.metadata,
                    "vector_score": hit.score,
                    "graph_score": g_score,
                    "temporal_score": temporal_score,
                },
            )

        for doc_id, g_hit in graph_map.items():
            if doc_id not in merged:
                merged[doc_id] = RetrievalHit(
                    doc_id=g_hit.doc_id,
                    content=g_hit.content,
                    source=f"{g_hit.source}+graph",
                    score=self.config.beta_graph * g_hit.score,
                    timestamp=g_hit.timestamp,
                    metadata={**g_hit.metadata, "graph_only": True},
                )

        ranked = sorted(merged.values(), key=lambda item: item.score, reverse=True)
        return ranked[:top_k]