"""Qdrant-backed vector store helpers for papeer session embeddings and hybrid search."""

from __future__ import annotations

import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2
QDRANT_CHECK_COMPATIBILITY = (
    os.getenv("QDRANT_CHECK_COMPATIBILITY", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)

_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# ── Singletons ────────────────────────────────────────────────────────────────

base_embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
    encode_kwargs={"normalize_embeddings": True},
)
embedding_file_store = LocalFileStore("./embedding_cache/")
embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model_name,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

qdrant_client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=120,
    check_compatibility=QDRANT_CHECK_COMPATIBILITY,
)


# ── Collection ───────────────────────────────────────────────────────────────

def get_collection_name(session_id: str) -> str:
    # New suffix keeps the old 1536-dimensional OpenAI collections untouched.
    # The new local embedding model produces 384-dimensional vectors.
    cleaned = session_id.strip().replace("-", "_")
    if cleaned.startswith("papeer_") and cleaned.endswith("_hf384"):
        return cleaned
    return f"papeer_{cleaned}_hf384"


def resolve_hf384_collection(
    session_id: str | None = None,
    *,
    create_if_missing: bool = True,
) -> str | None:
    """Resolve the best Qdrant collection name, preferring populated `*_hf384` collections."""
    existing: list[str] = []
    if hasattr(qdrant_client, "get_collections"):
        resp = qdrant_client.get_collections()
        existing = [c.name for c in getattr(resp, "collections", [])]

    if session_id:
        clean_sid = session_id.strip().replace("-", "_")
        candidates = [
            get_collection_name(clean_sid),
            f"{clean_sid}_hf384",
            clean_sid,
        ]
        for name in candidates:
            if name in existing:
                return name
        target = get_collection_name(clean_sid)
        if create_if_missing:
            qdrant_client.create_collection(
                collection_name=target,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
            return target

    hf384_collections = [name for name in existing if name.endswith("_hf384")]
    if hf384_collections:
        return hf384_collections[0]

    return existing[0] if existing else None


def get_vectorstore(session_id: str) -> QdrantVectorStore:
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


def _extract_arxiv_id(*candidates: Any) -> str:
    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            match = _ARXIV_ID_RE.search(cand)
            if match:
                return match.group(1)
    return ""


def _extract_year(meta: dict[str, Any], nested_meta: dict[str, Any]) -> float | None:
    for raw in (
        meta.get("year"),
        meta.get("publication_year"),
        nested_meta.get("year"),
        nested_meta.get("publication_year"),
        meta.get("creationdate"),
        meta.get("creationDate"),
        nested_meta.get("creationdate"),
        nested_meta.get("creationDate"),
    ):
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, str):
            match = _YEAR_RE.search(raw)
            if match:
                return float(match.group(1))
    return None


def _format_hit_dict(
    doc: Document,
    score: float,
    collection_name: str,
) -> dict[str, Any]:
    meta = dict(doc.metadata or {})
    nested_meta = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
    doc_id = str(
        meta.get("doc_id")
        or meta.get("arxiv_id")
        or meta.get("paper_id")
        or nested_meta.get("doc_id")
        or nested_meta.get("arxiv_id")
        or meta.get("source")
        or meta.get("title")
        or nested_meta.get("title")
        or "unknown_doc"
    ).strip()

    timestamp = _extract_year(meta, nested_meta)
    resolved_arxiv_id = (
        meta.get("arxiv_id")
        or nested_meta.get("arxiv_id")
        or _extract_arxiv_id(doc_id, meta.get("source"), meta.get("file_path"))
        or ""
    )

    source_tag = "qdrant_hf384" if collection_name.endswith("_hf384") else "qdrant"
    return {
        "doc_id": doc_id,
        "content": doc.page_content,
        "source": source_tag,
        "score": float(score),
        "timestamp": timestamp,
        "metadata": {
            **meta,
            "collection": collection_name,
            "arxiv_id": resolved_arxiv_id,
            "title": meta.get("title") or nested_meta.get("title") or "",
            "vec_score": float(score),
        },
    }


# ── Public API ───────────────────────────────────────────────────────────────

def add_paper(docs: list[Document], session_id: str) -> None:
    get_vectorstore(session_id).add_documents(docs)


def list_papers(session_id: str) -> list[str]:
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        return []
    seen: set[str] = set()
    titles: list[str] = []
    offset = None
    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            with_payload=True,
            limit=100,
            offset=offset,
        )
        for point in points:
            payload = point.payload or {}
            nested = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            title = payload.get("title") or nested.get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
        if offset is None:
            break
    return titles


def search(
    query: str,
    session_id: str | None = None,
    k: int = 4,
    *,
    top_k: int | None = None,
    as_dicts: bool = False,
) -> list[Document] | list[dict[str, Any]]:
    """Search Qdrant; returns LangChain `Document`s by default or router dicts when `as_dicts=True`."""
    limit = int(top_k if top_k is not None else k)
    collection_name = resolve_hf384_collection(session_id, create_if_missing=False)
    if not collection_name:
        return []

    store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    results = store.similarity_search_with_score(query, k=limit)
    if as_dicts:
        return [_format_hit_dict(doc, score, collection_name) for doc, score in results]
    return [doc for doc, _score in results]


class VectorStoreService:
    """Thin adapter exposing `search(query, top_k=..., session_id=...)` for `api/routers/query.py`."""

    def search(
        self,
        query: str,
        top_k: int = 10,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return search(query=query, session_id=session_id, top_k=top_k, as_dicts=True)  # type: ignore[return-value]