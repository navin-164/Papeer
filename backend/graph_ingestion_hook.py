"""Title-aware Neo4j lookup and non-blocking post-ingestion graph seeding."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})\b", re.IGNORECASE)


def extract_arxiv_id(text: str | None) -> str | None:
    """Extract an arXiv ID from a filename, URL, metadata string, or query."""
    if not text:
        return None
    match = _ARXIV_ID_RE.search(text.strip())
    return match.group(1) if match else None


def resolve_paper_target(session: Any, target: str) -> dict[str, str] | None:
    """Resolve an ID, exact title, or partial/typed title to a canonical Paper node."""
    cleaned = (target or "").strip()
    if not cleaned:
        return None

    # 1. Exact identifier match
    rec = session.run(
        """
        MATCH (p:Paper)
        WHERE p.doc_id = $target OR p.arxiv_id = $target OR p.id = $target
        RETURN coalesce(p.doc_id, p.arxiv_id, p.id) AS doc_id,
               coalesce(p.title, '') AS title,
               'exact_id' AS match_type
        LIMIT 1
        """,
        target=cleaned,
    ).single()
    if rec:
        return dict(rec)

    # 2. Case-insensitive exact title match
    rec = session.run(
        """
        MATCH (p:Paper)
        WHERE p.title IS NOT NULL AND toLower(p.title) = toLower($target)
        RETURN coalesce(p.doc_id, p.arxiv_id, p.id) AS doc_id,
               coalesce(p.title, '') AS title,
               'exact_title' AS match_type
        LIMIT 1
        """,
        target=cleaned,
    ).single()
    if rec:
        return dict(rec)

    # 3. Partial / typed title match (guard length to avoid overly broad scans)
    if len(cleaned) >= 3:
        rec = session.run(
            """
            MATCH (p:Paper)
            WHERE p.title IS NOT NULL AND toLower(p.title) CONTAINS toLower($target)
            RETURN coalesce(p.doc_id, p.arxiv_id, p.id) AS doc_id,
                   coalesce(p.title, '') AS title,
                   'partial_title' AS match_type
            ORDER BY coalesce(p.citation_count, 0) DESC, size(p.title) ASC
            LIMIT 1
            """,
            target=cleaned,
        ).single()
        if rec:
            return dict(rec)

    return None


def seed_paper_graph_after_ingestion(
    *,
    filename: str | None = None,
    metadata: dict[str, Any] | None = None,
    max_refs_per_paper: int = 10,
) -> dict[str, Any]:
    """Best-effort live citation seeding after PDF ingestion; never raises to callers."""
    meta = metadata or {}
    arxiv_id = (
        meta.get("arxiv_id")
        or extract_arxiv_id(str(meta.get("source") or ""))
        or extract_arxiv_id(filename)
    )
    if not arxiv_id:
        return {"seeded": False, "reason": "no_arxiv_id"}

    try:
        from scripts.live_seed_neo4j import fetch_citation_subgraph, upsert_neo4j

        papers, edges = fetch_citation_subgraph(
            [str(arxiv_id)],
            max_refs_per_paper=max_refs_per_paper,
        )
        if not papers:
            return {"seeded": False, "arxiv_id": arxiv_id, "reason": "no_s2ag_record"}
        upsert_neo4j(papers, edges)
        return {
            "seeded": True,
            "arxiv_id": arxiv_id,
            "papers_upserted": len(papers),
            "edges_upserted": len(edges),
        }
    except Exception as exc:
        logger.warning("Post-ingestion Neo4j seeding skipped for %s: %s", arxiv_id, exc)
        return {"seeded": False, "arxiv_id": arxiv_id, "reason": str(exc)}