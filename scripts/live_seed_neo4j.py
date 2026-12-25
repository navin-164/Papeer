# scripts/live_seed_neo4j.py
from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

S2_BASE = "https://api.semanticscholar.org/graph/v1"
FIELDS = "paperId,externalIds,title,year,publicationDate,abstract,citationCount,authors,references.paperId,references.externalIds,references.title,references.year,references.publicationDate,references.authors"


def _s2_get_json(url: str, api_key: str | None, retries: int = 3) -> dict[str, Any] | None:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["x-api-key"] = api_key

    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 429 and attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    return None


def _canonical_id(paper: dict[str, Any]) -> str:
    ext = paper.get("externalIds") or {}
    if ext.get("ArXiv"):
        return str(ext["ArXiv"]).strip()
    if ext.get("DOI"):
        return f"DOI:{ext['DOI']}".strip()
    return str(paper.get("paperId") or "").strip()


def fetch_citation_subgraph(seed_arxiv_ids: list[str], max_refs_per_paper: int = 15) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    api_key = (os.getenv("SEMANTIC_SCHOLAR_API_KEY") or "").strip() or None
    pause = 0.2 if api_key else 1.1

    papers_by_id: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, str]] = []

    for raw_id in seed_arxiv_ids:
        clean_id = raw_id.strip()
        if not clean_id:
            continue
        url = f"{S2_BASE}/paper/ARXIV:{urllib.parse.quote(clean_id)}?fields={urllib.parse.quote(FIELDS)}"
        data = _s2_get_json(url, api_key=api_key)
        time.sleep(pause)
        if not data:
            continue

        src_id = _canonical_id(data) or clean_id
        papers_by_id[src_id] = {
            "doc_id": src_id,
            "arxiv_id": (data.get("externalIds") or {}).get("ArXiv") or clean_id,
            "title": data.get("title") or "",
            "publication_date": data.get("publicationDate") or "",
            "year": data.get("year"),
            "authors": [a.get("name", "") for a in (data.get("authors") or []) if a.get("name")],
            "abstract": data.get("abstract") or "",
            "citation_count": int(data.get("citationCount") or 0),
            "s2_paper_id": data.get("paperId") or "",
        }

        refs = (data.get("references") or [])[:max_refs_per_paper]
        for ref in refs:
            dst_id = _canonical_id(ref)
            if not dst_id:
                continue
            papers_by_id.setdefault(
                dst_id,
                {
                    "doc_id": dst_id,
                    "arxiv_id": (ref.get("externalIds") or {}).get("ArXiv") or "",
                    "title": ref.get("title") or "",
                    "publication_date": ref.get("publicationDate") or "",
                    "year": ref.get("year"),
                    "authors": [a.get("name", "") for a in (ref.get("authors") or []) if a.get("name")],
                    "abstract": "",
                    "citation_count": 0,
                    "s2_paper_id": ref.get("paperId") or "",
                },
            )
            edges.append({"src": src_id, "dst": dst_id, "source": "s2ag_live"})

    return list(papers_by_id.values()), edges


def upsert_neo4j(papers: list[dict[str, Any]], edges: list[dict[str, str]]) -> None:
    uri = os.environ["NEO4J_URI"]
    user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "neo4j"
    password = os.environ["NEO4J_PASSWORD"]
    database = os.getenv("NEO4J_DATABASE") or None

    driver = GraphDatabase.driver(uri, auth=(user, password))
    session_kwargs = {"database": database} if database else {}
    try:
        with driver.session(**session_kwargs) as session:
            session.run(
                """
                UNWIND $rows AS row
                MERGE (p:Paper {doc_id: row.doc_id})
                SET p.arxiv_id = coalesce(nullIf(row.arxiv_id, ''), p.arxiv_id),
                    p.title = coalesce(nullIf(row.title, ''), p.title),
                    p.publication_date = coalesce(nullIf(row.publication_date, ''), p.publication_date),
                    p.year = coalesce(row.year, p.year),
                    p.authors = CASE WHEN size(row.authors) > 0 THEN row.authors ELSE coalesce(p.authors, []) END,
                    p.abstract = coalesce(nullIf(row.abstract, ''), p.abstract),
                    p.citation_count = coalesce(row.citation_count, p.citation_count, 0),
                    p.s2_paper_id = coalesce(nullIf(row.s2_paper_id, ''), p.s2_paper_id)
                """,
                rows=papers,
            ).consume()

            if edges:
                session.run(
                    """
                    UNWIND $edges AS e
                    MATCH (src:Paper {doc_id: e.src})
                    MATCH (dst:Paper {doc_id: e.dst})
                    MERGE (src)-[r:CITES]->(dst)
                    SET r.source = coalesce(e.source, r.source, 's2ag_live')
                    """,
                    edges=edges,
                ).consume()
    finally:
        driver.close()


if __name__ == "__main__":
    seeds = ["1706.03762", "2005.11401", "2510.23642"]
    papers, edges = fetch_citation_subgraph(seeds, max_refs_per_paper=10)
    upsert_neo4j(papers, edges)
    print(f"Upserted {len(papers)} Paper nodes and {len(edges)} CITES edges from Semantic Scholar.")