"""Per-session PDF ingestion, summarization, and research evolution service.

Bridges `backend/paper_loader.py`, `backend/vector_store.py`,
`backend/rag_graph_temporal_hook.py`, and `SessionStore` so each user session
can upload/load PDFs from disk or web, generate summaries, and synthesize
recent advancements using both Neo4j temporal graphs and Tavily search.
"""

from __future__ import annotations

import os
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_groq import ChatGroq
from tavily import TavilyClient

from backend import paper_loader, vector_store
from backend.graph_ingestion_hook import extract_arxiv_id, seed_paper_graph_after_ingestion
from backend.rag_graph_temporal_hook import retrieve_temporal_context
from backend.session_store import SessionStore

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
ENABLE_POST_INGEST_GRAPH_SEED = (
    os.getenv("ENABLE_POST_INGEST_GRAPH_SEED", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


def _build_llm() -> ChatGroq:
    return ChatGroq(model=DEFAULT_GROQ_MODEL, temperature=0)


def _safe_pdf_filename(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).name).strip("._")
    if not cleaned:
        cleaned = "paper"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def _extract_year_from_metadata(meta: dict[str, Any]) -> int | None:
    for key in ("year", "publication_year", "creationdate", "creationDate"):
        val = meta.get(key)
        if isinstance(val, (int, float)):
            return int(val)
        if isinstance(val, str):
            match = _YEAR_RE.search(val)
            if match:
                return int(match.group(1))
    return None


def _extract_docs_from_pdf(pdf_path: Path) -> list[Document]:
    """Parse a PDF via `backend/paper_loader.py` with a clean fallback."""
    for fn_name in ("load_pdf", "load_paper", "parse_pdf", "load_documents"):
        fn = getattr(paper_loader, fn_name, None)
        if callable(fn):
            result = fn(str(pdf_path))
            if isinstance(result, list):
                docs: list[Document] = []
                for item in result:
                    if isinstance(item, Document):
                        docs.append(item)
                    elif isinstance(item, dict):
                        docs.append(
                            Document(
                                page_content=str(item.get("page_content") or item.get("content") or ""),
                                metadata=dict(item.get("metadata") or {}),
                            )
                        )
                    else:
                        docs.append(Document(page_content=str(item), metadata={"source": pdf_path.name}))
                if docs:
                    return docs

    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        pages = [
            Document(
                page_content=(page.extract_text() or "").strip(),
                metadata={"source": pdf_path.name, "page": i + 1},
            )
            for i, page in enumerate(reader.pages)
        ]
        return [d for d in pages if d.page_content]
    except Exception as exc:
        raise RuntimeError(f"Unable to extract text from {pdf_path.name}: {exc}") from exc


def _index_session_docs(
    session_id: str,
    doc_id: str,
    docs: list[Document],
    *,
    filename: str | None = None,
    source_ref: str | None = None,
) -> int:
    """Index parsed documents scoped to `session_id` without leaking across sessions."""
    inferred_arxiv_id = extract_arxiv_id(source_ref) or extract_arxiv_id(filename)
    scoped_docs: list[Document] = []
    for d in docs:
        if not d.page_content.strip():
            continue
        meta = dict(d.metadata or {})
        resolved_arxiv = str(meta.get("arxiv_id") or inferred_arxiv_id or "").strip()
        resolved_year = _extract_year_from_metadata(meta)
        scoped_docs.append(
            Document(
                page_content=d.page_content,
                metadata={
                    **meta,
                    "session_id": session_id,
                    "doc_id": doc_id,
                    **({"arxiv_id": resolved_arxiv} if resolved_arxiv else {}),
                    **({"year": resolved_year} if resolved_year is not None else {}),
                },
            )
        )
    if not scoped_docs:
        return 0

    for fn_name in ("add_paper", "add_documents", "upsert_documents", "index_documents"):
        fn = getattr(vector_store, fn_name, None)
        if callable(fn):
            try:
                fn(scoped_docs, session_id=session_id)
                return len(scoped_docs)
            except TypeError:
                try:
                    fn(scoped_docs, namespace=session_id)
                    return len(scoped_docs)
                except TypeError:
                    try:
                        fn(scoped_docs, session_id)
                        return len(scoped_docs)
                    except TypeError:
                        fn(scoped_docs)
                        return len(scoped_docs)

    return len(scoped_docs)


def _run_graph_seed_hook(
    *,
    filename: str,
    source_ref: str,
    doc_id: str,
    docs: list[Document],
) -> dict[str, Any]:
    if not ENABLE_POST_INGEST_GRAPH_SEED:
        return {"seeded": False, "reason": "disabled"}

    first_meta = (docs[0].metadata or {}) if docs else {}
    arxiv_id = (
        first_meta.get("arxiv_id")
        or extract_arxiv_id(source_ref)
        or extract_arxiv_id(filename)
    )
    meta = {
        "doc_id": doc_id,
        "source": source_ref,
        **({"arxiv_id": arxiv_id} if arxiv_id else {}),
    }
    return seed_paper_graph_after_ingestion(
        filename=filename,
        metadata=meta,
        max_refs_per_paper=10,
    )


def _download_pdf(url: str, dest_path: Path, timeout_s: float = 30.0) -> Path:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; PapeerResearchBot/1.0)",
            "Accept": "application/pdf,*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            total = 0
            with dest_path.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Downloaded PDF exceeds 50 MB limit.")
                    out.write(chunk)
    except urllib.error.URLError as exc:
        dest_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download PDF from {url}: {exc}") from exc

    return dest_path


def ingest_uploaded_pdf(
    store: SessionStore,
    session_id: str,
    filename: str,
    content_bytes: bytes,
) -> dict[str, Any]:
    """Save an uploaded PDF into the session directory, parse, and index it."""
    safe_name = _safe_pdf_filename(filename)
    dest = store.session_dir(session_id) / "pdfs" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content_bytes)

    docs = _extract_docs_from_pdf(dest)
    doc_id = store.register_document(
        session_id=session_id,
        source_type="upload",
        source_ref=safe_name,
        filename=safe_name,
        stored_path=str(dest),
    )
    chunks_indexed = _index_session_docs(
        session_id,
        doc_id,
        docs,
        filename=safe_name,
        source_ref=safe_name,
    )
    graph_seed = _run_graph_seed_hook(
        filename=safe_name,
        source_ref=safe_name,
        doc_id=doc_id,
        docs=docs,
    )
    return {
        "doc_id": doc_id,
        "filename": safe_name,
        "chunks_indexed": chunks_indexed,
        "graph_seed": graph_seed,
    }


def ingest_disk_pdf(store: SessionStore, session_id: str, source_path: str) -> dict[str, Any]:
    """Copy a local PDF into the session folder, parse, and index it."""
    src = Path(source_path).expanduser().resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"PDF not found on disk: {src}")

    safe_name = _safe_pdf_filename(src.name)
    dest = store.session_dir(session_id) / "pdfs" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src != dest:
        shutil.copy2(src, dest)

    docs = _extract_docs_from_pdf(dest)
    doc_id = store.register_document(
        session_id=session_id,
        source_type="disk",
        source_ref=str(src),
        filename=safe_name,
        stored_path=str(dest),
    )
    chunks_indexed = _index_session_docs(
        session_id,
        doc_id,
        docs,
        filename=safe_name,
        source_ref=str(src),
    )
    graph_seed = _run_graph_seed_hook(
        filename=safe_name,
        source_ref=str(src),
        doc_id=doc_id,
        docs=docs,
    )
    return {
        "doc_id": doc_id,
        "filename": safe_name,
        "chunks_indexed": chunks_indexed,
        "graph_seed": graph_seed,
    }


def ingest_web_pdf(store: SessionStore, session_id: str, url: str) -> dict[str, Any]:
    """Download a PDF/arXiv URL into the session folder, parse, and index it."""
    clean_url = url.strip()
    parsed = urlparse(clean_url)
    raw_name = Path(parsed.path).name or "web_paper.pdf"
    if "arxiv.org/abs/" in clean_url:
        arxiv_id = clean_url.rstrip("/").split("/")[-1]
        clean_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        raw_name = f"{arxiv_id}.pdf"

    safe_name = _safe_pdf_filename(raw_name)
    dest = store.session_dir(session_id) / "pdfs" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    _download_pdf(clean_url, dest)

    docs = _extract_docs_from_pdf(dest)
    doc_id = store.register_document(
        session_id=session_id,
        source_type="web",
        source_ref=clean_url,
        filename=safe_name,
        stored_path=str(dest),
    )
    chunks_indexed = _index_session_docs(
        session_id,
        doc_id,
        docs,
        filename=safe_name,
        source_ref=clean_url,
    )
    graph_seed = _run_graph_seed_hook(
        filename=safe_name,
        source_ref=clean_url,
        doc_id=doc_id,
        docs=docs,
    )
    return {
        "doc_id": doc_id,
        "filename": safe_name,
        "chunks_indexed": chunks_indexed,
        "graph_seed": graph_seed,
    }


def summarize_session_papers(
    store: SessionStore,
    session_id: str,
    doc_id: str | None = None,
) -> str:
    """Generate a structured summary for one document or all PDFs in the session."""
    docs_meta = store.list_documents(session_id)
    if doc_id:
        docs_meta = [d for d in docs_meta if d["doc_id"] == doc_id]
    if not docs_meta:
        return "No PDF documents are loaded in this session yet."

    excerpts: list[str] = []
    for meta in docs_meta:
        stored = meta.get("stored_path")
        if stored and Path(stored).exists():
            parsed = _extract_docs_from_pdf(Path(stored))
            text = "\n\n".join(d.page_content for d in parsed)[:6000]
            excerpts.append(f"### Paper: {meta['filename']} (doc_id={meta['doc_id']})\n{text}")

    if not excerpts:
        return "Stored PDF files for this session were not found on disk."

    prompt = (
        "Summarize the following research paper(s) clearly for an academic review.\n"
        "Include sections: Core Problem & Objective, Methodology, Key Findings, "
        "Limitations & Assumptions, and Notable Datasets/Baselines.\n\n"
        + "\n\n===\n\n".join(excerpts)
    )
    llm = _build_llm()
    summary = str(llm.invoke([{"role": "user", "content": prompt}]).content).strip()

    if doc_id and docs_meta:
        store.set_document_summary(doc_id, summary)
    return summary


def synthesize_recent_advancements(
    store: SessionStore,
    session_id: str,
    topic_override: str | None = None,
    reference_year: float = 2026.0,
) -> dict[str, Any]:
    """Trace how research in the session's papers advanced in recent years."""
    docs_meta = store.list_documents(session_id)
    seed_labels = [d["filename"] for d in docs_meta[:5]]
    topic = (topic_override or "").strip() or (
        ", ".join(seed_labels) if seed_labels else "multimodal retrieval-augmented generation"
    )

    temporal_bundle = retrieve_temporal_context(
        query=topic,
        reference_year=reference_year,
        top_k=8,
        connect_if_needed=True,
    )

    web_results: list[dict[str, str]] = []
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        client = TavilyClient(api_key=tavily_key)
        for q in (
            f"recent advances 2024 2025 2026 {topic[:160]}",
            f"site:arxiv.org {topic[:160]} survey OR temporal OR graphrag",
        ):
            try:
                hits = client.search(q, max_results=4).get("results", [])
                for r in hits:
                    web_results.append(
                        {
                            "title": str(r.get("title") or ""),
                            "url": str(r.get("url") or ""),
                            "snippet": str(r.get("content") or "")[:350],
                        }
                    )
            except Exception:
                continue

    evidence_lines = [f"Temporal GraphRAG Context:\n{temporal_bundle.formatted_context}"]
    if web_results:
        web_block = "\n".join(
            f"- {w['title']} ({w['url']}): {w['snippet']}" for w in web_results[:8]
        )
        evidence_lines.append(f"Recent Web & arXiv Results:\n{web_block}")

    prompt = (
        f"Topic / Session Papers: {topic}\n"
        f"Reference Year: {int(reference_year)}\n\n"
        + "\n\n".join(evidence_lines)
        + "\n\nProvide:\n"
        "1. Chronological progression (foundational baselines -> recent 2024–2026 shifts)\n"
        "2. Latest breakthroughs & architectural patterns\n"
        "3. Open problems & evaluation gaps\n"
        "Cite only URLs or arXiv IDs present in the evidence above."
    )
    llm = _build_llm()
    report = str(llm.invoke([{"role": "user", "content": prompt}]).content).strip()

    return {
        "topic": topic,
        "report": report,
        "neo4j_connected": temporal_bundle.neo4j_connected,
        "temporal_hits": [
            {
                "doc_id": h.doc_id,
                "source": h.source,
                "score": round(h.score, 4),
                "timestamp": h.timestamp,
            }
            for h in temporal_bundle.hits
        ],
        "web_sources": web_results[:8],
    }