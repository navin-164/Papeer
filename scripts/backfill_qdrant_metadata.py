"""Backfill `arxiv_id`, `year`, and `doc_id` on existing Qdrant `*_hf384` collections."""

from __future__ import annotations

import argparse
import os
import re
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

_ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_KNOWN_TITLE_TO_ARXIV: dict[str, tuple[str, int]] = {
    "attention is all you need": ("1706.03762", 2017),
    "attention is all you need - wikipedia": ("1706.03762", 2017),
    "factorization tricks for lstm networks": ("1703.10722", 2017),
}


def _clean_title(raw: str) -> str:
    cleaned = re.sub(r"\s*[-–—|]\s*Wikipedia\s*$", "", raw or "", flags=re.IGNORECASE)
    return " ".join(cleaned.lower().split()).strip()


def _extract_year_from_payload(payload: dict[str, Any], meta: dict[str, Any]) -> int | None:
    for container in (meta, payload):
        for key in ("year", "publication_year"):
            val = container.get(key)
            if isinstance(val, (int, float)) and 1900 <= int(val) <= 2100:
                return int(val)
            if isinstance(val, str):
                m = _YEAR_RE.search(val)
                if m:
                    return int(m.group(1))
    return None


def _extract_creation_year(payload: dict[str, Any], meta: dict[str, Any]) -> int | None:
    for container in (meta, payload):
        for key in ("creationdate", "creationDate"):
            val = container.get(key)
            if isinstance(val, str):
                m = _YEAR_RE.search(val)
                if m:
                    return int(m.group(1))
    return None


def build_payload_patch(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a Qdrant `set_payload` dict updating both top-level and `metadata.*` keys."""
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    patch: dict[str, Any] = {}

    arxiv_id = str(payload.get("arxiv_id") or meta.get("arxiv_id") or "").strip()
    source = str(payload.get("source") or meta.get("source") or "")
    file_path = str(payload.get("file_path") or meta.get("file_path") or "")
    content = str(payload.get("page_content") or payload.get("content") or "")

    if not arxiv_id:
        for candidate in (source, file_path, content[:1500]):
            m = _ARXIV_RE.search(candidate)
            if m:
                arxiv_id = m.group(1)
                break

    raw_title = str(payload.get("title") or meta.get("title") or "").strip()
    norm_title = _clean_title(raw_title)
    known_year: int | None = None
    if norm_title in _KNOWN_TITLE_TO_ARXIV:
        known_id, known_year = _KNOWN_TITLE_TO_ARXIV[norm_title]
        arxiv_id = arxiv_id or known_id

    pub_year = _extract_year_from_payload(payload, meta)
    if pub_year is None:
        pub_year = known_year if known_year is not None else _extract_creation_year(payload, meta)

    if arxiv_id:
        if str(payload.get("arxiv_id") or "").strip() != arxiv_id:
            patch["arxiv_id"] = arxiv_id
        if str(meta.get("arxiv_id") or "").strip() != arxiv_id:
            patch["metadata.arxiv_id"] = arxiv_id

    if pub_year is not None:
        if payload.get("year") != pub_year:
            patch["year"] = pub_year
        if meta.get("year") != pub_year:
            patch["metadata.year"] = pub_year

    return patch


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Qdrant *_hf384 payload metadata.")
    parser.add_argument("--dry-run", action="store_true", help="Preview patches without writing.")
    parser.add_argument("--collection", type=str, default="", help="Optional single collection name.")
    args = parser.parse_args()

    client = QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=120,
        check_compatibility=False,
    )

    if args.collection:
        collections = [args.collection]
    else:
        collections = [
            c.name
            for c in client.get_collections().collections
            if c.name.endswith("_hf384")
        ]

    for col in collections:
        offset = None
        scanned = 0
        updated = 0
        sample_patch: dict[str, Any] | None = None

        while True:
            points, offset = client.scroll(
                collection_name=col,
                with_payload=True,
                limit=200,
                offset=offset,
            )
            for pt in points:
                scanned += 1
                payload = dict(pt.payload or {})
                patch = build_payload_patch(payload)
                if patch:
                    if sample_patch is None:
                        sample_patch = patch
                    if not args.dry_run:
                        client.set_payload(
                            collection_name=col,
                            payload=patch,
                            points=[pt.id],
                        )
                    updated += 1
            if offset is None:
                break

        mode = "dry-run" if args.dry_run else "updated"
        print(f"{col}: scanned={scanned}, {mode}={updated}, sample_patch={sample_patch}")


if __name__ == "__main__":
    main()