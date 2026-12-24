"""FastAPI router for multi-session persistence, PDF ingestion, and research synthesis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from backend.paper_ingestion import (
    ingest_disk_pdf,
    ingest_uploaded_pdf,
    ingest_web_pdf,
    summarize_session_papers,
    synthesize_recent_advancements,
)
from backend.session_store import SessionStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT)
STORE = SessionStore(
    db_path=Path(os.getenv("SESSIONS_DB_PATH", PROJECT_ROOT / "data" / "sessions.db")),
    data_dir=Path(os.getenv("SESSIONS_DATA_DIR", PROJECT_ROOT / "data" / "sessions")),
)

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class AppendMessageRequest(BaseModel):
    role: str = Field(..., min_length=1, max_length=32)
    content: str = Field(..., min_length=1)
    mode: str = Field(default="chat", max_length=32)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DiskIngestRequest(BaseModel):
    path: str = Field(..., min_length=1)


class WebIngestRequest(BaseModel):
    url: str = Field(..., min_length=1)


class SummarizeRequest(BaseModel):
    doc_id: str | None = None


class AdvancementsRequest(BaseModel):
    topic_override: str | None = None
    reference_year: float = Field(default=2026.0, ge=1900.0, le=2100.0)


@router.get("")
def list_sessions() -> dict[str, Any]:
    sessions = STORE.list_sessions()
    return {"sessions": sessions, "count": len(sessions)}


@router.post("", status_code=201)
def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
    return STORE.create_session(title=payload.title)


@router.get("/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    try:
        session = STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "session": session,
        "documents": STORE.list_documents(session_id),
        "messages": STORE.get_messages(session_id),
    }


@router.patch("/{session_id}")
def rename_session(session_id: str, payload: RenameSessionRequest) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    STORE.rename_session(session_id, payload.title)
    return STORE.get_session(session_id)


@router.delete("/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    STORE.delete_session(session_id)
    return {"deleted": True, "session_id": session_id}


@router.post("/{session_id}/messages", status_code=201)
def append_message(session_id: str, payload: AppendMessageRequest) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    STORE.append_message(
        session_id=session_id,
        role=payload.role,
        content=payload.content,
        mode=payload.mode,
        metadata=payload.metadata,
    )
    return {"appended": True, "session_id": session_id}


@router.post("/{session_id}/ingest/upload", status_code=201)
async def ingest_upload(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return ingest_uploaded_pdf(
            store=STORE,
            session_id=session_id,
            filename=file.filename or "uploaded.pdf",
            content_bytes=content,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/ingest/disk", status_code=201)
def ingest_disk(session_id: str, payload: DiskIngestRequest) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        return ingest_disk_pdf(store=STORE, session_id=session_id, source_path=payload.path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/ingest/web", status_code=201)
def ingest_web(session_id: str, payload: WebIngestRequest) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        return ingest_web_pdf(store=STORE, session_id=session_id, url=payload.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/summarize")
def summarize(session_id: str, payload: SummarizeRequest) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    summary = summarize_session_papers(store=STORE, session_id=session_id, doc_id=payload.doc_id)
    return {"session_id": session_id, "doc_id": payload.doc_id, "summary": summary}


@router.post("/{session_id}/advancements")
def advancements(session_id: str, payload: AdvancementsRequest) -> dict[str, Any]:
    try:
        STORE.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return synthesize_recent_advancements(
        store=STORE,
        session_id=session_id,
        topic_override=payload.topic_override,
        reference_year=payload.reference_year,
    )