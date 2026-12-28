"""Streamlit workbench for Papeer + Temporal Hybrid GraphRAG with multi-session persistence."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENV_FILE = PROJECT_ROOT / ".env"
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)
else:
    load_dotenv(override=False)

from backend.btw_handler import handle_btw_question  # noqa: E402
from backend.paper_ingestion import (  # noqa: E402
    ingest_disk_pdf,
    ingest_uploaded_pdf,
    ingest_web_pdf,
    summarize_session_papers,
    synthesize_recent_advancements,
)
from backend.rag_graph import build_graph  # noqa: E402
from backend.rag_graph_temporal_hook import (  # noqa: E402
    build_default_bridge,
    retrieve_temporal_context,
)
from backend.session_store import SessionStore  # noqa: E402
from backend.temporal_graphrag_bridge import RetrievalHit  # noqa: E402

try:
    from backend.visual_store import search_visual_artifacts  # noqa: E402
except Exception:  # pragma: no cover
    search_visual_artifacts = None  # type: ignore[assignment]

DEFAULT_API_URL = os.getenv("PAPEER_API_URL", "http://127.0.0.1:8000").rstrip("/")

_VISUAL_CHAT_RE = re.compile(
    r"\b(fig(?:ure)?|table|chart|plot|diagram|architecture|compare|comparison|results?|metrics?|timeline|visual)\b",
    re.IGNORECASE,
)

_TABLE_QUERY_RE = re.compile(r"\b(table|bleu|results?|metrics?|benchmark|scores?)\b", re.IGNORECASE)
_FIGURE_QUERY_RE = re.compile(r"\b(fig(?:ure)?|architecture|diagram|attention|chart|plot)\b", re.IGNORECASE)
_ARTIFACT_REF_RE = re.compile(r"\b(fig(?:ure)?|table)\s*#?\s*(\d+)\b", re.IGNORECASE)


def _session_doc_ids(store: SessionStore, session_id: str) -> set[str]:
    try:
        return {
            str(d["doc_id"])
            for d in store.list_documents(session_id)
            if d.get("doc_id")
        }
    except Exception:
        return set()


def _is_within_session_dir(store: SessionStore, session_id: str, img_path: str) -> bool:
    if not img_path:
        return False
    try:
        session_root = (store.data_dir / session_id).resolve()
        resolved = Path(img_path).resolve()
        return resolved.exists() and (resolved == session_root or session_root in resolved.parents)
    except Exception:
        return False


def _collect_shown_visuals(
    artifact_map: dict[int, list[dict[str, Any]]],
) -> tuple[set[str], set[tuple[str, Any, str]]]:
    shown_paths: set[str] = set()
    shown_keys: set[tuple[str, Any, str]] = set()
    for arts in artifact_map.values():
        for art in arts or []:
            raw_path = str(art.get("image_path") or "").strip()
            if raw_path:
                try:
                    shown_paths.add(str(Path(raw_path).resolve()))
                except Exception:
                    shown_paths.add(raw_path)
            shown_keys.add(
                (
                    str(art.get("doc_id") or ""),
                    art.get("page", 0),
                    str(art.get("artifact_type") or "figure").lower(),
                )
            )
    return shown_paths, shown_keys


def _retrieve_chat_visuals(
    store: SessionStore,
    session_id: str,
    query: str,
    *,
    shown_paths: set[str] | None = None,
    shown_keys: set[tuple[str, Any, str]] | None = None,
    max_results: int = 2,
) -> list[dict[str, Any]]:
    if search_visual_artifacts is None or not _VISUAL_CHAT_RE.search(query):
        return []

    allowed_doc_ids = _session_doc_ids(store, session_id)
    if not allowed_doc_ids:
        return []

    try:
        candidates = search_visual_artifacts(
            session_id=session_id,
            query=query,
            top_k=15,
            min_score=0.15,
        )
    except Exception:
        return []

    scoped = [
        item
        for item in candidates
        if str(item.get("doc_id") or "") in allowed_doc_ids
        and _is_within_session_dir(store, session_id, str(item.get("image_path") or ""))
    ]
    if not scoped:
        return []

    shown_paths = shown_paths or set()
    shown_keys = shown_keys or set()

    wants_table = bool(_TABLE_QUERY_RE.search(query))
    wants_figure = bool(_FIGURE_QUERY_RE.search(query))
    ref_matches = [
        (m.group(1).lower(), m.group(2))
        for m in _ARTIFACT_REF_RE.finditer(query)
    ]
    query_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2}

    def _is_already_shown(item: dict[str, Any]) -> bool:
        raw_path = str(item.get("image_path") or "").strip()
        try:
            resolved = str(Path(raw_path).resolve()) if raw_path else ""
        except Exception:
            resolved = raw_path
        key = (
            str(item.get("doc_id") or ""),
            item.get("page", 0),
            str(item.get("artifact_type") or "figure").lower(),
        )
        return (resolved in shown_paths) or (key in shown_keys)

    def _ranking_key(item: dict[str, Any]) -> tuple[int, float]:
        score = float(item.get("score") or 0.0)
        art_type = str(item.get("artifact_type") or "").lower()
        caption = str(item.get("caption") or "").lower()

        if wants_table and not wants_figure:
            score += 0.04 if art_type == "table" else -0.03
        elif wants_figure and not wants_table:
            score += 0.04 if art_type == "figure" else -0.03

        for kind, num in ref_matches:
            expected_type = "table" if kind.startswith("tab") else "figure"
            if art_type == expected_type and re.search(rf"\b{num}\b", caption):
                score += 0.12

        if query_tokens and caption:
            overlap = sum(1 for tok in query_tokens if tok in caption)
            score += min(overlap * 0.015, 0.045)

        unseen_tier = 0 if _is_already_shown(item) else 1
        return (unseen_tier, score)

    ranked = sorted(scoped, key=_ranking_key, reverse=True)

    unseen_picks: list[dict[str, Any]] = []
    fallback_picks: list[dict[str, Any]] = []
    seen_dedup: set[tuple[Any, ...]] = set()

    for item in ranked:
        doc_id = str(item.get("doc_id") or "")
        page = item.get("page", 0)
        art_type = str(item.get("artifact_type") or "figure").lower()
        norm_caption = re.sub(r"\s+", " ", str(item.get("caption") or "").strip().lower())[:80]
        dedup_key = (doc_id, page, art_type, norm_caption)
        if dedup_key in seen_dedup:
            continue
        seen_dedup.add(dedup_key)

        if _is_already_shown(item):
            fallback_picks.append(item)
        else:
            unseen_picks.append(item)

        if len(unseen_picks) == max_results:
            break

    if unseen_picks:
        return unseen_picks
    if ref_matches:
        return fallback_picks[:1]
    return []


def _render_chat_image(img_path: str, caption: str, art_type: str) -> None:
    max_width = 560 if art_type == "table" else 460
    max_height = 360 if art_type == "table" else 340
    try:
        from PIL import Image

        with Image.open(img_path) as img:
            img = img.copy()
            img.thumbnail((max_width, max_height))
            st.image(img, caption=caption, width=img.width)
    except Exception:
        st.image(img_path, caption=caption, width=max_width)


@st.cache_resource
def get_store() -> SessionStore:
    return SessionStore(
        db_path=Path(os.getenv("SESSIONS_DB_PATH", PROJECT_ROOT / "data" / "sessions.db")),
        data_dir=Path(os.getenv("SESSIONS_DATA_DIR", PROJECT_ROOT / "data" / "sessions")),
    )


@st.cache_resource
def get_rag_graph():
    return build_graph(str(PROJECT_ROOT / "checkpoints.db"))


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _render_sidebar(store: SessionStore) -> tuple[str, dict[str, Any]]:
    st.sidebar.header("Sessions (Persisted)")
    sessions = store.list_sessions()
    if not sessions:
        created = store.create_session("Research Session 1")
        sessions = [created]

    session_ids = [s["session_id"] for s in sessions]
    labels = {s["session_id"]: f"{s['title']} ({s['session_id'][:6]})" for s in sessions}

    active_id = st.session_state.get("active_session_id")
    if active_id not in session_ids:
        active_id = session_ids[0]
        st.session_state["active_session_id"] = active_id

    selected_id = st.sidebar.selectbox(
        "Active Session",
        options=session_ids,
        index=session_ids.index(active_id),
        format_func=lambda sid: labels[sid],
    )
    st.session_state["active_session_id"] = selected_id

    with st.sidebar.expander("New / Rename / Delete Session", expanded=False):
        new_title = st.text_input("New session title", placeholder="e.g. Temporal RAG Survey")
        if st.button("Create Session", width="stretch"):
            created = store.create_session(new_title or None)
            st.session_state["active_session_id"] = created["session_id"]
            st.rerun()

        current = store.get_session(selected_id)
        rename_val = st.text_input("Rename active session", value=current["title"])
        if st.button("Save Title", width="stretch"):
            store.rename_session(selected_id, rename_val)
            st.rerun()

        confirm_key = f"confirm_delete_{selected_id}"
        confirm_del = st.checkbox("Confirm permanent deletion", key=confirm_key)
        if st.button("Delete Session", type="secondary", disabled=not confirm_del, width="stretch"):
            store.delete_session(selected_id)
            st.session_state.pop("active_session_id", None)
            st.session_state.pop(f"chat_artifacts_{selected_id}", None)
            st.session_state.pop(confirm_key, None)
            st.rerun()

    st.sidebar.divider()
    st.sidebar.header("Temporal GraphRAG Controls")
    api_url = st.sidebar.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")
    use_api = st.sidebar.toggle("Use FastAPI Backend", value=True)
    reference_year = st.sidebar.number_input("Reference Year", min_value=1900, max_value=2100, value=2026)
    top_k = st.sidebar.slider("Top-K Fused Hits", min_value=1, max_value=25, value=8)

    with st.sidebar.expander("Hybrid Score Weights", expanded=False):
        alpha_vector = st.slider("Vector (alpha)", 0.0, 1.0, 0.50, 0.05)
        beta_graph = st.slider("Graph (beta)", 0.0, 1.0, 0.30, 0.05)
        gamma_temporal = st.slider("Temporal Decay (gamma)", 0.0, 1.0, 0.20, 0.05)

    return selected_id, {
        "api_url": api_url,
        "use_api": use_api,
        "reference_year": float(reference_year),
        "top_k": int(top_k),
        "alpha_vector": float(alpha_vector),
        "beta_graph": float(beta_graph),
        "gamma_temporal": float(gamma_temporal),
    }


def _render_documents_panel(store: SessionStore, session_id: str) -> None:
    st.subheader("Session Documents (Upload, Disk, or Web)")
    col_up, col_disk, col_web = st.columns(3)

    with col_up:
        uploaded = st.file_uploader("Upload PDF", type=["pdf"], key=f"upload_{session_id}")
        if uploaded is not None and st.button("Ingest Upload", key=f"btn_up_{session_id}", width="stretch"):
            res = ingest_uploaded_pdf(store, session_id, uploaded.name, uploaded.getvalue())
            st.success(f"Indexed {res['filename']} ({res['chunks_indexed']} chunks)")
            if res.get("graph_seed", {}).get("seeded"):
                st.caption(f"Neo4j seeded: {res['graph_seed'].get('papers_upserted', 0)} papers")
            vis = res.get("visual_artifacts") or {}
            if vis.get("extracted"):
                st.caption(f"Visuals: {vis.get('indexed', 0)}/{vis.get('extracted', 0)} indexed")
            st.rerun()

    with col_disk:
        disk_path = st.text_input("Local PDF Path", placeholder=r"E:\papers\paper.pdf", key=f"disk_{session_id}")
        if st.button("Load from Disk", key=f"btn_disk_{session_id}", width="stretch"):
            try:
                res = ingest_disk_pdf(store, session_id, disk_path)
                st.success(f"Loaded {res['filename']} ({res['chunks_indexed']} chunks)")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    with col_web:
        web_url = st.text_input(
            "PDF or arXiv URL",
            placeholder="https://arxiv.org/abs/2510.23642",
            key=f"web_{session_id}",
        )
        if st.button("Load from Web", key=f"btn_web_{session_id}", width="stretch"):
            try:
                res = ingest_web_pdf(store, session_id, web_url)
                st.success(f"Fetched {res['filename']} ({res['chunks_indexed']} chunks)")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    docs = store.list_documents(session_id)
    if docs:
        st.dataframe(
            [
                {
                    "doc_id": d["doc_id"],
                    "filename": d["filename"],
                    "source_type": d["source_type"],
                    "source_ref": d["source_ref"],
                    "added_at": d["added_at"],
                }
                for d in docs
            ],
            width="stretch",
        )
    else:
        st.info("No PDFs in this session yet. Upload one, load from disk, or fetch a URL.")


def _load_session_artifact_map(store: SessionStore, session_id: str) -> dict[int, list[dict[str, Any]]]:
    artifact_map_key = f"chat_artifacts_{session_id}"
    allowed_doc_ids = _session_doc_ids(store, session_id)

    persisted: dict[int, list[dict[str, Any]]] = {}
    if hasattr(store, "get_session_attachments"):
        try:
            persisted = store.get_session_attachments(session_id)
        except Exception:
            persisted = {}

    cached: dict[int, list[dict[str, Any]]] = st.session_state.get(artifact_map_key) or {}
    merged: dict[int, list[dict[str, Any]]] = {**persisted, **cached}

    filtered: dict[int, list[dict[str, Any]]] = {}
    for msg_idx, arts in merged.items():
        valid = [
            a
            for a in (arts or [])
            if (not a.get("doc_id") or str(a.get("doc_id")) in allowed_doc_ids)
            and _is_within_session_dir(store, session_id, str(a.get("image_path") or ""))
        ]
        if valid:
            filtered[msg_idx] = valid

    st.session_state[artifact_map_key] = filtered
    return filtered


def _render_chat_tab(store: SessionStore, session_id: str) -> None:
    _render_documents_panel(store, session_id)
    st.divider()

    artifact_map_key = f"chat_artifacts_{session_id}"
    artifact_map = _load_session_artifact_map(store, session_id)

    messages = store.get_messages(session_id)
    for idx, msg in enumerate(messages):
        prefix = " *(BTW)* " if msg.get("mode") == "btw" else ""
        with st.chat_message(msg["role"]):
            if prefix:
                st.caption("Side question (BTW)")
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                for art in artifact_map.get(idx, []):
                    img_path = art.get("image_path")
                    if img_path and _is_within_session_dir(store, session_id, str(img_path)):
                        art_type = str(art.get("artifact_type", "figure")).lower()
                        label = f"{art_type.title()} (p.{art.get('page', '?')})"
                        caption_text = str(art.get("caption") or "").strip()
                        caption = f"{label} — {caption_text}" if caption_text else label
                        _render_chat_image(str(img_path), caption, art_type)

    mode = st.radio("Prompt mode", ["Chat (LangGraph)", "BTW (Quick side question)"], horizontal=True)
    prompt = st.chat_input("Ask about this session's papers or verify a claim...")
    if prompt:
        store.append_message(session_id, "user", prompt, mode="btw" if mode.startswith("BTW") else "chat")
        attachments: list[dict[str, Any]] = []
        if mode.startswith("BTW"):
            docs = store.list_documents(session_id)
            ctx = "\n".join(d["filename"] for d in docs)
            reply = handle_btw_question(prompt, context=ctx)
            store.append_message(session_id, "assistant", str(reply), mode="btw")
        else:
            graph = get_rag_graph()
            config = {"configurable": {"thread_id": session_id}}
            initial_state: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "session_id": session_id,
                "query": prompt,
                "retrieved_docs": [],
            }
            graph_channels = getattr(graph, "channels", None) or {}
            if "docs" in graph_channels:
                initial_state["docs"] = []
            if "context" in graph_channels:
                initial_state["context"] = ""

            result = graph.invoke(initial_state, config=config)
            answer = result.get("answer") or "No answer generated."
            store.append_message(session_id, "assistant", answer, mode="chat")
            shown_paths, shown_keys = _collect_shown_visuals(artifact_map)
            attachments = _retrieve_chat_visuals(
                store,
                session_id,
                prompt,
                shown_paths=shown_paths,
                shown_keys=shown_keys,
                max_results=2,
            )

        updated_messages = store.get_messages(session_id)
        if attachments and updated_messages:
            assistant_idx = len(updated_messages) - 1
            artifact_map[assistant_idx] = attachments
            st.session_state[artifact_map_key] = artifact_map
            if hasattr(store, "set_message_attachments"):
                store.set_message_attachments(session_id, assistant_idx, attachments)
        st.rerun()


def _render_summary_evolution_tab(store: SessionStore, session_id: str, reference_year: float) -> None:
    docs = store.list_documents(session_id)
    doc_options = {"All session papers": None} | {f"{d['filename']} ({d['doc_id']})": d["doc_id"] for d in docs}
    selected_label = st.selectbox("Target paper for summary", list(doc_options.keys()))

    col_s, _col_e = st.columns(2)
    with col_s:
        if st.button("Generate Paper Summary", type="primary", width="stretch"):
            with st.spinner("Summarizing session paper(s)..."):
                summary = summarize_session_papers(store, session_id, doc_id=doc_options[selected_label])
            st.session_state[f"summary_{session_id}"] = summary

    if st.session_state.get(f"summary_{session_id}"):
        st.markdown("### Paper Summary")
        st.markdown(st.session_state[f"summary_{session_id}"])

    st.divider()
    st.markdown("### Recent Updates & Research Advancements")
    topic_override = st.text_input(
        "Topic override (optional; defaults to this session's papers)",
        key=f"topic_{session_id}",
    )
    if st.button("Analyze Recent Advancements", width="stretch"):
        with st.spinner("Synthesizing Neo4j temporal graph + recent literature..."):
            adv = synthesize_recent_advancements(
                store,
                session_id,
                topic_override=topic_override or None,
                reference_year=reference_year,
            )
        st.session_state[f"adv_{session_id}"] = adv

    adv = st.session_state.get(f"adv_{session_id}")
    if adv:
        st.caption(f"Neo4j connected: {adv.get('neo4j_connected')} | Topic: {adv.get('topic')}")
        st.markdown(adv.get("report", ""))
        if adv.get("web_sources"):
            with st.expander("Web & arXiv Sources"):
                st.json(adv["web_sources"])


def _get_live_bridge() -> Any:
    bridge = st.session_state.get("neo4j_bridge")
    if bridge is None:
        bridge = build_default_bridge(PROJECT_ROOT)
        st.session_state["neo4j_bridge"] = bridge
    if not getattr(bridge, "neo4j_connected", False):
        bridge.connect_neo4j()
    return bridge


def _render_health_panel(api_url: str, use_api: bool) -> None:
    if use_api:
        try:
            health = _http_json("GET", f"{api_url}/health")
            col1, col2 = st.columns(2)
            col1.metric("API Status", health.get("status", "unknown"))
            col2.metric("Neo4j Connected", "Yes" if health.get("neo4j_connected") else "No")
            st.caption(f"Temporal Root: `{health.get('temporal_root', '')}`")
            st.json(health.get("capabilities", {}))
            return
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            st.warning(f"FastAPI unreachable ({exc}); showing local bridge capabilities.")

    bridge = _get_live_bridge()
    neo4j_ok = bool(getattr(bridge, "neo4j_connected", False))
    st.metric("Neo4j Connected (Local)", "Yes" if neo4j_ok else "No")
    if getattr(bridge, "last_error", None):
        st.caption(f"Neo4j error: `{bridge.last_error}`")
    st.json(bridge.capabilities())


def _render_hybrid_query_response(resp: dict[str, Any]) -> None:
    mode = resp.get("retrieval_mode", "unknown")
    elapsed = float(resp.get("elapsed_ms", 0.0) or 0.0)
    neo4j_ok = bool(resp.get("neo4j_connected", False))
    warnings = resp.get("warnings") or []
    hits = resp.get("hits") or []
    tables = resp.get("tables") or []
    figures = resp.get("figures") or []

    st.caption(
        f"Mode: **{mode}** | Elapsed: **{elapsed:.2f} ms** | "
        f"Neo4j: **{'connected' if neo4j_ok else 'disconnected'}**"
    )
    for warn in warnings:
        st.warning(str(warn))

    if not hits:
        st.info("No hits returned.")
        return

    table_rows = [
        {
            "doc_id": h.get("doc_id"),
            "source": h.get("source"),
            "score": h.get("score"),
            "timestamp": h.get("timestamp"),
            "content": h.get("content"),
        }
        for h in hits
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    for tbl in tables:
        cols = tbl.get("columns") or []
        rows = tbl.get("rows") or []
        if cols and rows:
            st.markdown(f"#### {tbl.get('title', 'Comparison Table')}")
            st.dataframe([dict(zip(cols, r)) for r in rows], width="stretch", hide_index=True)
            if tbl.get("caption"):
                st.caption(str(tbl["caption"]))

    for fig in figures:
        series = fig.get("series") or []
        if not series:
            continue
        st.markdown(f"#### {fig.get('title', 'Figure')}")
        chart_rows = {
            str(item.get("doc_id", idx)): float(item.get("score", 0.0) or 0.0)
            for idx, item in enumerate(series)
        }
        st.bar_chart(chart_rows)
        if fig.get("caption"):
            st.caption(str(fig["caption"]))

    with st.expander("Hit metadata & score breakdown", expanded=False):
        st.json(
            [
                {"doc_id": h.get("doc_id"), "metadata": h.get("metadata") or {}}
                for h in hits
            ]
        )


def _render_temporal_tab(session_id: str, cfg: dict[str, Any]) -> None:
    st.subheader("Temporal Hybrid GraphRAG Query & Evolution")
    _render_health_panel(cfg["api_url"], cfg["use_api"])

    st.divider()
    query = st.text_input(
        "Research Query",
        value="How has multimodal retrieval-augmented summarization evolved with temporal graphs?",
    )
    rel_types = st.multiselect(
        "Neo4j Relationship Filter (optional)",
        options=["CITES", "EXTENDS", "IMPROVES", "USES"],
        default=[],
    )
    include_demo = st.checkbox("Include fallback/demo vector & graph seeds", value=False)

    if st.button("Run Hybrid Retrieval", type="primary"):
        payload: dict[str, Any] = {
            "query": query,
            "top_k": cfg["top_k"],
            "reference_year": cfg["reference_year"],
            "session_id": session_id,
            "rel_types": rel_types or None,
            "include_vector_demo": include_demo,
            "alpha_vector": cfg["alpha_vector"],
            "beta_graph": cfg["beta_graph"],
            "gamma_temporal": cfg["gamma_temporal"],
        }

        rendered = False
        if cfg["use_api"]:
            try:
                resp = _http_json("POST", f"{cfg['api_url']}/api/v1/query", payload=payload)
                st.success(f"Completed in {resp.get('elapsed_ms', 0)} ms via FastAPI router.")
                _render_hybrid_query_response(resp)
                rendered = True
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                st.warning(f"API query failed ({exc}); running local hook fallback.")

        if not rendered:
            seeds = (
                [
                    RetrievalHit(
                        doc_id="1706.03762",
                        content=f"Transformer context relevant to: {query}",
                        source="faiss_text",
                        score=0.82,
                        timestamp=2017.0,
                        metadata={"arxiv_id": "1706.03762", "demo": True},
                    ),
                    RetrievalHit(
                        doc_id="2510.23642",
                        content=f"Recent temporal/multimodal RAG evidence for: {query}",
                        source="faiss_text",
                        score=0.77,
                        timestamp=2025.0,
                        metadata={"arxiv_id": "2510.23642", "demo": True},
                    ),
                ]
                if include_demo
                else []
            )
            graph_seeds = (
                [
                    RetrievalHit(
                        doc_id="2510.23642",
                        content="Connected via CITES / EXTENDS temporal edges in Neo4j.",
                        source="neo4j",
                        score=0.90,
                        timestamp=2025.0,
                        metadata={"hop": 1, "demo": True},
                    )
                ]
                if include_demo
                else []
            )
            bundle = retrieve_temporal_context(
                query=query,
                seed_hits=seeds,
                graph_hits=graph_seeds,
                reference_year=cfg["reference_year"],
                top_k=cfg["top_k"],
            )
            fallback_resp = {
                "retrieval_mode": "demo_seeds" if include_demo else "empty",
                "elapsed_ms": round(float(getattr(bundle, "elapsed_ms", 0.0)), 2),
                "neo4j_connected": bool(getattr(bundle, "neo4j_connected", False)),
                "warnings": (
                    ["Running local fallback demo seeds because FastAPI was unavailable."]
                    if include_demo
                    else ["FastAPI unavailable and include_vector_demo is unchecked."]
                ),
                "hits": [
                    {
                        "doc_id": h.doc_id,
                        "content": h.content,
                        "source": h.source,
                        "score": round(h.score, 4),
                        "timestamp": h.timestamp,
                        "metadata": h.metadata,
                    }
                    for h in bundle.hits
                ],
            }
            _render_hybrid_query_response(fallback_resp)

    st.divider()
    st.subheader("Neo4j Citation / Neighbor Probe")
    doc_id = st.text_input("Paper / arXiv ID or Title", value="2510.23642")

    col_probe, col_reconn = st.columns([3, 1])
    with col_reconn:
        if st.button("Reconnect Neo4j", width="stretch"):
            st.session_state.pop("neo4j_bridge", None)
            bridge = _get_live_bridge()
            st.toast("Neo4j reconnected." if bridge.neo4j_connected else f"Neo4j error: {bridge.last_error}")

    with col_probe:
        probe_clicked = st.button("Inspect Neighbors", width="stretch")

    if probe_clicked:
        target_id = doc_id.strip()
        if cfg["use_api"]:
            try:
                query_params: dict[str, Any] = {"doc_id": target_id, "limit": 10}
                if rel_types:
                    query_params["rel_types"] = rel_types
                qs = urllib.parse.urlencode(query_params, doseq=True)
                neighbor_resp = _http_json(
                    "GET",
                    f"{cfg['api_url']}/api/v1/graph/neighbors?{qs}",
                )
                if neighbor_resp.get("neo4j_connected"):
                    st.json(neighbor_resp)
                    return
                st.warning("FastAPI returned neo4j_connected=false; retrying with local Neo4j bridge.")
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                st.warning(f"API neighbor probe failed ({exc}); using local Neo4j bridge.")

        bridge = _get_live_bridge()
        rel_tuple = tuple(rel_types) if rel_types else None
        neighbors = (
            bridge.get_neighbors(target_id, limit=10, rel_types=rel_tuple)
            if bridge.neo4j_connected
            else []
        )
        payload = {
            "doc_id": target_id,
            "neo4j_connected": bool(bridge.neo4j_connected),
            "neighbors": neighbors,
            "note": (
                "Connected via local Streamlit Neo4j bridge."
                if bridge.neo4j_connected
                else f"Neo4j client not connected: {getattr(bridge, 'last_error', None) or 'unknown error'}"
            ),
        }
        st.json(payload)


def main() -> None:
    st.set_page_config(page_title="Papeer — Temporal Hybrid GraphRAG", layout="wide")
    st.title("Papeer — Temporal Hybrid GraphRAG Workbench")

    store = get_store()
    session_id, cfg = _render_sidebar(store)
    session_meta = store.get_session(session_id)
    st.caption(f"Active session: **{session_meta['title']}** (`{session_id}`)")

    tab_chat, tab_summary, tab_temporal, tab_artifacts = st.tabs(
        ["Session Chat & PDFs", "Summary & Advancements", "Temporal GraphRAG", "Workspace Artifacts"]
    )

    with tab_chat:
        _render_chat_tab(store, session_id)

    with tab_summary:
        _render_summary_evolution_tab(store, session_id, cfg["reference_year"])

    with tab_temporal:
        _render_temporal_tab(session_id, cfg)

    with tab_artifacts:
        graph_img = PROJECT_ROOT / "graph.png"
        if graph_img.exists():
            st.image(str(graph_img), caption="Existing LangGraph Topology (`graph.png`)")
        docs_dir = PROJECT_ROOT / "documents"
        pdfs = sorted(p.name for p in docs_dir.glob("*.pdf")) if docs_dir.exists() else []
        st.write("**Documents in `documents/`:**", pdfs or "None")
        eval_file = PROJECT_ROOT / "eval_results.json"
        st.write("**Evaluation artifact present:**", eval_file.exists())


if __name__ == "__main__":
    main()