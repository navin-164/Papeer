# Temporal Hybrid GraphRAG Integration (`papeer` + `temporal_graphrag`)

This guide summarizes how `temporal_graphrag` is bridged into the `papeer` (`graph_rag_2`) codebase using a non-breaking adapter pattern, Python 3.14.5 (`.venv-2` via `uv`), local Neo4j Desktop, and zero-cost APIs.

## Architecture Overview

- **`backend/temporal_graphrag_bridge.py`**: Isolates imports from the sibling `temporal_graphrag/src` tree, reports capability flags, manages `Neo4jClient` initialization, and runs hybrid score fusion (`alpha_vector`, `beta_graph`, `gamma_temporal` with exponential decay).
- **`backend/rag_graph_temporal_hook.py`**: Builds the default bridge from environment overrides and formats ranked `RetrievalHit` items into citation blocks.
- **`backend/rag_graph_integration.py`**: Provides `augment_rag_state(...)` so `backend/rag_graph.py` (`generate_answer_node`) can inject temporal GraphRAG evidence without altering LangGraph tool-calling or SQLite checkpointing.
- **`api/main.py`**, **`api/routers/query.py`**, **`api/schemas/query.py`**: Exposes `/health`, `/api/v1/capabilities`, `/api/v1/query`, and `/api/v1/graph/neighbors`.
- **`app.py`**: Streamlit workbench with a **Temporal GraphRAG** tab (FastAPI-backed with local hook fallback) and **Workspace Artifacts** tab.

## Environment & Neo4j Setup

Set these in `.env` (kept out of Git):

```env
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
TEMPORAL_GRAPHRAG_ROOT=E:\DA_Classes\semester 4\Project Phase 2\temporal_graphrag
VECTOR_INDEX_DIR=E:\DA_Classes\semester 4\Project Phase 2\temporal_graphrag\vector_index
HF_HOME=E:\hf_cache