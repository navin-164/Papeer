"""Unified evaluation and verification runner for the merged papeer project.

Runs the existing `evaluate.py` baseline if present and prints a concise JSON
summary of bridge capabilities, Neo4j connectivity, and sample temporal-decay
fusion metrics without requiring paid APIs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT)
from backend.rag_graph_temporal_hook import (  # noqa: E402
    build_default_bridge,
    retrieve_temporal_context,
)
from backend.temporal_graphrag_bridge import RetrievalHit  # noqa: E402


def _run_legacy_evaluate(timeout_s: int = 300) -> dict[str, Any]:
    """Execute `evaluate.py` as a subprocess and capture exit status."""
    eval_script = PROJECT_ROOT / "evaluate.py"
    if not eval_script.exists():
        return {"present": False, "skipped": True}

    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(eval_script)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_s = round(time.perf_counter() - started, 2)
    return {
        "present": True,
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-10:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-10:]),
    }


def _run_bridge_check(reference_year: float, top_k: int) -> dict[str, Any]:
    """Verify bridge import capabilities, Neo4j status, and hybrid fusion."""
    bridge = build_default_bridge(PROJECT_ROOT)
    try:
        neo4j_ok = bridge.connect_neo4j()
        caps = bridge.capabilities()
        seeds = [
            RetrievalHit(
                doc_id="1706.03762",
                content="Attention Is All You Need baseline reference.",
                source="faiss_text",
                score=0.88,
                timestamp=2017.0,
            ),
            RetrievalHit(
                doc_id="2510.23642",
                content="Temporal multimodal GraphRAG reference.",
                source="faiss_text",
                score=0.81,
                timestamp=2025.0,
            ),
        ]
        graph_seeds = [
            RetrievalHit(
                doc_id="2510.23642",
                content="Connected via temporal citation edge.",
                source="neo4j",
                score=0.92,
                timestamp=2025.0,
            )
        ]
        bundle = retrieve_temporal_context(
            query="temporal hybrid multimodal graphrag evaluation",
            bridge=bridge,
            seed_hits=seeds,
            graph_hits=graph_seeds,
            reference_year=reference_year,
            top_k=top_k,
        )
        return {
            "temporal_root": str(bridge.config.temporal_root),
            "vector_index_dir": str(bridge.config.vector_index_dir),
            "neo4j_connected": neo4j_ok,
            "capabilities": caps,
            "ranked_doc_ids": [h.doc_id for h in bundle.hits],
            "top_scores": [round(h.score, 4) for h in bundle.hits],
        }
    finally:
        bridge.close()


def main() -> None:
    """CLI entrypoint for `scripts/run_temporal_eval.py`."""
    parser = argparse.ArgumentParser(description="Run unified papeer + temporal_graphrag checks.")
    parser.add_argument("--reference-year", type=float, default=2026.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--skip-legacy-eval", action="store_true")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval_bridge_summary.json")
    args = parser.parse_args()

    report: dict[str, Any] = {
        "bridge_check": _run_bridge_check(reference_year=args.reference_year, top_k=args.top_k),
        "legacy_evaluate": (
            {"present": True, "skipped": True}
            if args.skip_legacy_eval
            else _run_legacy_evaluate()
        ),
    }

    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()