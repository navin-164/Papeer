"""Per-session CLIP visual vector store for figures and rendered tables.

Stores 512-dim `openai/clip-vit-base-patch32` embeddings in dedicated Qdrant
collections (`papeer_<session_id>_clip512`) so the existing 384-dim text
collections (`*_hf384`) remain completely untouched.
"""

from __future__ import annotations

import os
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

CLIP_MODEL_ID = os.getenv("CLIP_MODEL_ID", "openai/clip-vit-base-patch32")
CLIP_DIM = 512


def visual_collection_name(session_id: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_]+", "_", session_id).strip("_") or "default"
    return f"papeer_{safe_id}_clip512"


@lru_cache(maxsize=1)
def _load_clip() -> tuple[Any, Any, str]:
    """Lazy-load CLIP model & processor once per process."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    model.eval()
    return model, processor, device


def _get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=60,
        check_compatibility=False,
    )


def ensure_visual_collection(client: QdrantClient, collection_name: str) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=CLIP_DIM, distance=Distance.COSINE),
        )


def embed_image(image_path: str | Path) -> list[float]:
    import torch
    from PIL import Image

    model, processor, device = _load_clip()
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats[0].detach().cpu().tolist()


def embed_text(query: str) -> list[float]:
    import torch

    model, processor, device = _load_clip()
    inputs = processor(text=[query], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats[0].detach().cpu().tolist()


def upsert_visual_artifacts(
    session_id: str,
    artifacts: list[dict[str, Any]],
) -> int:
    """Embed and upsert figure/table PNG artifacts into `papeer_<session_id>_clip512`.

    Each artifact dict expects:
      - image_path: str
      - artifact_type: "figure" | "table"
      - doc_id: str
      - page: int
      - caption: str (optional)
      - arxiv_id: str (optional)
      - year: int (optional)
    """
    if not artifacts:
        return 0

    client = _get_qdrant_client()
    col = visual_collection_name(session_id)
    ensure_visual_collection(client, col)

    points: list[PointStruct] = []
    for art in artifacts:
        img_path = Path(str(art.get("image_path") or ""))
        if not img_path.exists():
            continue
        vec = embed_image(img_path)
        payload = {
            "session_id": session_id,
            "doc_id": str(art.get("doc_id") or ""),
            "artifact_type": str(art.get("artifact_type") or "figure"),
            "image_path": str(img_path.resolve()),
            "page": int(art.get("page") or 0),
            "caption": str(art.get("caption") or ""),
            **({"arxiv_id": str(art["arxiv_id"])} if art.get("arxiv_id") else {}),
            **({"year": int(art["year"])} if isinstance(art.get("year"), (int, float)) else {}),
        }
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{img_path.resolve()}"))
        points.append(PointStruct(id=point_id, vector=vec, payload=payload))

    if not points:
        return 0

    client.upsert(collection_name=col, points=points)
    return len(points)


def search_visual_artifacts(
    session_id: str,
    query: str,
    top_k: int = 3,
    min_score: float = 0.18,
) -> list[dict[str, Any]]:
    """Search `papeer_<session_id>_clip512` using a natural-language query."""
    client = _get_qdrant_client()
    col = visual_collection_name(session_id)
    existing = {c.name for c in client.get_collections().collections}
    if col not in existing:
        return []

    query_vec = embed_text(query)
    hits = client.query_points(
        collection_name=col,
        query=query_vec,
        limit=top_k,
        with_payload=True,
    ).points

    results: list[dict[str, Any]] = []
    for pt in hits:
        score = float(pt.score or 0.0)
        if score < min_score:
            continue
        payload = dict(pt.payload or {})
        img_path = str(payload.get("image_path") or "")
        if not img_path or not Path(img_path).exists():
            continue
        results.append(
            {
                "artifact_type": payload.get("artifact_type", "figure"),
                "image_path": img_path,
                "page": payload.get("page", 0),
                "doc_id": payload.get("doc_id", ""),
                "caption": payload.get("caption", ""),
                "arxiv_id": payload.get("arxiv_id", ""),
                "score": round(score, 4),
            }
        )
    return results