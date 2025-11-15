from __future__ import annotations

import os
from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


def get_qdrant_client() -> QdrantClient:
    """Create a QdrantClient using environment configuration.

    QDRANT_URL (default: http://127.0.0.1:6333)
    QDRANT_API_KEY (optional)
    """

    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    api_key = os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def create_dense_collection(
    client: QdrantClient,
    collection_name: str,
    dim: int = 1024,
) -> None:
    """Create a dense collection if it does not exist."""

    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=dim,
            distance=qmodels.Distance.COSINE,
        ),
    )


def upsert_dense(
    client: QdrantClient,
    collection_name: str,
    ids: List[str],
    vectors: List[List[float]],
    payloads: List[Dict[str, Any]],
) -> None:
    """Upsert dense vectors and payloads into Qdrant."""

    points = [
        qmodels.PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
        for i in range(len(ids))
    ]
    client.upsert(collection_name=collection_name, points=points)


def search_dense(
    client: QdrantClient,
    collection_name: str,
    vector: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Perform a dense k-NN search and return results."""

    results = client.search(
        collection_name=collection_name,
        query_vector=vector,
        limit=top_k,
    )
    return [
        {
            "id": r.id,
            "score": r.score,
            "payload": r.payload,
        }
        for r in results
    ]


__all__ = [
    "get_qdrant_client",
    "create_dense_collection",
    "upsert_dense",
    "search_dense",
]

