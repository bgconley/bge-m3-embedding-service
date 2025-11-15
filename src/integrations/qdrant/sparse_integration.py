from __future__ import annotations

import os
from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


def get_qdrant_client() -> QdrantClient:
    """Create a QdrantClient using environment configuration for sparse operations."""

    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    api_key = os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def create_sparse_collection(client: QdrantClient, collection_name: str) -> None:
    """Ensure a collection exists for sparse vectors.

    For recent Qdrant versions, sparse vectors can be added to a collection
    alongside dense vectors; here we create a simple collection if absent.
    """

    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=1,
            distance=qmodels.Distance.COSINE,
        ),
    )


def upsert_sparse(
    client: QdrantClient,
    collection_name: str,
    ids: List[str],
    indices_list: List[List[int]],
    values_list: List[List[float]],
    payloads: List[Dict[str, Any]],
) -> None:
    """Upsert sparse vectors into Qdrant.

    This uses Qdrant's sparse vector support via qmodels.SparseVector.
    """

    points: List[qmodels.PointStruct] = []
    for idx, point_id in enumerate(ids):
        sparse = qmodels.SparseVector(
            indices=indices_list[idx],
            values=values_list[idx],
        )
        points.append(
            qmodels.PointStruct(
                id=point_id,
                payload=payloads[idx],
                sparse_vectors={"text": sparse},
            )
        )

    client.upsert(collection_name=collection_name, points=points)


def search_sparse(
    client: QdrantClient,
    collection_name: str,
    indices: List[int],
    values: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Search using a sparse query vector."""

    query_sparse = qmodels.SparseVector(indices=indices, values=values)
    results = client.search(
        collection_name=collection_name,
        query_vector=None,
        query_sparse_vector=qmodels.NamedSparseVector(name="text", vector=query_sparse),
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
    "create_sparse_collection",
    "upsert_sparse",
    "search_sparse",
]

