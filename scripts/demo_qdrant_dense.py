from __future__ import annotations

from typing import Any, Dict, List

from clients.embedding_client import EmbeddingClient
from integrations.qdrant.dense_integration import (
    create_dense_collection,
    get_qdrant_client,
    search_dense,
    upsert_dense,
)


def main() -> None:
    client = EmbeddingClient()
    qdrant = get_qdrant_client()

    collection_name = "bge_m3_dense"
    create_dense_collection(qdrant, collection_name, dim=1024)

    texts = [
        "Local BGE-M3 embedding service",
        "Integrating dense embeddings into Qdrant",
        "ColBERT-style multi-vector retrieval",
    ]
    ids = [f"doc-{i}" for i in range(len(texts))]
    payloads: List[Dict[str, Any]] = [{"text": t} for t in texts]

    vectors = client.embed_dense(texts)
    upsert_dense(qdrant, collection_name, ids, vectors, payloads)

    query = "How do I store dense embeddings in Qdrant?"
    query_vec = client.embed_dense([query])[0]
    results = search_dense(qdrant, collection_name, query_vec, top_k=3)

    for r in results:
        print(r["score"], r["payload"].get("text"))


if __name__ == "__main__":
    main()

