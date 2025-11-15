from __future__ import annotations

from typing import Any, Dict, List, Tuple

from clients.embedding_client import EmbeddingClient
from integrations.qdrant.sparse_integration import (
    create_sparse_collection,
    get_qdrant_client,
    search_sparse,
    upsert_sparse,
)


def main() -> None:
    client = EmbeddingClient()
    qdrant = get_qdrant_client()

    collection_name = "bge_m3_sparse"
    create_sparse_collection(qdrant, collection_name)

    texts = [
        "Sparse lexical embeddings for Qdrant",
        "Token-based search using BGE-M3",
        "Combining dense and sparse retrieval",
    ]
    ids = [f"doc-{i}" for i in range(len(texts))]
    payloads: List[Dict[str, Any]] = [{"text": t} for t in texts]

    sparse_list = client.embed_sparse(texts)
    indices_list: List[List[int]] = [s["indices"] for s in sparse_list]
    values_list: List[List[float]] = [s["values"] for s in sparse_list]

    upsert_sparse(qdrant, collection_name, ids, indices_list, values_list, payloads)

    query = "lexical weights for search"
    query_sparse = client.embed_sparse([query])[0]
    results = search_sparse(
        qdrant,
        collection_name,
        query_sparse["indices"],
        query_sparse["values"],
        top_k=3,
    )

    for r in results:
        print(r["score"], r["payload"].get("text"))


if __name__ == "__main__":
    main()

