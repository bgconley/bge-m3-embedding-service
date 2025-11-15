from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from clients.embedding_client import EmbeddingClient, EmbeddingClientError


def _make_transport(response_json: Any, status_code: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=status_code, json=response_json)

    return httpx.MockTransport(handler)


def test_embed_dense_success():
    transport = _make_transport(
        {"data": [{"index": 0, "embedding": [0.0, 1.0]}]}
    )
    client = httpx.Client(transport=transport, base_url="http://test")
    embedding_client = EmbeddingClient(base_url="http://test", client=client)

    out = embedding_client.embed_dense(["hello"])
    assert out == [[0.0, 1.0]]


def test_embed_sparse_error_raises():
    transport = _make_transport({"detail": "boom"}, status_code=500)
    client = httpx.Client(transport=transport, base_url="http://test")
    embedding_client = EmbeddingClient(base_url="http://test", client=client)

    with pytest.raises(EmbeddingClientError):
        embedding_client.embed_sparse(["hello"])

