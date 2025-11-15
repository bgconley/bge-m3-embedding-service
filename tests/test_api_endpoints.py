from __future__ import annotations

from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from embedding_service.api.app import app


class StubModel:
    def encode(
        self,
        texts: List[str],
        return_dense: bool,
        return_sparse: bool,
        return_colbert_vecs: bool,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if return_dense:
            out["dense_vecs"] = [[float(i) for i in range(4)] for _ in texts]
        if return_sparse:
            out["lexical_weights"] = [
                {"1": 0.1, "2": 0.2} for _ in texts
            ]
        if return_colbert_vecs:
            class FakeMatrix(list):
                def tolist(self):  # type: ignore[override]
                    return list(self)

            out["colbert_vecs"] = [
                FakeMatrix([[0.0, 1.0], [2.0, 3.0]]) for _ in texts
            ]
        return out


@pytest.fixture
def patched_client(monkeypatch):
    stub = StubModel()
    monkeypatch.setattr("embedding_service.api.app.get_model", lambda: stub)
    return TestClient(app)


def test_embed_endpoint(patched_client):
    resp = patched_client.post("/embed", json={"inputs": ["hello"]})
    assert resp.status_code == 200
    data = resp.json()
    assert data[0]["dim"] == 4
    assert len(data[0]["embedding"]) == 4


def test_openai_dense_endpoint(patched_client):
    resp = patched_client.post(
        "/v1/embeddings",
        json={"model": "BAAI/bge-m3", "input": ["hello"], "encoding_format": "float"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data"][0]["object"] == "embedding"
    assert len(body["data"][0]["embedding"]) == 4


def test_sparse_endpoint(patched_client):
    resp = patched_client.post(
        "/v1/embeddings/sparse",
        json={"model": "BAAI/bge-m3", "input": ["hello"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data"][0]["indices"] == [1, 2]
    assert body["data"][0]["values"] == [0.1, 0.2]


def test_colbert_endpoint(patched_client):
    resp = patched_client.post(
        "/v1/embeddings/colbert",
        json={"model": "BAAI/bge-m3", "input": ["hello"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data"][0]["vectors"][0] == [0.0, 1.0]
