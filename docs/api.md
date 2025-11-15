# API Reference

> Canonical JSON schema lives in `app_spec_v1.json`. This document summarizes the implemented endpoints for quick reference.

## Health Check

- `GET /healthz` → `{"status": "ok"}`

## TEI-style Native Dense Endpoint

- `POST /embed`
  - Request: `{"inputs": "string" | ["string", ...], "options": {"truncate": "none|start|end"}}`
  - Response: `[{ "embedding": [float], "dim": 1024 }]`

## OpenAI-Compatible Dense Endpoint

- `POST /v1/embeddings`
  - Request: `{"model": "BAAI/bge-m3", "input": "string" | ["string"], "encoding_format": "float|base64"}`
  - Response:
    ```json
    {
      "data": [
        {"index": 0, "embedding": [float] or "base64", "object": "embedding"}
      ],
      "model": "BAAI/bge-m3",
      "object": "list",
      "usage": {"prompt_tokens": int, "total_tokens": int}
    }
    ```

## Sparse / Lexical Endpoint

- `POST /v1/embeddings/sparse`
  - Request: `{"model": "BAAI/bge-m3", "input": "string" | ["string"]}`
  - Response:
    ```json
    {
      "data": [
        {"index": 0, "indices": [int], "values": [float], "object": "sparse-embedding"}
      ],
      "model": "BAAI/bge-m3",
      "object": "list"
    }
    ```

## ColBERT Multi-Vector Endpoint

- `POST /v1/embeddings/colbert`
  - Request: `{"model": "BAAI/bge-m3", "input": "string" | ["string"]}`
  - Response:
    ```json
    {
      "data": [
        {"index": 0, "vectors": [[float, ...], ...], "object": "colbert-embedding"}
      ],
      "model": "BAAI/bge-m3",
      "object": "list"
    }
    ```

## Metrics (optional)

If `prometheus_client` is installed:
- `GET /metrics` → Prometheus exposition format with counters/histograms for each endpoint.

