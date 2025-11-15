# bge-m3-custom Embedding Service

Local embedding service that wraps the `BAAI/bge-m3` model via FlagEmbedding and exposes TEI/OpenAI-compatible HTTP APIs for dense, sparse/lexical, and ColBERT multi-vector outputs. The service targets Apple Silicon (device=`mps`) and is the reference backend for downstream RAG/search components.

Canonical specs remain the source of truth:
- `docs/app_spec_v1.json` – complete application specification.
- `docs/implementation_plan_v1.json` – phased implementation plan.

Additional documentation produced in P5:
- `docs/api.md` – request/response schemas for every endpoint.
- `docs/config.md` – configuration/environment variables.
- `docs/runbook.md` – startup, shutdown, troubleshooting.

## Requirements & Environment Setup

- Apple Silicon MacBook Pro with Metal (MPS) support and Python 3.11.
- Optional: local Qdrant instance for integration demos.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Service

```bash
source .venv/bin/activate
python -m embedding_service
# or
uvicorn embedding_service.api.app:app --host 127.0.0.1 --port 9000
```

Health check:

```bash
curl http://127.0.0.1:9000/healthz
```

If `prometheus_client` is installed, `/metrics` exposes basic counters/histograms.

## Calling the Endpoints

Dense TEI-style `/embed`:

```bash
curl -X POST http://127.0.0.1:9000/embed \
  -H "Content-Type: application/json" \
  -d '{"inputs": ["text one", "text two"]}'
```

OpenAI-style dense `/v1/embeddings`:

```bash
curl -X POST http://127.0.0.1:9000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "BAAI/bge-m3", "input": ["hello"], "encoding_format": "float"}'
```

Sparse and ColBERT endpoints follow the same pattern:

```bash
curl -X POST http://127.0.0.1:9000/v1/embeddings/sparse \
  -H "Content-Type: application/json" \
  -d '{"model": "BAAI/bge-m3", "input": ["hello"]}'

curl -X POST http://127.0.0.1:9000/v1/embeddings/colbert \
  -H "Content-Type: application/json" \
  -d '{"model": "BAAI/bge-m3", "input": ["hello"]}'
```

## Python Embedding Client

```python
from clients.embedding_client import EmbeddingClient

client = EmbeddingClient()  # honors EMBEDDING_BASE_URL / MODEL_ID / TIMEOUT env vars
dense_vectors = client.embed_dense(["hello", "world"])
sparse = client.embed_sparse(["hello"])
colbert = client.embed_colbert(["hello"])
```

The client raises `EmbeddingClientError` on non-200 responses and is exercised by `tests/test_embedding_client.py`.

## Qdrant Reference Integrations

Dense helpers: `src/integrations/qdrant/dense_integration.py`  
Sparse helpers: `src/integrations/qdrant/sparse_integration.py`

Demo scripts (expect a Qdrant instance at `QDRANT_URL`, default `http://127.0.0.1:6333`):

```bash
python scripts/demo_qdrant_dense.py
python scripts/demo_qdrant_sparse.py
```

Each script uses the EmbeddingClient to ingest sample texts, create collections, upsert vectors, and run searches.

## Benchmarking

`scripts/benchmark_embeddings.py` measures latency for dense/sparse/ColBERT endpoints at batch sizes 1–32.

```bash
python scripts/benchmark_embeddings.py --mode dense
python scripts/benchmark_embeddings.py --mode sparse
```

Output includes per-batch latency and median across runs to help tune `EMBEDDING_MAX_BATCH_SIZE` and related settings.

## Testing

```bash
pytest
```

Test coverage includes:
- `tests/test_config.py` – environment overrides and batching guardrails.
- `tests/test_api_endpoints.py` – FastAPI/TestClient integration tests with stubbed models.
- `tests/test_embedding_client.py` – EmbeddingClient behavior using `httpx.MockTransport`.

These tests are the acceptance criteria for P5-T1 and run without downloading the real BGEM3 weights.
