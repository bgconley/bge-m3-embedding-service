# Current Status: bge-m3-custom (P1–P5 Complete)

## Implementation Summary
- Environment: Python 3.11 virtualenv `.venv` at project root; dependencies from `requirements.txt` installed.
- Service core:
  - `Settings` in `src/embedding_service/config/settings.py` with env-driven config matching `docs/config.md` and app spec.
  - `BGEM3ModelWrapper` in `src/embedding_service/core/model.py` wrapping `BAAI/bge-m3` with MPS/CPU selection and a guard aligned with the 8192-token constraint.
- API layer (`src/embedding_service/api/app.py`):
  - Endpoints: `/healthz`, `/embed`, `/v1/embeddings`, `/v1/embeddings/sparse`, `/v1/embeddings/colbert`.
  - Uses Pydantic schemas from `api/schemas.py` and enforces `max_batch_size` / `max_batch_tokens` via `_enforce_limits`.
  - JSON logging middleware + optional Prometheus `/metrics` implemented.
- Client & integrations:
  - `EmbeddingClient` in `src/clients/embedding_client.py` providing `embed_dense`, `embed_sparse`, `embed_colbert` with env-configurable base URL/model/timeouts.
  - Qdrant helpers in `src/integrations/qdrant/dense_integration.py` and `sparse_integration.py` plus demo scripts under `scripts/`.
- Quality:
  - `tests/` contains unit/integration tests for config, endpoints (stubbed model), and client; `pytest` passes.
  - `scripts/benchmark_embeddings.py` benchmarks dense/sparse/ColBERT endpoints over various batch sizes.
- Documentation:
  - `README.md` updated with architecture, setup, run instructions, endpoint usage, client examples, Qdrant demos, benchmarking, and testing.
  - `docs/api.md`, `docs/config.md`, and `docs/runbook.md` capture API shapes, configuration, and operations/troubleshooting.

## How to Run
From project root:
```bash
source .venv/bin/activate
python -m embedding_service
# or: uvicorn embedding_service.api.app:app --host 127.0.0.1 --port 9000
```

Health check and example calls are documented in `README.md` and `docs/api.md`.
