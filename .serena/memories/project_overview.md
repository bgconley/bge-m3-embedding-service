# Project Overview: bge-m3-custom

## Purpose
- Implement a local embedding service for the BAAI/bge-m3 model using FlagEmbedding and FastAPI.
- Target Apple Silicon macOS laptops with Metal (MPS) acceleration.
- Expose TEI/OpenAI-compatible HTTP APIs for dense, sparse/lexical, and ColBERT-style embeddings.
- Serve as a canonical, local embedding backend for downstream RAG and search components.

Canonical specifications:
- App spec: `docs/app_spec_v1.json` (`document_type: app_spec`, version 1.0.0).
- Implementation plan: `docs/implementation_plan_v1.json` (`document_type: implementation_plan`, version 1.0.0).

## Tech Stack
- Language: Python 3.11 (virtual environment in `.venv`).
- Core libraries:
  - FastAPI + Uvicorn (HTTP service).
  - FlagEmbedding / `BGEM3FlagModel` (BGE-M3 embeddings).
  - Pydantic + pydantic-settings (config and schemas).
  - httpx (HTTP client; to be used in client library/tests).
  - qdrant-client (reference vector store integration).
  - python-dotenv (optional environment management).
- Platform: Apple Silicon macOS with Metal (MPS) for acceleration.

## Current Structure (high level)
- `src/embedding_service/`
  - `api/`: FastAPI application and routing (currently `app.py` with `/healthz`).
  - `core/`: BGEM3 model wrapper (`model.py`).
  - `config/`: Settings and environment-driven configuration (`settings.py`).
  - `__main__.py`: Uvicorn entrypoint using Settings.
- `src/clients/`: Placeholder for EmbeddingClient implementation (P4).
- `src/integrations/qdrant/`: Placeholder for Qdrant ingestion/query scripts (P4).
- `tests/`: Placeholder for unit and integration tests (P5).
- `docs/`: Canonical JSON specs (`app_spec_v1.json`, `implementation_plan_v1.json`).

## Implementation Phases (from implementation_plan_v1)
- P1: Environment setup (Python 3.11 venv, dependencies, basic structure).
- P2: Configuration system, BGEM3 model loader, FastAPI skeleton (completed).
- P3: HTTP schemas and dense/sparse/ColBERT endpoints.
- P4: Client library and Qdrant reference integrations.
- P5: Testing, performance tuning, logging/metrics, and documentation.
