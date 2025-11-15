# Suggested Commands

These commands are intended for day-to-day development in the `bge-m3-custom` project. Run them from the project root.

## Environment Setup
- Create virtualenv (already done, but for reference):
  - `python3.11 -m venv .venv`
- Activate virtualenv (macOS/Linux):
  - `source .venv/bin/activate`
- Install dependencies:
  - `pip install -r requirements.txt`

## Running the Service
- Run the FastAPI app via module entrypoint (preferred):
  - `python -m embedding_service`
- Run via Uvicorn directly:
  - `uvicorn embedding_service.api.app:app --host 127.0.0.1 --port 9000`

## Health Check
- Verify the service is up:
  - `curl http://127.0.0.1:9000/healthz`

## Future Testing Commands (P5)
Once tests are added, typical commands will look like:
- Run all tests:
  - `pytest -q`
- Run tests for a specific module or feature:
  - `pytest tests/embedding_service/api/test_embeddings.py`

## Qdrant / Integration (P4+)
When Qdrant integrations and the EmbeddingClient are implemented, expected patterns will include:
- Running dense ingestion demo (placeholder):
  - `python -m integrations.qdrant.dense_ingest`
- Running sparse ingestion demo (placeholder):
  - `python -m integrations.qdrant.sparse_ingest`

## Utilities
- Show installed versions inside the venv:
  - `python -V`
  - `pip list`
- Format imports / check code style (once a formatter/linter is chosen):
  - e.g., `ruff check .` or `black .` (TBD for this project).

As the project matures (P3–P5), update this file with concrete test, benchmark, and integration commands.
