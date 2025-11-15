# Style and Conventions

## Language and Frameworks
- Primary language: Python 3.11.
- Web framework: FastAPI with Uvicorn.
- Config and data validation: Pydantic v2 + pydantic-settings.

## Code Organization
- Service code lives under `src/embedding_service/`:
  - `config/` for configuration (settings, environment handling).
  - `core/` for model loading and core embedding logic.
  - `api/` for FastAPI app and route handlers.
- Client and integration code live under:
  - `src/clients/` for EmbeddingClient and other consumers.
  - `src/integrations/qdrant/` for Qdrant ingestion/query scripts.
- Tests are placed under `tests/` mirroring the `src/` structure where appropriate.

## Python Style
- Follow standard Python 3 guidelines (PEP 8) unless the project later adopts a stricter formatter.
- Use descriptive, multi-word variable and function names; avoid single-letter names except for very short scopes (e.g., simple comprehensions).
- Prefer explicit imports from project packages, e.g. `from embedding_service.config.settings import get_settings`.
- Use type hints consistently in new code:
  - Annotate function arguments and return types.
  - Use `from __future__ import annotations` where appropriate to avoid forward-reference issues.

## FastAPI Conventions
- Expose a `create_app()` function in the API module that wires configuration and dependencies, and define a module-level `app = create_app()` for Uvicorn.
- Keep endpoint functions small and focused:
  - Validate input using Pydantic models.
  - Delegate embedding logic to `core` (e.g., `BGEM3ModelWrapper`).
  - Translate core outputs into the exact JSON shapes defined in the app spec.

## Configuration Conventions
- Use `Settings` (pydantic-settings) to load configuration with environment variable overrides.
- Default values should match the canonical spec (e.g., host `127.0.0.1`, port `9000`, model_id `BAAI/bge-m3`, device `mps`, max sequence length 8192 tokens).
- Avoid accessing `os.environ` directly in business logic; go through `get_settings()`.

## Error Handling and Logging
- Raise clear, typed exceptions in `core` for significant failures (e.g., `ModelLoadError`).
- Let FastAPI handle HTTP error shaping, or explicitly return well-defined error responses in P3+.
- Logging strategy will be fleshed out in P5 but should aim for structured logs and clear error messages.

## Tests
- Prefer `pytest` with descriptive test names.
- Group tests by feature/endpoint and mirror `src/` packages where practical.
- Use httpx’s AsyncClient or TestClient for FastAPI integration tests.

These conventions may evolve as the project grows; new patterns should be documented here as they become established.
