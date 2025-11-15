# Configuration

Runtime configuration is managed by `embedding_service.config.settings.Settings` (pydantic-settings). All fields can be overridden via environment variables with prefix `EMBEDDING_`.

| Field | Env Var | Default | Description |
|-------|---------|---------|-------------|
| `host` | `EMBEDDING_HOST` | `127.0.0.1` | Bind address for the FastAPI server. |
| `port` | `EMBEDDING_PORT` | `9000` | HTTP port for Uvicorn. |
| `model_id` | `EMBEDDING_MODEL_ID` | `BAAI/bge-m3` | Hugging Face model identifier/path. |
| `device` | `EMBEDDING_DEVICE` | `mps` | Primary inference device (`mps`, `cpu`). |
| `use_fp16` | `EMBEDDING_USE_FP16` | `true` | Whether to run the model in FP16 when supported. |
| `max_batch_size` | `EMBEDDING_MAX_BATCH_SIZE` | `32` | Hard cap on batch size for requests. |
| `max_batch_tokens` | `EMBEDDING_MAX_BATCH_TOKENS` | `8192` | Approximate token budget per request (4 chars ≈ 1 token). |
| `max_sequence_length_tokens` | — | `8192` | Context window guard; not overridable today. |
| `logging_level` | `EMBEDDING_LOG_LEVEL` | `INFO` | Log level for structured request logs. |

Other env vars:

| Variable | Description |
|----------|-------------|
| `EMBEDDING_TIMEOUT_SECONDS` | Used by `EmbeddingClient` to control HTTP timeout (default 60s). |
| `QDRANT_URL` / `QDRANT_API_KEY` | Consumed by Qdrant integration helpers (default URL `http://127.0.0.1:6333`). |

`.env` in the project root can be used to store overrides; settings are cached so tests clear the cache via `get_settings.cache_clear()` when changing env vars.

## Recommended Settings

- **Interactive / low-latency:** `EMBEDDING_MAX_BATCH_SIZE=8`, `EMBEDDING_MAX_BATCH_TOKENS=4096` (keeps latency well below the 150 ms target).
- **Throughput-oriented:** `EMBEDDING_MAX_BATCH_SIZE=32`, `EMBEDDING_MAX_BATCH_TOKENS=8192` (default) works when latency can be ~150 ms with higher utilization.

Use `scripts/benchmark_embeddings.py` to validate these assumptions on your hardware and adjust accordingly.
