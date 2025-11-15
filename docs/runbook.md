# Runbook

## Startup

1. Ensure Python 3.11 virtualenv is active (`source .venv/bin/activate`).
2. Confirm dependencies are installed (`pip install -r requirements.txt`).
3. (Optional) Set environment variables (see `docs/config.md`) or create a `.env`.
4. Launch the service:
   ```bash
   python -m embedding_service
   # or
   uvicorn embedding_service.api.app:app --host 127.0.0.1 --port 9000
   ```
5. Verify health: `curl http://127.0.0.1:9000/healthz`.
6. Run smoke tests with `pytest` or issue sample embedding requests.

## Shutdown

1. Stop traffic (if proxied) or cancel running scripts.
2. Terminate Uvicorn (`Ctrl+C`) or stop the supervisor.
3. Ensure no embeddings are being generated; logs should quiet down.

## Troubleshooting

| Symptom | Checks / Fixes |
|---------|----------------|
| **Model fails to load / ModuleNotFoundError** | Confirm `FlagEmbedding` is installed and the virtualenv is active. Reinstall requirements. |
| **`device='mps'` errors** | Verify macOS version supports Metal; consider setting `EMBEDDING_DEVICE=cpu` temporarily. Reboot if other GPU-heavy processes are running. |
| **`HTTP 400` batch errors** | Requests exceeded `max_batch_size` or `max_batch_tokens`. Adjust env vars or reduce input size. |
| **High latency / >150 ms** | Run `scripts/benchmark_embeddings.py --mode dense` to capture actual latency. Tune `EMBEDDING_MAX_BATCH_SIZE` and `EMBEDDING_MAX_BATCH_TOKENS`. Ensure no other MPS workloads are running. |
| **Qdrant integration failures** | Confirm `QDRANT_URL` and credentials. Use `qdrant-client` CLI to verify connectivity. Run demo scripts for dense/sparse ingestion to validate flow. |
| **Metrics unavailable** | Install `prometheus_client` and restart the service. Check `/metrics` endpoint. |

## Operational Tips

- Logs are JSON-formatted with `event`, `path`, `status`, `latency_ms`, and `batch_size` for each request plus aggregate entries from middleware.
- `/metrics` exposes counters/histograms when Prometheus client libraries are installed; scrape from a local Prometheus or curl for quick inspection.
- Integration tests (`pytest`) run against stubbed models and do not require downloading BGE-M3 weights, making them useful for CI smoke checks.
- Benchmark script plus Qdrant demos provide reproducible workflows for performance tuning and integration validation.
