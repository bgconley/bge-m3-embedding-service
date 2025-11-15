# Task Completion Checklist

When you finish a coding task in this project, you should ideally:

1. **Verify environment and dependencies**
   - Ensure the Python 3.11 virtualenv `.venv` is active.
   - If you added or changed dependencies, update `requirements.txt` and reinstall in the venv.

2. **Run relevant tests** (once tests exist in P5)
   - Run targeted tests for the area you changed (e.g., endpoint or module-specific tests).
   - Run broader suites as appropriate (e.g., all tests under `tests/` when touching cross-cutting logic).
   - Example (future): `pytest -q` or `pytest tests/embedding_service/api/test_embeddings.py`.

3. **Run local service checks**
   - Start the FastAPI app via Uvicorn using the project entrypoint:
     - `python -m embedding_service` (from project root with `.venv` active), or
     - `uvicorn embedding_service.api.app:app --host 127.0.0.1 --port 9000`.
   - Confirm basic health:
     - `curl http://127.0.0.1:9000/healthz` returns `{"status":"ok"}`.
   - For endpoint changes (P3+), hit the relevant endpoints with small sample requests to confirm behavior.

4. **Linting/formatting**
   - For now, follow standard Python style; a formal formatter/linter (e.g., Ruff, Black) can be added later.
   - Manually ensure imports are correct and unused imports removed.

5. **Update documentation**
   - If your changes affect behavior or interfaces, update `README.md` and/or add docs under `docs/`.
   - Keep the implementation aligned with `docs/app_spec_v1.json` and `docs/implementation_plan_v1.json`.

6. **Record important decisions**
   - For non-trivial design decisions, update project documentation and/or ask the assistant to store a memory entry so the canonical spec remains accurate.

This checklist is intentionally lightweight and should be refined once testing and observability are fully implemented in P5.
