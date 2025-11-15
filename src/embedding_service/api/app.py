from __future__ import annotations

import base64
import json
import logging
import time
from typing import Iterable, List, Optional

from fastapi import FastAPI, HTTPException, Request, Response, status

try:
    from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest
except ImportError:  # pragma: no cover - optional dependency
    Counter = Histogram = None  # type: ignore[assignment]

from embedding_service.config.settings import get_settings
from embedding_service.core.model import get_model
from embedding_service.api.schemas import (
    ColbertEmbeddingObject,
    ColbertEmbeddingRequest,
    ColbertEmbeddingResponse,
    NativeEmbedRequest,
    NativeEmbedding,
    OpenAIEmbeddingObject,
    OpenAIEmbeddingRequest,
    OpenAIEmbeddingResponse,
    SparseEmbeddingObject,
    SparseEmbeddingRequest,
    SparseEmbeddingResponse,
    Usage,
)

logger = logging.getLogger("embedding_service")

REQUEST_COUNTER = (
    Counter("embedding_requests_total", "Total embedding requests", ["endpoint"])
    if Counter is not None
    else None
)
LATENCY_HIST = (
    Histogram(
        "embedding_request_latency_seconds",
        "Embedding request latency in seconds",
        ["endpoint"],
    )
    if Histogram is not None
    else None
)


def _normalize_texts(value: Iterable[str] | str) -> List[str]:
    if isinstance(value, str):
        return [value]
    return list(value)


def _log_event(
    event: str,
    *,
    path: str,
    status: int,
    latency_ms: float,
    batch_size: Optional[int],
    error: Optional[str],
) -> None:
    payload = {
        "event": event,
        "path": path,
        "status": status,
        "latency_ms": round(latency_ms, 3),
    }
    if batch_size is not None:
        payload["batch_size"] = batch_size
    if error:
        payload["error"] = error
    logger.info(json.dumps(payload))


def _estimate_tokens(texts: List[str]) -> int:
    # Simple heuristic: assume ~4 characters per token on average.
    return sum(len(t) for t in texts) // 4


def _enforce_limits(texts: List[str]) -> None:
    settings = get_settings()
    if len(texts) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size {len(texts)} exceeds max_batch_size={settings.max_batch_size}",
        )

    approx_tokens = _estimate_tokens(texts)
    if approx_tokens > settings.max_batch_tokens:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Approximate token count {approx_tokens} exceeds "
                f"max_batch_tokens={settings.max_batch_tokens}"
            ),
        )


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=settings.logging_level, format="%(message)s")

    app = FastAPI(
        title="BGE-M3 Embedding Service",
        description="Local embedding service for BAAI/bge-m3 using FlagEmbedding",
        version="1.0.0",
    )

    @app.middleware("http")
    async def logging_middleware(request: Request, call_next):
        start = time.perf_counter()
        status_code = 500
        error: Optional[str] = None
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except HTTPException as exc:
            status_code = exc.status_code
            if isinstance(exc.detail, str):
                error = exc.detail
            else:
                error = json.dumps(exc.detail)
            raise
        except Exception as exc:  # pragma: no cover
            error = str(exc)
            raise
        finally:
            latency_ms = (time.perf_counter() - start) * 1000
            batch_size = getattr(request.state, "batch_size", None)
            _log_event(
                "http_request",
                path=request.url.path,
                status=status_code,
                latency_ms=latency_ms,
                batch_size=batch_size,
                error=error,
            )
            if REQUEST_COUNTER is not None:
                REQUEST_COUNTER.labels(endpoint=request.url.path).inc()
            if LATENCY_HIST is not None:
                LATENCY_HIST.labels(endpoint=request.url.path).observe(latency_ms / 1000.0)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    if REQUEST_COUNTER is not None:
        @app.get("/metrics")
        def metrics() -> Response:
            data = generate_latest()
            return Response(content=data, media_type=CONTENT_TYPE_LATEST)

    @app.post("/embed", response_model=list[NativeEmbedding])
    async def embed_native(body: NativeEmbedRequest, request: Request) -> list[NativeEmbedding]:
        texts = _normalize_texts(body.inputs)
        _enforce_limits(texts)
        request.state.batch_size = len(texts)
        start = time.perf_counter()

        model = get_model()
        out = model.encode(
            texts,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense_vecs = out.get("dense_vecs", [])
        latency_ms = (time.perf_counter() - start) * 1000
        _log_event(
            "embed_native",
            path="/embed",
            status=status.HTTP_200_OK,
            latency_ms=latency_ms,
            batch_size=len(texts),
            error=None,
        )
        return [NativeEmbedding(embedding=[float(x) for x in vec], dim=len(vec)) for vec in dense_vecs]

    @app.post("/v1/embeddings", response_model=OpenAIEmbeddingResponse)
    async def embed_openai_dense(body: OpenAIEmbeddingRequest, request: Request) -> OpenAIEmbeddingResponse:
        texts = _normalize_texts(body.input)
        _enforce_limits(texts)
        request.state.batch_size = len(texts)

        if body.encoding_format not in ("float", "base64"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="encoding_format must be 'float' or 'base64'",
            )

        model = get_model()
        start = time.perf_counter()
        out = model.encode(
            texts,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense_vecs = out.get("dense_vecs", [])

        data: list[OpenAIEmbeddingObject] = []
        for idx, vec in enumerate(dense_vecs):
            if body.encoding_format == "base64":
                import numpy as np

                arr = np.asarray(vec, dtype="float32")
                embedding: list[float] | str = base64.b64encode(arr.tobytes()).decode("ascii")
            else:
                embedding = [float(x) for x in vec]

            data.append(
                OpenAIEmbeddingObject(
                    index=idx,
                    embedding=embedding,
                )
            )

        approx_tokens = _estimate_tokens(texts)
        usage = Usage(prompt_tokens=approx_tokens, total_tokens=approx_tokens)

        latency_ms = (time.perf_counter() - start) * 1000
        _log_event(
            "embed_openai_dense",
            path="/v1/embeddings",
            status=status.HTTP_200_OK,
            latency_ms=latency_ms,
            batch_size=len(texts),
            error=None,
        )

        return OpenAIEmbeddingResponse(
            data=data,
            model=body.model,
            usage=usage,
        )

    @app.post("/v1/embeddings/sparse", response_model=SparseEmbeddingResponse)
    async def embed_sparse(body: SparseEmbeddingRequest, request: Request) -> SparseEmbeddingResponse:
        texts = _normalize_texts(body.input)
        _enforce_limits(texts)
        request.state.batch_size = len(texts)

        model = get_model()
        start = time.perf_counter()
        out = model.encode(
            texts,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        lexical_list = out.get("lexical_weights", [])

        data: list[SparseEmbeddingObject] = []
        for idx, weights in enumerate(lexical_list):
            indices: list[int] = []
            values: list[float] = []
            for token_id, weight in weights.items():
                try:
                    indices.append(int(token_id))
                    values.append(float(weight))
                except (TypeError, ValueError):
                    continue

            data.append(
                SparseEmbeddingObject(
                    index=idx,
                    indices=indices,
                    values=values,
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000

        response = SparseEmbeddingResponse(
            data=data,
            model=body.model,
        )

        _log_event(
            "embed_sparse",
            path="/v1/embeddings/sparse",
            status=status.HTTP_200_OK,
            latency_ms=latency_ms,
            batch_size=len(texts),
            error=None,
        )
        return response

    @app.post("/v1/embeddings/colbert", response_model=ColbertEmbeddingResponse)
    async def embed_colbert(body: ColbertEmbeddingRequest, request: Request) -> ColbertEmbeddingResponse:
        texts = _normalize_texts(body.input)
        _enforce_limits(texts)
        request.state.batch_size = len(texts)

        model = get_model()
        start = time.perf_counter()
        out = model.encode(
            texts,
            return_dense=False,
            return_sparse=False,
            return_colbert_vecs=True,
        )
        colbert_vecs = out.get("colbert_vecs", [])

        data: list[ColbertEmbeddingObject] = []
        for idx, mat in enumerate(colbert_vecs):
            vectors = [[float(x) for x in row] for row in mat.tolist()]
            data.append(
                ColbertEmbeddingObject(
                    index=idx,
                    vectors=vectors,
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000

        response = ColbertEmbeddingResponse(
            data=data,
            model=body.model,
        )

        _log_event(
            "embed_colbert",
            path="/v1/embeddings/colbert",
            status=status.HTTP_200_OK,
            latency_ms=latency_ms,
            batch_size=len(texts),
            error=None,
        )
        return response

    return app


app = create_app()
