from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

from FlagEmbedding import BGEM3FlagModel

from embedding_service.config.settings import get_settings


class ModelLoadError(RuntimeError):
    """Raised when the BGEM3 model cannot be initialized."""


class BGEM3ModelWrapper:
    """Thin wrapper around BGEM3FlagModel.

    This wrapper centralizes configuration handling and provides a single
    encode() entrypoint matching the internal interface described in the
    canonical app spec.
    """

    def __init__(self) -> None:
        settings = get_settings()

        try:
            self._model = BGEM3FlagModel(
                settings.model_id,
                use_fp16=settings.use_fp16,
                device=settings.device,
            )
        except Exception as exc:  # pragma: no cover - surface as runtime error
            raise ModelLoadError(f"Failed to load BGEM3 model: {exc}") from exc

        self._max_sequence_length = settings.max_sequence_length_tokens

    @property
    def max_sequence_length(self) -> int:
        return self._max_sequence_length

    def encode(
        self,
        texts: List[str],
        return_dense: bool = True,
        return_sparse: bool = False,
        return_colbert_vecs: bool = False,
    ) -> Dict[str, Any]:
        """Encode a batch of texts using BGEM3.

        The flags determine which representations are returned. The concrete
        shapes follow the BGEM3FlagModel contract and the data model
        definitions in the canonical app spec.
        """

        if not texts:
            return {"dense_vecs": [], "lexical_weights": [], "colbert_vecs": []}

        # Simple length guard based on character count as a proxy for tokens.
        # This enforces an upper bound aligned with the 8192-token constraint
        # at the application level.
        for text in texts:
            if len(text) > self._max_sequence_length * 4:
                raise ValueError("Input text exceeds maximum allowed length")

        return self._model.encode(
            texts,
            return_dense=return_dense,
            return_sparse=return_sparse,
            return_colbert_vecs=return_colbert_vecs,
        )


@lru_cache(maxsize=1)
def get_model() -> BGEM3ModelWrapper:
    """Return a cached BGEM3ModelWrapper instance."""

    return BGEM3ModelWrapper()
