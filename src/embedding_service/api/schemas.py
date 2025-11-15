from __future__ import annotations

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, ConfigDict


TextInput = Union[str, List[str]]


class NativeEmbedOptions(BaseModel):
    """Options for the TEI-like /embed endpoint."""

    model_config = ConfigDict(extra="allow")

    truncate: Literal["none", "start", "end"] = Field(
        "end",
        description="Truncation strategy for long inputs.",
    )


class NativeEmbedRequest(BaseModel):
    """Request body for the TEI-like /embed endpoint."""

    inputs: TextInput
    options: Optional[NativeEmbedOptions] = None


class NativeEmbedding(BaseModel):
    """Single dense embedding in TEI-like format."""

    embedding: List[float]
    dim: int = 1024


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class OpenAIEmbeddingRequest(BaseModel):
    """Request body for OpenAI-style /v1/embeddings (dense)."""

    model: str
    input: TextInput
    encoding_format: Literal["float", "base64"] = "float"


class OpenAIEmbeddingObject(BaseModel):
    index: int
    embedding: Union[List[float], str]
    object: str = "embedding"


class OpenAIEmbeddingResponse(BaseModel):
    data: List[OpenAIEmbeddingObject]
    model: str
    object: str = "list"
    usage: Usage


class SparseEmbeddingRequest(BaseModel):
    """Request body for sparse /v1/embeddings/sparse."""

    model: str
    input: TextInput


class SparseEmbeddingObject(BaseModel):
    index: int
    indices: List[int]
    values: List[float]
    object: str = "sparse-embedding"


class SparseEmbeddingResponse(BaseModel):
    data: List[SparseEmbeddingObject]
    model: str
    object: str = "list"


class ColbertEmbeddingRequest(BaseModel):
    """Request body for ColBERT /v1/embeddings/colbert."""

    model: str
    input: TextInput


class ColbertEmbeddingObject(BaseModel):
    index: int
    vectors: List[List[float]]
    object: str = "colbert-embedding"


class ColbertEmbeddingResponse(BaseModel):
    data: List[ColbertEmbeddingObject]
    model: str
    object: str = "list"
