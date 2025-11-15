from __future__ import annotations

import os

import pytest
from fastapi import HTTPException

from embedding_service.config.settings import get_settings
from embedding_service.api import app as api_module


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("EMBEDDING_HOST", "0.0.0.0")
    monkeypatch.setenv("EMBEDDING_PORT", "9100")
    monkeypatch.setenv("EMBEDDING_MODEL_ID", "custom-model")

    settings = get_settings()
    assert settings.host == "0.0.0.0"
    assert settings.port == 9100
    assert settings.model_id == "custom-model"


def test_enforce_limits_errors(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("EMBEDDING_MAX_BATCH_TOKENS", "2")
    settings = get_settings()

    with pytest.raises(HTTPException):
        api_module._enforce_limits(["a", "b"])

    with pytest.raises(HTTPException):
        api_module._enforce_limits(["a" * (settings.max_batch_tokens * 4 + 10)])

