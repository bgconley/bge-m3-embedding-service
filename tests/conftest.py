from __future__ import annotations

import sys
from types import SimpleNamespace


class DummyBGEM3FlagModel:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        return {}


sys.modules.setdefault(
    "FlagEmbedding",
    SimpleNamespace(BGEM3FlagModel=DummyBGEM3FlagModel),
)

