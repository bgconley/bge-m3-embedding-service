from __future__ import annotations

import uvicorn

from embedding_service.config.settings import get_settings
from embedding_service.api.app import app


def main() -> None:
    settings = get_settings()
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":  # pragma: no cover
    main()
