from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the embedding service."""

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    host: str = "127.0.0.1"
    port: int = 9000

    model_id: str = "BAAI/bge-m3"
    device: str = "mps"
    use_fp16: bool = True

    max_batch_size: int = 32
    max_batch_tokens: int = 8192
    max_sequence_length_tokens: int = 8192

    logging_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""

    return Settings()
