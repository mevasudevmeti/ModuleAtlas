from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ModuleAtlas API"
    environment: str = "local"

    llm_provider: str = "mock"

    rag_provider: str = "ollama"
    ollama_model: str = "qwen2.5:3b"
    ollama_port: int = Field(default=11434, ge=1, le=65535)
    ollama_timeout_seconds: float = Field(default=90, gt=0)
    context_tokens: int = Field(default=8192, ge=2048, le=32768)
    answer_tokens: int = Field(default=512, gt=0, le=1024)

    embedding_provider: str = "local"
    embedding_batch_size: int = Field(default=16, gt=0)

    database_url: str = "postgresql://moduleatlas:moduleatlas-local@127.0.0.1:5433/moduleatlas"

    aws_region: str = "eu-north-1"
    aws_profile: str = "moduleatlas"

    bedrock_model_id: str = "amazon.nova-lite-v1:0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()