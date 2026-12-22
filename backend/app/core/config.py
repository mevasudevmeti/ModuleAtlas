from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ModuleAtlas API"
    environment: str = "local"

    llm_provider: str = "mock"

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