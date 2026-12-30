from app.core.config import get_settings
from app.services.llm.base import LLMService
from app.services.llm.mock import MockLLMService


def create_llm_service(provider: str | None = None, *, schema: dict | None = None) -> LLMService:
    settings = get_settings()

    provider = provider or settings.llm_provider
    if provider == "mock":
        return MockLLMService()

    if provider == "ollama":
        from app.services.llm.ollama import OllamaService

        return OllamaService(settings, schema=schema)

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )