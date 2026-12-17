from app.core.config import get_settings
from app.services.embeddings.base import EmbeddingService


def create_embedding_service() -> EmbeddingService:
    settings = get_settings()
    if settings.embedding_provider == "local":
        from app.services.embeddings.local import LocalEmbeddingService

        return LocalEmbeddingService(batch_size=settings.embedding_batch_size)
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
