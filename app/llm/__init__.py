"""get_provider(): the configured LLMProvider, created once per process."""

from functools import cache

from app.core.config import settings
from app.llm.base import EMBEDDING_DIM, EmbeddingError, LLMProvider

__all__ = ["EMBEDDING_DIM", "EmbeddingError", "LLMProvider", "get_provider"]


@cache  # first call builds it; every later call (any thread) gets the same object
def get_provider() -> LLMProvider:
    if settings.llm_provider == "fake":
        from app.llm.fake import FakeProvider

        return FakeProvider()
    from app.llm.gemini import GeminiProvider

    return GeminiProvider(api_key=settings.gemini_api_key, model=settings.embedding_model)
