"""get_provider(): the configured LLMProvider, created once per process."""

from functools import cache

from app.core.config import settings
from app.llm.base import (
    EMBEDDING_DIM,
    EmbeddingError,
    LLMError,
    LLMProvider,
    LLMRejected,
    LLMUnavailable,
    Turn,
)

__all__ = [
    "EMBEDDING_DIM",
    "EmbeddingError",
    "LLMError",
    "LLMProvider",
    "LLMRejected",
    "LLMUnavailable",
    "Turn",
    "get_provider",
]


@cache  # first call builds it; every later call (any thread) gets the same object
def get_provider() -> LLMProvider:
    if settings.llm_provider == "fake":
        from app.llm.fake import FakeProvider

        return FakeProvider()
    from app.llm.gemini import GeminiProvider

    chat_models = [settings.chat_model]
    if settings.chat_fallback_model:
        chat_models.append(settings.chat_fallback_model)
    return GeminiProvider(
        api_key=settings.gemini_api_key,
        embedding_model=settings.embedding_model,
        chat_models=chat_models,
        chat_rpm=settings.gemini_chat_rpm,
        embed_texts_per_minute=settings.gemini_embed_texts_per_minute,
    )
