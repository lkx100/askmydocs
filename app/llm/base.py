"""The one interface the rest of the app knows. Swapping Gemini for another provider means
writing one new subclass; ingestion (and, in Layer 5, chat) doesn't change.

Layer 5 adds `complete(prompt) -> text` here.
"""

from abc import ABC, abstractmethod

# Every vector we store has this many numbers. It's baked into the database column
# (vector(768), migration 0003), so changing it needs a migration AND re-embedding.
# 768, not the model's full 3072: 4x less storage on Neon's 1 GB, and pgvector's HNSW
# index only accepts `vector` columns up to 2000 dimensions.
EMBEDDING_DIM = 768


class EmbeddingError(Exception):
    """Embedding failed and retrying now won't help (gave up, or a permanent error).
    The message is safe to show the user."""


class LLMProvider(ABC):
    # The most texts one embed_documents() call accepts. Callers batch to this size.
    max_batch_size: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order. For chunks that will be searched."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """One vector for a question. Same model and dimension as embed_documents,
        or the two can't be compared."""
