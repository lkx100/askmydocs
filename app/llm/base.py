"""The one interface the rest of the app knows. Swapping Gemini for another provider means
writing one new subclass; ingestion and chat don't change.

    embed_documents / embed_query   text -> vectors (ingestion, and the question in chat)
    complete                        a conversation -> the assistant's reply (chat)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

# Every vector we store has this many numbers. It's baked into the database column
# (vector(768), migration 0003), so changing it needs a migration AND re-embedding.
# 768, not the model's full 3072: 4x less storage on Neon's 1 GB, and pgvector's HNSW
# index only accepts `vector` columns up to 2000 dimensions.
EMBEDDING_DIM = 768


class LLMError(Exception):
    """A call to the provider failed. The message is safe to show the user."""


class LLMUnavailable(LLMError):
    """Busy (429), down (5xx), unreachable or too slow, even after retrying. Trying again
    later may work. `retry_after` is the provider's own hint in seconds, if it gave one."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMRejected(LLMError):
    """The provider refused the request (400/401/403/404) or sent back nothing usable
    (e.g. a blocked or empty answer). Retrying the same request won't help."""


# Layer 4's name for an embedding failure. Ingestion catches it; it is any LLMError.
EmbeddingError = LLMError


@dataclass(frozen=True)
class Turn:
    """One message of a conversation, in provider-neutral form. Each subclass maps it to
    its own API (Gemini calls the assistant role "model")."""

    role: Literal["user", "assistant"]
    text: str


class LLMProvider(ABC):
    # The most texts one embed_documents() call accepts. Callers batch to this size.
    max_batch_size: int
    # Chunks farther than this cosine distance from the question are treated as unrelated.
    # A property of the EMBEDDING MODEL (each model spreads distances differently), so it
    # lives here, next to the model, not in the chat code.
    max_distance: float

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order. For chunks that will be searched.
        May retry for minutes (it runs in a background task)."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """One vector for a question. Same model and dimension as embed_documents,
        or the two can't be compared. A user is waiting: gives up within seconds."""

    @abstractmethod
    def complete(self, system: str, turns: list[Turn]) -> str:
        """The assistant's reply to `turns` (oldest first, the last one is the user's),
        following the `system` instructions. A user is waiting: gives up within seconds.
        Raises LLMUnavailable (try later) or LLMRejected (won't work as asked)."""
