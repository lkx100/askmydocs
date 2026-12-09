"""Embeddings from the Gemini API, with our own retry policy.

The SDK retries nothing by default (no `retry_options` -> one attempt), so every 429
reaches us. Free tier, measured in Layer 4: about 100 texts per minute, counted per
TEXT (not per call) across every call made with the key; at most 100 texts per call.
"""

import importlib.util
import logging
import random
import re
import time

from google import genai
from google.genai import errors, types

from app.llm.base import EMBEDDING_DIM, EmbeddingError, LLMProvider

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 5
MAX_WAIT_S = 90.0  # never sleep longer than this for one retry, whatever the server says

# Network failures (connection reset, DNS, timeout). google-genai 3.x talks through
# httpx2, a fork of httpx with its own exception classes; accept whichever is installed.
_NETWORK_ERRORS = tuple(
    importlib.import_module(name).TransportError
    for name in ("httpx2", "httpx")
    if importlib.util.find_spec(name)
)


def _retry_delay(err: errors.APIError) -> float | None:
    """The server's own "try again in N s" (RetryInfo.retryDelay, e.g. "21s") from a 429
    body. Gemini sends no rate-limit headers, so the body is the only hint."""
    for detail in ((err.details or {}).get("error") or {}).get("details", []):
        if detail.get("@type", "").endswith("RetryInfo"):
            m = re.fullmatch(r"([\d.]+)s", detail.get("retryDelay", ""))
            if m:
                return float(m.group(1))
    return None


class GeminiProvider(LLMProvider):
    max_batch_size = 100  # 101 texts in one call -> 400 INVALID_ARGUMENT

    def __init__(self, api_key: str, model: str) -> None:
        # One client for the whole process: it keeps an HTTP connection pool.
        # timeout is in milliseconds: a hung connection fails instead of blocking forever.
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
        self._model = model

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if len(texts) > self.max_batch_size:
            raise ValueError(f"at most {self.max_batch_size} texts per call, got {len(texts)}")
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                result = self._client.models.embed_content(model=self._model, contents=texts, config=config)
                return [e.values for e in result.embeddings]
            except errors.APIError as e:
                if e.code == 429:  # quota: the server says how long to wait
                    wait = _retry_delay(e) or 2.0**attempt
                elif e.code >= 500:  # their side: back off and hope it passes
                    wait = 2.0**attempt
                else:  # 400, 401, 403, 404...: our request is wrong; retrying repeats it
                    log.error("embedding request rejected: %s %s", e.code, e.message)
                    raise EmbeddingError("The embedding service rejected the request.") from e
                reason = f"{e.code} {e.status}"
            except _NETWORK_ERRORS as e:
                wait, reason = 2.0**attempt, type(e).__name__
            if attempt == MAX_ATTEMPTS:
                break
            # Jitter: two tasks told "wait 21 s" shouldn't hit the API in the same instant.
            wait = min(wait, MAX_WAIT_S) + random.uniform(0, 1)
            log.warning("embedding attempt %d/%d failed (%s); retrying in %.1fs", attempt, MAX_ATTEMPTS, reason, wait)
            time.sleep(wait)  # fine here: this runs in a background thread, never in a request
        raise EmbeddingError("The embedding service is busy or unavailable. Try again later.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]
