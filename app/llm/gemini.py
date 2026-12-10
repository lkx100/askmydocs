"""Gemini: embeddings + chat completions, with our own retry policy.

The SDK retries nothing by default (no `retry_options` -> one attempt), so every 429 and
503 reaches us. Measured on the free tier:
  - embeddings: about 100 texts per minute, counted per TEXT across every call made with
    the key (ingestion and chat questions share it); at most 100 texts per call.
  - generation (2026-12-10): the full "flash" models answered 503 "high demand" (some
    after 23-30 s); the "flash-lite" models answered in 0.7-9.7 s. Hence a per-attempt
    timeout, a total budget, and a second model to fall back to.

Two retry budgets, because two kinds of caller:
  - ingestion (background task): nobody is waiting; up to 5 attempts, waits up to 90 s.
  - chat (inside a request): a person is waiting; a few seconds, then give up -> 503.
"""

import importlib.util
import logging
import random
import re
import time
from collections.abc import Callable

from google import genai
from google.genai import errors, types

from app.llm.base import EMBEDDING_DIM, LLMProvider, LLMRejected, LLMUnavailable, Turn

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 5
MAX_WAIT_S = 90.0  # never sleep longer than this for one retry, whatever the server says

# Inside a request: the most time one call (all its attempts) may take, and one attempt.
EMBED_QUERY_BUDGET_S = 10.0
COMPLETE_BUDGET_S = 30.0
ATTEMPT_TIMEOUT_S = 20.0

# A per-call HttpOptions REPLACES the client's options instead of merging with them, and
# without an api_version the call went to "v1", which rejects system instructions
# (400 "Developer instruction is not enabled for api version v1"). So we name it.
_API_VERSION = "v1beta"

# Network failures (connection reset, DNS, timeout). google-genai 3.x talks through
# httpx2, a fork of httpx with its own exception classes; accept whichever is installed.
_NETWORK_ERRORS = tuple(
    importlib.import_module(name).TransportError
    for name in ("httpx2", "httpx")
    if importlib.util.find_spec(name)
)

BUSY = "The AI service is busy or unavailable. Try again in a moment."
REJECTED = "The AI service rejected the request."


def _retry_delay(err: errors.APIError) -> float | None:
    """The server's own "try again in N s" (RetryInfo.retryDelay, e.g. "21s") from a 429
    body. Gemini sends no rate-limit headers, so the body is the only hint."""
    for detail in ((err.details or {}).get("error") or {}).get("details", []):
        if detail.get("@type", "").endswith("RetryInfo"):
            m = re.fullmatch(r"([\d.]+)s", detail.get("retryDelay", ""))
            if m:
                return float(m.group(1))
    return None


def _with_retries[T](call: Callable[[str, float | None], T], models: list[str], budget_s: float | None) -> T:
    """Run call(model, timeout_s) until it succeeds, retrying what may pass (429, 5xx,
    network errors, timeouts).

    models: tried in turn. A model we haven't tried yet in this call is tried at once,
            without waiting: its quota and its load are separate from the first one's.
    budget_s: None = background mode (MAX_ATTEMPTS, long waits). A number = a person is
            waiting: no attempt starts, and no wait is slept, past this many seconds.
    """
    deadline = None if budget_s is None else time.monotonic() + budget_s
    retry_after: float | None = None
    for attempt in range(MAX_ATTEMPTS):
        model = models[attempt % len(models)]
        timeout = None
        if deadline is not None:
            timeout = min(ATTEMPT_TIMEOUT_S, deadline - time.monotonic())
        try:
            return call(model, timeout)
        except errors.APIError as e:
            if e.code == 429:  # quota: the server says how long to wait
                wait = _retry_delay(e) or 2.0 ** (attempt + 1)
                retry_after = wait
            elif e.code >= 500:  # their side: back off and hope it passes
                wait = 2.0 ** (attempt + 1)
            elif attempt + 1 < len(models):  # this model refuses us (e.g. retired): try the next
                log.error("%s rejected the request: %s %s", model, e.code, e.message)
                wait = 0.0
            else:  # 400, 401, 403, 404...: our request is wrong; retrying repeats it
                log.error("%s rejected the request: %s %s", model, e.code, e.message)
                raise LLMRejected(REJECTED) from e
            reason = f"{model}: {e.code} {e.status}"
        except _NETWORK_ERRORS as e:  # includes our own per-attempt timeout
            wait, reason = 2.0 ** (attempt + 1), f"{model}: {type(e).__name__}"

        if attempt + 1 < len(models):
            wait = 0.0  # next model untried: go now
        # Jitter: two callers told "wait 21 s" shouldn't hit the API in the same instant.
        wait = min(wait, MAX_WAIT_S) + random.uniform(0, 0.5)
        if attempt + 1 == MAX_ATTEMPTS or (deadline is not None and time.monotonic() + wait + 1 > deadline):
            log.warning("giving up after attempt %d (%s)", attempt + 1, reason)
            break
        log.warning("attempt %d failed (%s); retrying in %.1fs", attempt + 1, reason, wait)
        time.sleep(wait)
    raise LLMUnavailable(BUSY, retry_after=retry_after)


def _http_options(timeout_s: float | None) -> types.HttpOptions | None:
    if timeout_s is None:
        return None  # the client's default (60 s)
    return types.HttpOptions(timeout=max(1, int(timeout_s * 1000)), api_version=_API_VERSION)


class GeminiProvider(LLMProvider):
    max_batch_size = 100  # 101 texts in one call -> 400 INVALID_ARGUMENT
    # gemini-embedding-001 @768, measured (layer5 verify/check_cutoff.py): questions the
    # handbook answers had a best distance of 0.28-0.42; unrelated ones 0.31-0.50. They
    # OVERLAP, so this only drops obvious junk; the prompt's NO_ANSWER rule does the rest.
    max_distance = 0.48

    def __init__(self, api_key: str, embedding_model: str, chat_models: list[str]) -> None:
        # One client for the whole process: it keeps an HTTP connection pool.
        # timeout is in milliseconds: a hung connection fails instead of blocking forever.
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
        self._embedding_model = embedding_model
        self._chat_models = chat_models

    # ---------- embeddings ----------

    def _embed(self, texts: list[str], task_type: str, budget_s: float | None) -> list[list[float]]:
        if len(texts) > self.max_batch_size:
            raise ValueError(f"at most {self.max_batch_size} texts per call, got {len(texts)}")

        def call(model: str, timeout: float | None) -> list[list[float]]:
            config = types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=EMBEDDING_DIM, http_options=_http_options(timeout)
            )
            result = self._client.models.embed_content(model=model, contents=texts, config=config)
            return [e.values for e in result.embeddings]

        return _with_retries(call, [self._embedding_model], budget_s)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT", budget_s=None)  # background: be patient

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY", budget_s=EMBED_QUERY_BUDGET_S)[0]

    # ---------- chat ----------

    def complete(self, system: str, turns: list[Turn]) -> str:
        contents = [
            types.Content(role="model" if t.role == "assistant" else "user", parts=[types.Part(text=t.text)])
            for t in turns
        ]

        def call(model: str, timeout: float | None) -> str:
            config = types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.2,  # low: stick to the excerpts, don't get creative
                max_output_tokens=1024,
                http_options=_http_options(timeout),
            )
            response = self._client.models.generate_content(model=model, contents=contents, config=config)
            text = (response.text or "").strip()
            if not text:  # blocked (safety, recitation) or empty: nothing to show
                reason = response.candidates[0].finish_reason if response.candidates else response.prompt_feedback
                log.error("%s returned no text: %s", model, reason)
                raise LLMRejected("The AI service returned no answer for this question.")
            if response.candidates[0].finish_reason == types.FinishReason.MAX_TOKENS:
                log.warning("%s hit max_output_tokens; answer is cut off", model)
            return text

        return _with_retries(call, self._chat_models, COMPLETE_BUDGET_S)
