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

Gate 2 (our copy of Gemini's quota): before EVERY attempt, the request is counted against
its model's limiter, because Gemini counts every attempt too (retries, fallbacks, and each
text of an embedding call). If the count is full, nothing is sent:
  - ingestion waits as long as it takes (pacing, not a failed attempt);
  - chat waits only if that fits the budget, else tries the other model, else -> 503.
Gemini's own 429 stays handled below: our numbers are a guess at its quota, not a copy.
"""

import importlib.util
import logging
import random
import re
import time
from collections.abc import Callable

from google import genai
from google.genai import errors, types

from app.core.ratelimit import SlidingWindowLimiter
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


def _pace(quota: SlidingWindowLimiter, model: str, cost: int, deadline: float | None) -> float:
    """Gate 2: wait until `model`'s count has room for `cost`, then count it. Returns 0.0.
    A person waiting (deadline) and the wait won't fit: counts nothing, returns the wait."""
    while (wait := quota.acquire(model, cost)) > 0:
        if deadline is not None and time.monotonic() + wait + 1 > deadline:
            return wait
        log.info("%s: our quota count is full; waiting %.1fs before sending", model, wait)
        # Sleep OUTSIDE the limiter's lock (acquire has returned), so others aren't blocked.
        # Jitter: several waiters shouldn't all wake and retry in the same instant.
        time.sleep(wait + random.uniform(0, 0.5))
    return 0.0


def _with_retries[T](
    call: Callable[[str, float | None], T],
    models: list[str],
    budget_s: float | None,
    quota: SlidingWindowLimiter,
    cost: int = 1,
) -> T:
    """Run call(model, timeout_s) until it succeeds, retrying what may pass (429, 5xx,
    network errors, timeouts).

    models: tried in turn. A model we haven't tried yet in this call is tried at once,
            without waiting: its quota and its load are separate from the first one's.
    budget_s: None = background mode (MAX_ATTEMPTS, long waits). A number = a person is
            waiting: no attempt starts, and no wait is slept, past this many seconds.
    quota, cost: Gate 2. Each attempt spends `cost` from its model's count first.
    """
    deadline = None if budget_s is None else time.monotonic() + budget_s
    retry_after: float | None = None
    for attempt in range(MAX_ATTEMPTS):
        model = models[attempt % len(models)]
        if over := _pace(quota, model, cost, deadline):
            # Our count says this model is out of quota for longer than the person can
            # wait. Like a 429, but nothing was sent. Another untried model? Use it now.
            retry_after = over
            if attempt + 1 < len(models):
                log.warning("%s: our quota count is full (%.1fs); trying the next model", model, over)
                continue
            log.warning("%s: our quota count is full for %.1fs; giving up", model, over)
            break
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


API_MAX_BATCH = 100  # 101 texts in one embed call -> 400 INVALID_ARGUMENT


class GeminiProvider(LLMProvider):
    # gemini-embedding-001 @768, measured (layer5 verify/check_cutoff.py): questions the
    # handbook answers had a best distance of 0.28-0.42; unrelated ones 0.31-0.50. They
    # OVERLAP, so this only drops obvious junk; the prompt's NO_ANSWER rule does the rest.
    max_distance = 0.48

    def __init__(
        self,
        api_key: str,
        embedding_model: str,
        chat_models: list[str],
        chat_rpm: int,
        embed_texts_per_minute: int,
    ) -> None:
        # One client for the whole process: it keeps an HTTP connection pool.
        # timeout is in milliseconds: a hung connection fails instead of blocking forever.
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
        self._embedding_model = embedding_model
        self._chat_models = chat_models
        # Gate 2: one limiter per kind of quota, keyed by model name (Gemini's quota is per
        # model). Made once, here: get_provider() is cached, so one per process.
        # Chat questions (embed_query) and ingestion (embed_documents) share _embed_quota,
        # exactly as they share the embedding model's quota at Gemini.
        self._chat_quota = SlidingWindowLimiter(chat_rpm, 60)
        self._embed_quota = SlidingWindowLimiter(embed_texts_per_minute, 60)
        # Ingestion batches to this size (an instance attribute: it depends on settings).
        # Not the whole per-minute limit: the sliding window counter assumes last window's
        # texts were spread evenly, so one batch of the FULL limit is still "half there" in
        # the next window. Simulated over an hour at 90/min: batches of 90 -> 46 texts/min,
        # of 20 -> 81 texts/min. A quarter of the limit keeps ingestion near the quota.
        self.max_batch_size = max(1, min(API_MAX_BATCH, embed_texts_per_minute // 4))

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

        # cost = number of texts: Gemini counts embeddings per text, not per call.
        return _with_retries(call, [self._embedding_model], budget_s, self._embed_quota, cost=len(texts))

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

        return _with_retries(call, self._chat_models, COMPLETE_BUDGET_S, self._chat_quota)
