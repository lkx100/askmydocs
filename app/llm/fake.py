"""A provider that needs no key and no network: for local dev and tests.

Each word is hashed to one of the 768 positions, so texts that share words point in
similar directions. Deterministic, instant, free, and nowhere near a real model:
"refund" and "money back" share nothing here.

complete() doesn't think either: it quotes the start of the first excerpt it was given
and cites it, or answers NO_ANSWER when it was given none. Enough to run the whole chat
flow (retrieve -> prompt -> answer -> sources -> save) with no network.
"""

import hashlib
import math
import re

from app.llm.base import EMBEDDING_DIM, LLMProvider, Turn


def _vector(text: str) -> list[float]:
    v = [0.0] * EMBEDDING_DIM
    for word in re.findall(r"\w+", text.lower()):
        h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest())
        v[h % EMBEDDING_DIM] += 1.0 if (h >> 32) & 1 else -1.0
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0:  # no words at all: any fixed direction will do
        v[0], norm = 1.0, 1.0
    return [x / norm for x in v]


_EXCERPT = re.compile(r'<excerpt id="(\d+)"[^>]*>\s*(.*?)\s*</excerpt>', re.S)


class FakeProvider(LLMProvider):
    max_batch_size = 100
    # Word-hash vectors: any shared word gives a distance below 1, no shared word gives
    # exactly 1 (measured: on- and off-topic questions overlap completely, 0.56-0.90 vs
    # 0.58-1.0). So only "shares no word at all" counts as unrelated.
    max_distance = 0.999

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if len(texts) > self.max_batch_size:
            raise ValueError(f"at most {self.max_batch_size} texts per call, got {len(texts)}")
        return [_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _vector(text)

    def complete(self, system: str, turns: list[Turn]) -> str:
        found = _EXCERPT.search(turns[-1].text)
        if found is None:
            return "NO_ANSWER"
        number, text = found.groups()
        return f"(fake answer) The closest excerpt says: {text[:200]}... [{number}]"
