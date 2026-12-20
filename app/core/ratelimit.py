"""At most `limit` units per `window_s` seconds for each key: the sliding window counter.

Used twice:
    Gate 1  per user, in the chat route    key = user.id     unit = one question
    Gate 2  per model, in the LLM provider  key = model name  unit = one request (chat)
                                                              or one text (embeddings)

Per key we keep only two counts: the current fixed window's and the previous one's. The
count "in the last window_s seconds" is ESTIMATED by assuming the previous window's
requests were spread evenly across it:

    |------ previous: 8 ------|------ current: 3 ------|
                    |========= last 60 s =========|
                     ^ 40% of the previous window is still inside -> 8 x 0.4 + 3 = 6.2

A plain fixed window (reset the count at :00) lets 2 x limit through around the reset
(the full limit at 10:41:59, again at 10:42:00). The estimate smooths that edge away.

State lives in this process's memory: a restart forgets it, and with N worker processes
each has its own counts (the real limit becomes N x limit). Fine for one Render instance
and one-minute windows; a shared store (Redis) would be the next step.
"""

import threading
import time
from collections.abc import Callable, Hashable


class _Counts:
    # __slots__: no per-object __dict__. Thousands of users -> thousands of these.
    __slots__ = ("window", "current", "previous")

    def __init__(self, window: int, current: int, previous: int) -> None:
        self.window, self.current, self.previous = window, current, previous


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        if limit < 1 or window_s <= 0:
            raise ValueError("limit must be >= 1 and window_s > 0")
        self.limit = limit
        self.window_s = window_s
        self._clock = clock  # monotonic: never jumps when the system clock is changed
        self._counts: dict[Hashable, _Counts] = {}
        # ONE lock for every key. Plain `def` endpoints run in FastAPI's thread pool, so two
        # requests can be in acquire() at the same moment; without the lock both could read
        # "9 of 10 used" and both pass. Held only for a few arithmetic steps, never a sleep.
        self._lock = threading.Lock()
        self._pruned_window = 0

    def acquire(self, key: Hashable, cost: int = 1) -> float:
        """Count `cost` units for `key` if they fit.

        Returns 0.0 if allowed (and counted). Otherwise counts NOTHING and returns the
        seconds until they would fit, if nobody spends any meanwhile (a good Retry-After).
        """
        if not 0 < cost <= self.limit:
            # A cost above the limit could never pass: refuse it loudly instead of
            # making the caller wait forever.
            raise ValueError(f"cost must be 1..{self.limit}, got {cost}")
        with self._lock:
            now = self._clock()
            window = int(now // self.window_s)  # which fixed window we are in
            frac = (now % self.window_s) / self.window_s  # how far into it, 0.0-1.0
            current, previous = self._roll(self._counts.get(key), window)

            if previous * (1 - frac) + current + cost <= self.limit:
                self._counts[key] = _Counts(window, current + cost, previous)
                self._prune(window)
                return 0.0
            return self._wait(current, previous, frac, cost)

    @staticmethod
    def _roll(c: _Counts | None, window: int) -> tuple[int, int]:
        """(current, previous) as seen from `window`. Counts stored in an older window have
        moved on: last window's current is now the previous; anything older is zero."""
        if c is None or c.window < window - 1:
            return 0, 0
        if c.window == window - 1:
            return 0, c.current
        return c.current, c.previous

    def _wait(self, current: int, previous: int, frac: float, cost: int) -> float:
        """Seconds until previous x (1 - frac) + current + cost <= limit, with no new requests."""
        room = self.limit - cost  # the estimate must drop to this
        w = self.window_s
        # 1. Later in THIS window: the previous window's share shrinks as we slide forward.
        if current <= room and previous > 0:
            f = 1 - (room - current) / previous  # solve previous x (1 - f) + current = room
            if f < 1:
                return (f - frac) * w + 0.001  # +1 ms: float error must not land just short
        # 2. In the NEXT window: today's `current` becomes the previous and shrinks the same way.
        until_next = (1 - frac) * w
        if current <= room:
            return until_next + 0.001
        g = 1 - room / current  # solve current x (1 - g) = room
        return until_next + g * w + 0.001

    def _prune(self, window: int) -> None:
        """Once per window, forget keys untouched for 2+ windows. Their counts are zero, which
        is exactly what a missing key means, so nothing changes except the memory used."""
        if window > self._pruned_window:
            self._pruned_window = window
            self._counts = {k: c for k, c in self._counts.items() if c.window >= window - 1}
