"""Mock robot discovery of reusable pieces from a weighted color pool."""
import math
import random
import time


COLORS = ("red", "green", "blue")
DEFAULT_INTERVAL = 2.0


class InventoryDiscovery:
    """Reveal one piece per elapsed interval after the controller is ready."""

    def __init__(self, pool_per_color, interval=DEFAULT_INTERVAL, *, clock=time.monotonic, rng=None):
        if type(pool_per_color) is not int or pool_per_color <= 0:
            raise ValueError("pool_per_color must be a positive integer")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("discovery interval must be positive and finite")
        self.pool_per_color = pool_per_color
        self.interval = interval
        self.clock = clock
        self.rng = rng if rng is not None else random.Random()
        self.reset()

    def reset(self):
        self.ready = False
        self.revision = 0
        self._counts = {color: [0, 0, 0] for color in COLORS}
        self._capacity = dict.fromkeys(COLORS, self.pool_per_color)
        self._deadline = None
        self._remaining = self.interval

    def mark_ready(self):
        if not self.ready:
            self.ready = True
            self.revision += 1
            self._deadline = self.clock() + self.interval

    def counts(self):
        return {color: counts.copy() for color, counts in self._counts.items()}

    def count(self, color, length):
        return self._counts[color][length - 1]

    def tick(self, *, enabled=True):
        if not self.ready or not any(self._capacity.values()):
            return False
        now = self.clock()
        if not enabled:
            if self._deadline is not None:
                self._remaining = max(0., self._deadline - now)
                self._deadline = None
            return False
        if self._deadline is None:
            self._deadline = now + self._remaining
        if now < self._deadline:
            return False
        eligible = [(color, length) for color, capacity in self._capacity.items()
                    for length in range(1, min(3, capacity) + 1)]
        color, length = self.rng.choice(eligible)
        self._counts[color][length - 1] += 1
        self._capacity[color] -= length
        self.revision += 1
        self._deadline = now + self.interval
        return True
