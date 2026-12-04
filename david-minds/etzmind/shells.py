"""etzmind.shells - igulim: order-free means over dyadic ranges back in time.
Vanilla: running means over windows / Novel: the igulim reading (1, 2-3, 4-7, ... steps back) that only drives gates.

Shells never carry content; they only move thresholds (how careful, which vessel first).
Not thread-safe by itself: the Tree holds its lock around push/read.
"""
from collections import deque


class Shells:
    def __init__(self, n_shells=10):
        self.n = int(n_shells)
        self.cap = 2 ** self.n                 # ring of 2**n per key (shell n-1 ends at 2**n - 1 steps back)
        self.h = {}                            # key -> deque, newest first

    def push(self, key, value):
        v = min(1.0, max(0.0, float(value)))
        d = self.h.get(key)
        if d is None:
            d = self.h[key] = deque(maxlen=self.cap)
        d.appendleft(v)

    def read(self, key):
        """[(mean or None, count)] * n_shells. Shell i covers steps back 2**i .. 2**(i+1)-1 (step 1 = the last one),
        i.e. 0-based positions 2**i - 1 .. 2**(i+1) - 2 in the newest-first ring."""
        d = list(self.h.get(key) or ())
        out = []
        for i in range(self.n):
            part = d[2 ** i - 1: 2 ** (i + 1) - 1]
            out.append((sum(part) / len(part) if part else None, len(part)))
        return out

    def drift(self, key):
        """Recent (shells 0-2 = the last 7 steps) minus old (shells 3+) mean, item-weighted.
        None when either side is empty. Negative = things got worse lately."""
        d = list(self.h.get(key) or ())
        recent, old = d[:7], d[7:2 ** self.n - 1]
        if not recent or not old:
            return None
        return sum(recent) / len(recent) - sum(old) / len(old)

    def recent(self, key):
        """Mean of shells 0-2 (the last 7 steps) or None. Private helper for the Tree's vessel choice."""
        d = list(self.h.get(key) or ())[:7]
        return sum(d) / len(d) if d else None

    def keys(self):
        return list(self.h.keys())

    def state(self):
        return {"n_shells": self.n, "h": {k: list(v) for k, v in self.h.items()}}

    @classmethod
    def from_state(cls, s):
        o = cls(n_shells=(s or {}).get("n_shells", 10))
        for k, vals in ((s or {}).get("h") or {}).items():
            o.h[k] = deque((float(x) for x in vals), maxlen=o.cap)
        return o
