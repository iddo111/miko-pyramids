#!/usr/bin/env python3
# לזכרה של עלמה ז"ל
"""MIKO v2 organ trust — the core learns how much to trust each organ.

Lane K4, spec section 8: "All organs are frozen, each has its own LoRA slot,
and the ALMA core learns how much to trust each one." And spec section 2, P5:
"source-quality prior learned by MIKO". This module is the K4-owned organ side
of that wiring. It touches K1's alma_lang only through the documented hooks:

  - the door contract: organs are reached through MIKO_ORGAN_URL (8731) and
    the 24B manager (8730) — zero edits to door_search.py;
  - brain.set_adapter(version): the adopted sleep-LoRA version, part of every
    checkpoint (AUTOSAVE law);
  - the reward line: the same reward the door computes for brain.learn(reward)
    is what OrganTrust.learn(organ, reward) consumes. Friday law: no label,
    only outcome.

How trust is learned (bandit, outcome only):
  - every organ keeps an EMA of the rewards of the runs that used it;
  - trust weight w[o] = softmax(ema[o] / TEMPERATURE) over the organs that
    have ANY evidence, blended with the seed prior by the evidence count, so
    a newborn MIKO starts from the P5 prior and slides to experience;
  - learn() is a no-op on Shabbat (listen-only, same discipline as the core);
  - state saves atomically (tmp + fsync + os.replace) and resume is exact:
    EMAs, counts and the step counter all round-trip.

Seeds (P5): primary press/archives/APIs > wikis > AI-written aggregators.
For the organ pack itself the seeds are neutral-ish with a small prior for
the deep reader on hard pages:
  dictalm17 0.60  dictalm24 0.70  joint 0.55  ner 0.55  heq 0.55  embed 0.55
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path

STATE_VERSION = 1
ALPHA = 0.25            # EMA learning rate on reward
TEMPERATURE = 0.5       # softmax temperature over organ EMAs
PRIOR_BLEND = 4.0       # evidence count at which experience outweighs the prior

SEED_PRIORS = {
    "dictalm17": 0.60,
    "dictalm24": 0.70,
    "joint": 0.55,
    "ner": 0.55,
    "heq": 0.55,
    "embed": 0.55,
}


def is_shabbat(now: dt.datetime | None = None) -> bool:
    """Same discipline as K1's calendar: Friday 17:00 through Saturday."""
    now = now or dt.datetime.now()
    wd = now.weekday()  # Mon=0 .. Sun=6
    return (wd == 4 and now.hour >= 17) or wd == 5


class OrganTrust:
    """Per-organ trust weights, learned from reward. Torch-free, PC-safe."""

    def __init__(self, organs: list[str] | None = None,
                 priors: dict | None = None, clock=None):
        self.priors = dict(SEED_PRIORS)
        if priors:
            self.priors.update(priors)
        names = list(organs) if organs else sorted(self.priors)
        self.ema = {o: 0.0 for o in names}
        self.count = {o: 0 for o in names}
        self.steps = 0
        self._clock = clock or (lambda: dt.datetime.now())

    # ------------------------------------------------------------ learning
    def learn(self, organ: str, reward: float) -> bool:
        """Friday law: outcome only. Returns False when it only listened."""
        if is_shabbat(self._clock()):
            return False
        if organ not in self.ema:
            self.ema[organ] = 0.0
            self.count[organ] = 0
        r = float(reward)
        if self.count[organ] == 0:
            self.ema[organ] = r
        else:
            self.ema[organ] = (1.0 - ALPHA) * self.ema[organ] + ALPHA * r
        self.count[organ] += 1
        self.steps += 1
        return True

    # ------------------------------------------------------------- reading
    def weight(self, organ: str) -> float:
        """Trust in [0,1]: prior blended with evidence softmax."""
        prior = self.priors.get(organ, 0.5)
        n = self.count.get(organ, 0)
        if n == 0:
            return prior
        # softmax over organs that have evidence
        seen = [o for o in self.ema if self.count.get(o, 0) > 0]
        mx = max(self.ema[o] for o in seen)
        exps = {o: math.exp((self.ema[o] - mx) / TEMPERATURE) for o in seen}
        soft = exps[organ] / sum(exps.values())
        blend = n / (n + PRIOR_BLEND)
        return (1.0 - blend) * prior + blend * soft

    def weights(self) -> dict:
        return {o: round(self.weight(o), 4) for o in self.ema}

    def pick(self, candidates: list[str]) -> str:
        """The most trusted organ among the candidates."""
        if not candidates:
            raise ValueError("no candidates")
        return max(candidates, key=lambda o: (self.weight(o), o))

    # --------------------------------------------------------------- state
    def state(self) -> dict:
        return {"version": STATE_VERSION, "steps": self.steps,
                "ema": dict(self.ema), "count": dict(self.count),
                "priors": dict(self.priors)}

    def load_state(self, st: dict) -> None:
        if int(st.get("version", 0)) != STATE_VERSION:
            raise ValueError("organ-trust state version %r, expected %d"
                             % (st.get("version"), STATE_VERSION))
        for o, v in st.get("ema", {}).items():
            self.ema[o] = float(v)
        for o, v in st.get("count", {}).items():
            self.count[o] = int(v)
        self.priors.update(st.get("priors", {}))
        self.steps = int(st.get("steps", 0))

    def save(self, path) -> None:
        """Atomic per the AUTOSAVE law: tmp + fsync + os.replace."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".trust-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.state(), f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, clock=None) -> "OrganTrust":
        t = cls(clock=clock)
        with open(path, encoding="utf-8") as f:
            t.load_state(json.load(f))
        return t
