#!/usr/bin/env python3
"""WHIPLASH -- the clock. It decides WHEN a shock lands and on WHICH organ; the organs
decide HOW. Design: kita/WHIPLASH-DESIGN-20260921.md section 3.

    boredom ARMS, entropy FIRES.

A fixed timer is wrong twice over: a period resonates with the clocks already inside the
child (his generation, his log window, his rewrite interval), so every shock would land on
the same phase of every cycle; and a timer shocks a child who is in the middle of learning.
So the clock watches a `flat` signal the caller computes from the child's OWN life (no exam,
no held-out anything), and only once that has held for `patience` does it draw a single
exponential wait and fire at the end of it.

    rest --(flat for `patience`)--> armed --(the drawn wait elapses)--> CRACK
    CRACK --> juvenile --> refractory (until shock_at + `refractory`) --> rest
    armed --(flat turns False)--> rest            # never shock a child who is learning

`now` is the child's own time (Eran-zero: ticks. Yigal: steps). There is no wall clock here.

THE CALLER'S CONTRACT, in three calls:

    tgt = clock.tick(now, flat)       # a target name exactly when a crack must land NOW
    if tgt: ... snapshot, log, apply ...
            clock.landed(now)         # the crack happened -> refractory starts
        or  clock.defer(now)          # the organ declined -> re-arm, a fresh wait

`tick()` returns a target at most once until one of those two is called, so a caller that
forgets cannot turn the clock into a machine gun.

This file is a SHARED ORGAN: `eran-zero/whiplash.py` and (when the Yigal side lands)
`yigal/alma-lang/alma_lang/whiplash.py` must stay byte-identical, the same rule
`codeneuron.py` lives under. numpy + stdlib only; `entropy` is optional and imported both
ways so one file works in the flat tree and in the package.
"""
from __future__ import annotations

import numpy as np

try:                                        # eran-zero: a flat directory
    import entropy as _entropy
except ImportError:                         # yigal: a package
    try:
        from alma_lang import entropy as _entropy
    except ImportError:                     # neither: seeded is the only mode anyway
        _entropy = None

OFF, REST, ARMED, JUVENILE, REFRACTORY = "off", "rest", "armed", "juvenile", "refractory"


class WhipClock:
    """One per child. Persisted whole; every field has a default, so a checkpoint written
    before whiplash existed wakes up (in `refractory`, so the first crack is never a
    surprise on the first wake after a deploy)."""

    def __init__(self, targets, patience: int, mean_wait: int, juvenile: int,
                 refractory: int, resume_quiet: int, seed: int = 9091, entropy=None):
        self.targets = list(targets)
        if not self.targets:
            raise ValueError("a clock with no targets has nothing to shock")
        self.patience = int(patience)
        self.mean_wait = max(1, int(mean_wait))
        self.juvenile = int(juvenile)
        self.refractory = int(refractory)
        self.resume_quiet = int(resume_quiet)
        self.seed = int(seed)
        # NEVER an existing stream. With whiplash on but never firing, every other RNG in the
        # child must stay bit-identical to today -- so the clock draws from its own.
        # In hardware mode this is the organ's generator; in seeded mode `ent.numpy(seed)` IS
        # `np.random.default_rng(seed)`, the same object today's code would build.
        self.rng = entropy.numpy(self.seed) if entropy is not None \
            else np.random.default_rng(self.seed)
        self.n = 0                    # cracks that have landed
        self.flat_since = -1          # when the current run of `flat` began
        self.fire_at = -1             # drawn ONCE at arming and persisted, so a resume fires
        self.shock_at = -1            # when the last crack landed
        self.target_i = 0             # round-robin cursor: one crack = one organ
        self.pending = None           # a target handed out and not yet landed or deferred
        self._quiet_until = None      # process-local (see load): NOT persisted, on purpose

    # ------------------------------------------------------------------ the wait
    def _draw_wait(self) -> int:
        """A single exponential wait, drawn once at arming. Memoryless is the point: the
        shock must not be predictable from the boredom that armed it."""
        u = float(self.rng.random())
        return int(np.ceil(-self.mean_wait * np.log(max(1e-12, 1.0 - u))))

    # ------------------------------------------------------------------ the clock
    def tick(self, now: int, flat: bool) -> str | None:
        """Advance the clock. Returns a target name exactly when a crack must land NOW."""
        now = int(now)
        if self.pending is not None:
            return None                       # already handed out; waiting for landed/defer
        if self._quiet_until is not None and now < self._quiet_until:
            # A crash loop must never become a shock loop, and the commander's resume check
            # must never be confounded by a shock. Boredom still accumulates underneath.
            self._track(now, flat)
            return None
        if self.shock_at >= 0 and now < self.shock_at + self.refractory:
            return None
        if not self._track(now, flat):
            return None
        if now - self.flat_since < self.patience:
            return None
        if self.fire_at < 0:
            self.fire_at = now + self._draw_wait()
            return None
        if now < self.fire_at:
            return None
        self.pending = self.targets[self.target_i % len(self.targets)]
        self.target_i = (self.target_i + 1) % len(self.targets)
        return self.pending

    def _track(self, now: int, flat: bool) -> bool:
        """Keep the run of `flat`. A child who starts learning again disarms instantly."""
        if not flat:
            self.flat_since = -1
            self.fire_at = -1
            return False
        if self.flat_since < 0:
            self.flat_since = now
        return True

    def landed(self, now: int) -> None:
        """The crack happened. Juvenile, then the rest of the refractory."""
        self.n += 1
        self.shock_at = int(now)
        self.pending = None
        self.flat_since = -1
        self.fire_at = -1

    def defer(self, now: int) -> None:
        """The organ declined (nothing to shock). Re-arm with a FRESH wait -- no refractory,
        no crack counted; the cursor has already moved on to the next organ."""
        self.pending = None
        self.fire_at = int(now) + self._draw_wait()

    # ------------------------------------------------------------------ what a watcher sees
    def phase(self, now: int) -> str:
        now = int(now)
        if self.shock_at >= 0:
            # `juvenile` means JUST SHOCKED. An old checkpoint meeting this code for the
            # first time serves a full refractory with shock_at set and n still 0 -- nothing
            # was shocked, so the pulse must not say a crack is healing.
            if self.n > 0 and now < self.shock_at + self.juvenile:
                return JUVENILE
            if now < self.shock_at + self.refractory:
                return REFRACTORY
        if self.flat_since >= 0 and now - self.flat_since >= self.patience:
            return ARMED
        return REST

    def flat_for(self, now: int) -> int:
        return 0 if self.flat_since < 0 else int(now) - self.flat_since

    def next_target(self) -> str:
        return self.targets[self.target_i % len(self.targets)]

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        """JSON-safe: this rides inside Eran-zero's `meta`, which goes through json.dumps.
        A hardware-mode generator's state carries a uint64 ndarray, which json refuses --
        `save_bitgen_state` is what makes that survivable."""
        rng = None
        try:
            if _entropy is not None:
                rng = _entropy.save_bitgen_state(self.rng)
            else:
                rng = self.rng.bit_generator.state
        except Exception:                     # a proxy that does not forward: say None
            rng = None
        return dict(n=self.n, flat_since=self.flat_since, fire_at=self.fire_at,
                    shock_at=self.shock_at, target_i=self.target_i, rng=rng)

    def load(self, st: dict | None, now: int) -> None:
        """`st is None` is the ONLY path the two living checkpoints can take, so it is the
        one that has to be right: the first time an old child meets this code it starts in a
        full refractory, and the very first crack of its life is a `refractory` away."""
        now = int(now)
        self._quiet_until = now + self.resume_quiet
        if not st:
            self.shock_at = now                            # a full refractory before crack 1
            return
        self.n = int(st.get("n", 0))
        self.flat_since = int(st.get("flat_since", -1))
        self.fire_at = int(st.get("fire_at", -1))
        self.shock_at = int(st.get("shock_at", -1))
        self.target_i = int(st.get("target_i", 0)) % len(self.targets)
        rng = st.get("rng")
        if rng is not None:
            if _entropy is not None:
                _entropy.restore_bitgen_state(self.rng, rng)
            else:
                try:
                    self.rng.bit_generator.state = rng
                except (ValueError, TypeError):
                    pass                      # a different generator: keep the fresh stream
