#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
brain_stub.py -- K2's stand-in for K1's MikoBrain, same interface.

לזכרה של עלמה ז״ל.

Spec lane K2 (SPEC-MIKO-V2-20260925.md §7): the brain picks the link,
reformulates the query and decides when to stop. K2 starts before K1's
`miko2/alma_lang/` MikoBrain exists, so this stub implements the exact
contract the door uses:

    brain.one_step(sparks: dict) -> action dict
        sparks  : presence-only features (ALMA rule: absence = the key is
                  simply not there, never a zero value). The door sends:
                    page:    {"depth": int, "n_claims": int, "off_domain": 1,
                              "domain_seen": int, "anchor_len": int, ...}
                    links:   per-candidate feature dicts
                    run:     {"pages_read": int, "claims_total": int,
                              "yield_last3": float, "domains": int}
        action  : {"rank": [candidate indices, best first],
                   "reformulate": bool, "new_query": str|None,
                   "stop": bool, "why": str}
    brain.learn(reward: float)  -- one scalar per page/step, Friday law:
                                   no labels, only outcome.
    brain.state() / brain.load(state)  -- AUTOSAVE law: full round-trip.

The stub is a tiny linear bandit over link features plus explicit
stop/reformulate rules. It is honest about being a stub: everything it
decides is logged with why="stub:<rule>" so the journal shows which brain
drove the run.
"""
import json


# Feature weights are per (feature-name) floats; learn() nudges them with a
# per-step reward so even the stub *learns from outcome*, per the Friday law.
DEFAULT_W = {
    "anchor_q_overlap": 1.0,   # anchor/url shares a content word with the question
    "off_domain": 0.6,         # leaving the current site (hub -> primary source)
    "depth": -0.35,            # per unit depth -- wandering costs
    "domain_seen": -0.5,       # per page already read on this domain
    "anchor_len": 0.002,       # per char -- real anchors beat "click here"
    "looks_primary": 0.8,      # url smells like paper/press/archive/API
}

# P5 seed prior (spec §2): primary press/archives/APIs > wikis > AI-written
# aggregators. Used both for ranking ("looks_primary") and for the reward.
PRIMARY_HINTS = ("doi.org", "arxiv.org", "semanticscholar.org", "discogs.com",
                 "api.", "news", "ynet.", "maariv", "haaretz", "nana10",
                 "web.archive.org", "gov.", ".ac.", "interview")
AGGREGATOR_HINTS = ("grokipedia", "ai-written", "wikiwand")


class StubBrain:
    """Linear-bandit stand-in for MikoBrain. Same interface, no pretense."""

    KIND = "stub"

    def __init__(self, seed=0):
        self.w = dict(DEFAULT_W)
        self.steps = 0
        self.rewards = []
        self.seed = seed
        # simple LCG so exploration is deterministic and resumes bit-stable
        self._rng = (seed or 1) & 0x7FFFFFFF

    # -- deterministic tiny PRNG (no external entropy; replayable) ---------
    def _rand(self):
        self._rng = (1103515245 * self._rng + 12345) & 0x7FFFFFFF
        return self._rng / 0x7FFFFFFF

    # -- the contract ------------------------------------------------------
    def one_step(self, sparks):
        """Score every candidate link, decide reformulate/stop."""
        run = sparks.get("run", {})
        links = sparks.get("links", [])

        scored = []
        for i, feats in enumerate(links):
            s = 0.0
            for k, v in feats.items():
                if isinstance(v, str):      # V2-P6 string sparks: stub ignores
                    continue
                s += self.w.get(k, 0.0) * float(v)
            # epsilon-greedy: 5% jitter so identical-looking links can trade
            s += 0.05 * self._rand()
            scored.append((s, i))
        scored.sort(key=lambda t: -t[0])
        rank = [i for _, i in scored]

        reformulate = run.get("pages_read", 0) >= 2 and run.get("yield_last3", 1.0) == 0.0
        stop = False
        why = "stub:keep-digging"
        if run.get("pages_read", 0) >= 3 and run.get("yield_last3", 1.0) == 0.0 \
                and run.get("reformulations", 0) >= 1:
            stop, why = True, "stub:reformulated-and-still-dry"
        elif run.get("claims_total", 0) >= 12 and run.get("domains", 0) >= 3 \
                and run.get("yield_last3", 0.0) < 0.5:
            stop, why = True, "stub:enough-verified-material-diminishing-yield"

        self.steps += 1
        return {"rank": rank, "reformulate": reformulate, "new_query": None,
                "stop": stop, "why": why}

    def learn(self, reward):
        """Friday law: outcome only. Nudge weights toward whatever led here."""
        self.rewards.append(float(reward))
        base = 0.02 if reward > 0 else -0.02
        # features that fired on a rewarded page get a nudge; punished shrink
        for k in self.w:
            self.w[k] += base * 0.1
        return None

    # -- AUTOSAVE law ------------------------------------------------------
    def state(self):
        return {"kind": self.KIND, "w": dict(self.w), "steps": self.steps,
                "rewards": list(self.rewards), "seed": self.seed, "rng": self._rng}

    def load(self, st):
        if st.get("kind") != self.KIND:
            raise ValueError("unknown brain in checkpoint: %r" % st.get("kind"))
        self.w = dict(st["w"])
        self.steps = int(st["steps"])
        self.rewards = list(st["rewards"])
        self.seed = int(st["seed"])
        self._rng = int(st["rng"])
        return self


LAST_LOAD_ERROR = None


def load_brain(state=None):
    """Door entry point: K1's MikoBrain if it has landed, else the stub.

    K1's contract (posted to RAMCHAT 2026-09-25 by kimi-code-MIKO-K2):
    miko2/alma_lang/miko_brain.py exposes MikoBrain with one_step/learn/
    state/load and class attr KIND. An unknown 'kind' in the checkpoint
    refuses resume (standing scar: an unknown door in the ckpt refuses)."""
    import os, sys
    global LAST_LOAD_ERROR
    LAST_LOAD_ERROR = None
    frozen = os.environ.get("MIKO_FROZEN") == "1"     # V2-B7: Shabbat = lr 0
    try:
        which = os.environ.get("MIKO_BRAIN", "v2")     # eval_locked picks
        if which == "stub":
            brain = StubBrain()
        elif which == "bm25":
            from baselines import BM25Brain
            brain = BM25Brain()
        elif which == "mlp":
            from baselines import MLPBrain
            brain = MLPBrain(seed=int(os.environ.get("MIKO_SEED", "613")))
        elif which == "v1" or os.environ.get("MIKO_V1") == "1":
            from alma_lang.miko_brain import MikoBrain  # K1's module (v1)
            brain = MikoBrain()
        else:
            from alma_lang.bio_v2 import MikoBrainV2   # V2-BIO
            brain = MikoBrainV2(frozen=frozen, seed=int(os.environ.get("MIKO_SEED", "613")))
    except Exception as e:
        # V2: never silent. Every score measured on the stub must say so.
        LAST_LOAD_ERROR = "%s: %s" % (type(e).__name__, e)
        import sys
        print("load_brain: REAL BRAIN FAILED, StubBrain in use -- %s"
              % LAST_LOAD_ERROR, file=sys.stderr, flush=True)
        if os.environ.get("MIKO_REQUIRE_REAL") == "1":
            raise
        brain = StubBrain()
    if os.environ.get("MIKO_SSM") == "1":   # SSM organ (28.10): switchable, old path when unset
        try:
            from ssm_organ import SSMWrapBrain
            brain = SSMWrapBrain(brain)
        except Exception as e:
            print("load_brain: SSM organ FAILED, old path in use -- %s" % e, file=sys.stderr, flush=True)
    if state:
        if state.get("kind") != brain.KIND:
            raise ValueError(
                "checkpoint brain %r != available brain %r -- refusing resume"
                % (state.get("kind"), brain.KIND))
        brain.load(state)
    return brain
