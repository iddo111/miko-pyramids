# -*- coding: utf-8 -*-
"""bio_v2.py -- MIKO V2-BIO upgrades on top of MikoBrain (2026-10-13, claude-cli).

What is new (spec MIKO V2-BIO; one class, each mechanism behind a flag):
  P2   dense credit:   learn_vec(err per candidate) replaces the lone scalar.
                       delay-discounted delta rule per ELLAssoc slot (NOT e-prop: self.elig is diagnostic only)
                       (e <- kappa*e + post'*pre, kappa=0.8), the Friday scalar
                       only GATES the rate (dopamine third factor).
  P2   feedback alignment: a fixed random B (seeded once) sends the error to
                       the CodeLayer bits; their credit drives code rewrites.
  P3   NE surprise:    running |err| vs its long mean; a >2 sigma spike raises
                       exploration temperature, re-opens plasticity and asks the
                       door to reformulate (replaces the timer whiplash).
  P5.1 homeostasis:    BCM sliding threshold theta=EMA(y^2) (tau=100 updates),
                       a global inhibitory offset holding ~20% of candidates
                       above zero, and multiplicative scaling at sleep.
  P5.2 sleep replay:   prioritized (|err|^0.6), importance weights beta 0.4->1,
                       old:new 1:1, eta/3, from stored sparks only (no fetch).
  P5.4 metaplasticity: per-slot rate 1/(1+n/50).
  Shabbat:             frozen=True -> rank with the REAL brain, learning rate 0
                       (replaces the StubBrain swap, bug B7).

Everything is numpy and tiny (the brain is a few thousand units). The base
class is untouched; KIND stays "miko" so a v1 checkpoint loads (the v2 extras
live under state()["v2bio"] and are born fresh when absent).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from . import autosave
from .miko_brain import MikoBrain

KAPPA = 0.8              # eligibility decay
BCM_TAU = 100.0          # updates
INHIB_TARGET = 0.20      # share of candidates scoring above zero
INHIB_RATE = 0.05
META_N = 50.0            # metaplasticity half-point
NE_SIGMA = 2.0           # surprise threshold
NE_FAST, NE_SLOW = 0.3, 0.02
REPLAY_ALPHA = 0.6
REPLAY_CAP = 4096
TARGETS = {              # spec P2: gate verdict -> target for that candidate
    "verified": 1.0, "gt_read": 1.0, "partial": 0.5,
    "unsupported": -0.5, "no_provenance": -0.5,
    "fetch_fail": -0.3, "contradiction": -1.0, "junk": -1.0, "dead_end": -1.0,
}


def target_for(outcome: dict) -> float | None:
    """Map one read page's gate outcome to a target in [-1, 1].
    None = masked (never read). Verified beats everything; a contradiction
    beats unverified material."""
    if not outcome or outcome.get("unread"):
        return None
    if outcome.get("fetch_fail"):
        return TARGETS["fetch_fail"]
    if outcome.get("gt_read") or outcome.get("n_verified", 0) > 0:
        return TARGETS["verified"]
    if outcome.get("n_rejected", 0) > 0:
        return TARGETS["contradiction"]
    if outcome.get("junk") or outcome.get("n_claims", 0) == 0:
        return TARGETS["dead_end"]
    return TARGETS["no_provenance"]   # claims, none verified, none rejected


class MikoBrainV2(MikoBrain):
    V2 = True

    def __init__(self, *a, frozen: bool = False, flags: dict | None = None, **kw):
        super().__init__(*a, **kw)
        self.frozen = bool(frozen)
        # defaults from the 3-seed CPU smoke ablation (2026-10-13, synthetic
        # links; buffer |err| after sleep): all-on 0.49, -bcm 0.46, -meta 0.31,
        # -bcm-meta 0.28, -bcm-meta-tanh' 0.20. Mechanisms that did not beat
        # the simpler path stay OFF until the locked exam says otherwise.
        self.flags = {"eprop": False, "fa": True, "ne": True, "bcm": False,
                      "inhib": True, "meta": False, "replay": True, "homeo": True}
        self.flags.update(flags or {})
        self._v2_born()

    # ------------------------------------------------------------ v2 state
    def _v2_born(self):
        n_out, F = self.assoc.W.shape
        self.elig = np.zeros((n_out, F), np.float32)
        self.meta_n = np.zeros((n_out, F), np.float32)
        self.theta = np.full(n_out, 0.01, np.float32)
        self.inhib = 0.0
        self.last_frac = None
        self.ne_fast, self.ne_slow, self.ne_var = 0.0, 0.0, 0.0
        self.ne_n = 0
        self.temp = 1.0
        self.surprises = 0
        self._want_reformulate = False
        fa_rng = np.random.default_rng(self.seed + 4242)   # fixed, drawn once
        self.B_fa = fa_rng.standard_normal(self.code.n).astype(np.float32) \
            / math.sqrt(max(1, self.code.n))
        self.fa_credit = np.zeros(self.code.n, np.float64)
        self.steps_mem: dict = {}            # step_id -> (X[K, n_in], scores[K])
        self._steps_order: deque = deque(maxlen=64)
        self.replay: list = []               # [x, target, priority, age]
        self.n_vec = 0
        self.err_log: deque = deque(maxlen=2000)

    def _v2_fit(self):
        """Growth may change W's shape: pad/trim the per-slot arrays."""
        W = self.assoc.W
        if self.elig.shape != W.shape:
            def fit(a, fill=0.0):
                out = np.full(W.shape, fill, np.float32)
                r, c = min(a.shape[0], W.shape[0]), min(a.shape[1], W.shape[1])
                out[:r, :c] = a[:r, :c]
                return out
            self.elig, self.meta_n = fit(self.elig), fit(self.meta_n)
            th = np.full(W.shape[0], 0.01, np.float32)
            th[:min(len(self.theta), len(th))] = self.theta[:len(th)]
            self.theta = th
        if self.fa_credit.shape[0] != self.code.n:
            fa_rng = np.random.default_rng(self.seed + 4242)
            self.B_fa = fa_rng.standard_normal(self.code.n).astype(np.float32) \
                / math.sqrt(max(1, self.code.n))
            fc = np.zeros(self.code.n)
            fc[:min(len(fc), len(self.fa_credit))] = self.fa_credit[:len(fc)]
            self.fa_credit = fc

    def _gather(self, x):
        idx = np.asarray(self.assoc.idx)
        x = np.asarray(x, np.float32)
        return np.where(idx >= 0, x[np.clip(idx, 0, x.size - 1)], 0.0).astype(np.float32)

    # ------------------------------------------------------------ modes
    def _mode(self):
        cal_now, d, mode = super()._mode()
        if self.frozen and mode == "rest":     # Shabbat: real brain ranks, lr 0
            self.mode_hb = "shabbat-frozen"
            return cal_now, d, "awake"
        return cal_now, d, mode

    # ------------------------------------------------------------ scoring
    def _features(self, sparks):
        ctx, links, run, page = self._encode(sparks)
        if not links:
            return None
        Bm = np.stack([np.concatenate([ctx, lv]) > 0 for lv in links])
        cb = self.code.fire(Bm)
        return np.concatenate([Bm.astype(np.float32), cb], axis=1)

    def score_links(self, link_feats):
        """Scores for bare link feature dicts (seed ranking, B5)."""
        X = self._features({"page": {}, "run": {}, "links": list(link_feats)})
        if X is None:
            return []
        v = np.asarray(self.assoc.predict_batch(X), np.float32).mean(axis=1)
        v = np.where(np.isfinite(v), v, 0.0)
        return (v - (self.inhib if self.flags["inhib"] else 0.0)).tolist()

    def one_step(self, sparks):
        X = self._features(sparks) if isinstance(sparks, dict) else None
        out = super().one_step(sparks)
        sid = self.step
        if X is not None and out.get("rank"):
            sc = np.asarray(self.assoc.predict_batch(X), np.float32).mean(axis=1)
            sc = np.where(np.isfinite(sc), sc, 0.0)
            if self.flags["inhib"]:
                sc = sc - self.inhib
                frac = float((sc > 0).mean())
                self.last_frac = frac
                # step in units of the candidates' own spread, so the offset
                # can settle between near-identical scores (fixed 0.01 steps
                # oscillated 0 <-> 100% above zero, measured)
                spread = float(np.std(sc)) if len(sc) > 1 else 0.0
                self.inhib += INHIB_RATE * (frac - INHIB_TARGET) * max(spread, 1e-4)
            if self.temp > 1.0:               # NE: surprise widens the search
                j = 0.05 * (self.temp - 1.0) * self.rng.standard_normal(len(sc))
                out["rank"] = np.argsort(-(sc + j), kind="stable").tolist()
            self.steps_mem[sid] = (X, sc)
            self._steps_order.append(sid)
            while len(self.steps_mem) > self._steps_order.maxlen:
                self.steps_mem.pop(next(iter(self.steps_mem)), None)
        if self._want_reformulate and not out.get("stop"):
            out["reformulate"] = True
            out["why"] = "ne:surprise-reformulate"
            self._want_reformulate = False
        self.temp = 1.0 + 0.9 * (self.temp - 1.0)
        out["step_id"] = sid
        return out

    # ------------------------------------------------------------ learning
    def learn(self, reward):
        """Scalar path kept as the dopamine signal (third factor). When
        frozen (Shabbat) nothing is written."""
        if self.frozen:
            return None
        return super().learn(reward)

    def dopamine(self) -> float:
        """Friday scalar -> rate gain in [0.25, 1.75]; never the only signal."""
        return 1.0 + 0.75 * math.tanh(self.reward_ema)

    def credit(self, step_id, cand_idx, outcome) -> float | None:
        """Door hook: the page picked as candidate cand_idx at step step_id
        was read; outcome is its gate verdict dict. Returns err or None."""
        tgt = target_for(outcome)
        mem = self.steps_mem.get(step_id)
        if tgt is None or mem is None:
            return None
        X, _ = mem
        if not (0 <= cand_idx < X.shape[0]):
            return None
        delay = max(0, self.step - int(step_id) - 1)
        return self.learn_vec(X[cand_idx:cand_idx + 1], np.array([tgt], np.float32),
                              delays=[delay])[0]

    def learn_vec(self, X, targets, eta_scale: float = 1.0, weights=None,
                  store: bool = True, delays=None):
        """Dense credit (P2). X[K, n_in], targets[K] (nan = masked).
        err_k = tanh(score_k) - target_k, per neuron e-prop update."""
        X = np.asarray(X, np.float32)
        tg = np.asarray(targets, np.float32).reshape(-1)
        errs = [float("nan")] * len(tg)
        if self.frozen or self.circ.mode != "awake":
            return errs
        self._v2_fit()
        W = self.assoc.W
        eta0 = float(self.assoc.eta_eff) * self.dopamine() * eta_scale
        for k in range(len(tg)):
            if not np.isfinite(tg[k]):
                continue
            pre = self._gather(X[k])                      # [n_out, F]
            y = (pre * W).sum(axis=1)                     # per neuron
            score = float(y.mean())
            # ENSEMBLE gradient, NOT local: one shared tanh'(mean) for all neurons.
            # post' of the READOUT (tanh of the ensemble mean): the error is
            # measured there, so that is the derivative the trace must carry
            # (a per-neuron tanh' mixed two models -- measured: online
            # |err| 0.57 vs 0.37 without it)
            post_d = np.full(y.shape, 1.0 - math.tanh(score) ** 2, np.float32)
            err = math.tanh(score) - float(tg[k])
            errs[k] = err
            # delay-discounted delta rule (self.elig below is a diagnostic
            # trace only, never read by the update -- this is NOT e-prop): e = post' * pre, taken for THIS candidate
            # (each candidate is its own synapse event -- summing traces over
            # different candidates credited one link with another's outcome,
            # measured: held-out acc 0.27). The delay between the decision
            # and the verdict decays it by kappa^delay.
            delay = 0 if delays is None else int(delays[k])
            el = (KAPPA ** delay) * (post_d[:, None] * pre if self.flags["eprop"]
                                     else pre)
            self.elig *= KAPPA
            self.elig += el
            nrm = np.maximum((pre * pre).sum(axis=1), 1e-6)[:, None]
            g = el / nrm
            if self.flags["meta"]:
                g = g / (1.0 + self.meta_n / META_N)
                self.meta_n += (pre != 0)
            wk = 1.0 if weights is None else float(weights[k])
            dW = -eta0 * wk * err * g
            if self.flags["bcm"]:
                # BCM homeostatic term: a neuron whose drive y^2 runs above its
                # sliding threshold theta is gently depressed (stability only)
                over = np.maximum(y * y - self.theta, 0.0)[:, None]
                dW -= 0.01 * eta0 * wk * over * np.sign(y)[:, None] * pre / nrm
                self.theta += (y * y - self.theta) / BCM_TAU
            dW = np.where(np.isfinite(dW), dW, 0.0).astype(np.float32)
            W += dW
            if self.flags["fa"]:
                # feedback alignment: hidden code bits get B*err (B fixed,
                # random); their signed credit feeds the rewrite score
                cb = X[k, -self.code.n:] > 0
                self.fa_credit[cb] += self.B_fa[cb] * err
                self._bit_on[cb] += 0.05 * (-err - self._bit_on[cb])
            self._ne_observe(abs(err))
            self.err_log.append(err)
            self.n_vec += 1
            if store and self.flags["replay"]:
                self._replay_add(X[k], float(tg[k]), abs(err))
        return errs

    # ------------------------------------------------------------ NE surprise
    def _ne_observe(self, a: float):
        if not self.flags["ne"]:
            return
        self.ne_n += 1
        self.ne_fast += NE_FAST * (a - self.ne_fast)
        d = a - self.ne_slow
        self.ne_slow += NE_SLOW * d
        self.ne_var += NE_SLOW * (d * d - self.ne_var)
        sd = math.sqrt(max(self.ne_var, 1e-6))
        if self.ne_n > 20 and self.ne_fast > self.ne_slow + NE_SIGMA * sd:
            self.surprises += 1
            self.temp = 3.0
            self._want_reformulate = True
            self.meta_n *= 0.5                # re-open plasticity
            self.ne_fast = self.ne_slow       # one spike, one reset
            self._note("NE surprise #%d |err|=%.3f" % (self.surprises, a))

    # ------------------------------------------------------------ replay
    def _replay_add(self, x, tgt, pr):
        self.replay.append([x.astype(np.float32), tgt, (pr + 1e-3) ** REPLAY_ALPHA,
                            self.n_vec])
        if len(self.replay) > REPLAY_CAP:
            self.replay.pop(0)

    def sleep_replay(self, n: int = 64, beta: float | None = None, rng=None):
        """P5.2: prioritized replay at eta/3, old:new 1:1, IS-weighted.
        Returns mean |err| before replay on the replayed set."""
        if not self.replay or self.frozen:
            return None
        rng = rng or np.random.default_rng(self.seed + self.n_vec)
        if beta is None:
            beta = min(1.0, 0.4 + 0.6 * min(1.0, self.n_vec / 2000.0))
        N = len(self.replay)
        half = N // 2
        pools = [list(range(0, half)) or list(range(N)), list(range(half, N))]
        picks = []
        for pool in pools:
            if not pool:
                continue
            p = np.array([self.replay[i][2] for i in pool], np.float64)
            p /= p.sum()
            m = min(len(pool), max(1, n // 2))
            sel = rng.choice(len(pool), size=m, replace=True, p=p)
            for s in sel:
                i = pool[s]
                w = (1.0 / (N * p[s])) ** beta
                picks.append((i, w))
        wmax = max(w for _, w in picks)
        X = np.stack([self.replay[i][0] for i, _ in picks])
        T = np.array([self.replay[i][1] for i, _ in picks], np.float32)
        W = np.array([w / wmax for _, w in picks], np.float32)
        mode = self.circ.mode
        self.circ.mode = "awake"
        try:
            errs = self.learn_vec(X, T, eta_scale=1.0 / 3.0, weights=W, store=False)
        finally:
            self.circ.mode = mode
        for (i, _), e in zip(picks, errs):
            if np.isfinite(e):
                self.replay[i][2] = (abs(e) + 1e-3) ** REPLAY_ALPHA
        return float(np.nanmean(np.abs(errs)))

    def sleep(self, n_replay: int = 256, batch: int = 64):
        """The night (sleep_lora window): prioritized replay, then ONE
        homeostatic scaling pass. Returns (buffer |err| before, after)."""
        e0 = self.buffer_error()
        for _ in range(max(1, n_replay // batch)):
            self.sleep_replay(batch)
        if self.flags.get("homeo", True):
            self.homeostatic_scale()
        return e0, self.buffer_error()

    def buffer_error(self) -> float | None:
        """Mean |tanh(score) - target| over the whole replay buffer (no writes)."""
        if not self.replay:
            return None
        X = np.stack([r[0] for r in self.replay])
        T = np.array([r[1] for r in self.replay], np.float32)
        sc = np.asarray(self.assoc.predict_batch(X), np.float32).mean(axis=1)
        return float(np.mean(np.abs(np.tanh(sc) - T)))

    def homeostatic_scale(self, target: float = 0.5):
        """P5.1 nightly multiplicative scaling: each neuron's row of W is
        scaled so its mean |weight| moves toward the population target."""
        W = self.assoc.W
        m = np.abs(W).mean(axis=1)
        pop = float(m.mean()) if m.size else 0.0
        if pop <= 0:
            return
        # only runaway neurons (mean |w| > 2x the population) are scaled
        # down; a blanket pull toward the mean erased learned structure
        # (measured: replay+blanket scaling raised buffer |err| 0.53 -> 0.64)
        s = np.minimum(1.0, 2.0 * pop / np.maximum(m, 1e-9))
        W *= s[:, None].astype(np.float32)

    # ------------------------------------------------------------ state
    def state(self) -> dict:
        st = super().state()
        st["v2bio"] = {"elig": self.elig, "meta_n": self.meta_n, "theta": self.theta,
                       "inhib": self.inhib, "ne": [self.ne_fast, self.ne_slow,
                                                   self.ne_var, self.ne_n],
                       "temp": self.temp, "surprises": self.surprises,
                       "fa_credit": self.fa_credit, "n_vec": self.n_vec,
                       "replay": self.replay[-1024:], "flags": dict(self.flags)}
        return st

    def load(self, st=None):
        super().load(st)
        v = (st or {}).get("v2bio")
        if v:
            self.elig = np.asarray(v["elig"], np.float32)
            self.meta_n = np.asarray(v["meta_n"], np.float32)
            self.theta = np.asarray(v["theta"], np.float32)
            self.inhib = float(v["inhib"])
            self.ne_fast, self.ne_slow, self.ne_var, self.ne_n = v["ne"]
            self.temp = float(v["temp"])
            self.surprises = int(v["surprises"])
            self.fa_credit = np.asarray(v["fa_credit"], np.float64)
            self.n_vec = int(v["n_vec"])
            self.replay = [list(r) for r in v.get("replay", [])]
            self.flags.update(v.get("flags", {}))
            self._v2_fit()
        return self

    @classmethod
    def from_ckpt(cls, path, **kw):
        """Born as V2 at the checkpoint's size, then resumed (the base
        class-level load would have built a v1 MikoBrain)."""
        st = autosave.load(path)
        b = cls(sizes=st.get("sizes"), seed=int(st.get("seed", 613)), **kw)
        return b.load(st)

    def gauges(self) -> dict:
        g = super().gauges()
        g.update({"v2_n_vec": self.n_vec, "v2_surprises": self.surprises,
                  "v2_inhib": round(self.inhib, 4), "v2_temp": round(self.temp, 3),
                  "v2_replay": len(self.replay), "frozen": self.frozen})
        return g
