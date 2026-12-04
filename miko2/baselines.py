# -*- coding: utf-8 -*-
"""V2-BIO P1 baselines, same door contract as MikoBrain (one_step/learn/state/load).

  BM25Brain   lexical ranker on the anchor/url overlap the door already computes
              (anchor_q_overlap, i.e. term-frequency match; no learning).
              NOTE: true BM25 over the anchor needs the query in the sparks --
              the door passes only the overlap count. Labelled bm25-lite.
  MLPBrain    # NON-BIO vanilla baseline: 2-layer MLP, Adam, trained on the SAME
              sparks and the SAME dense targets (credit()), parameter count
              matched to MikoBrain at birth.
Select with MIKO_BRAIN=bm25|mlp|stub|v1|v2 (default v2) via brain_stub.load_brain.
"""
from __future__ import annotations

import math

import numpy as np

from alma_lang.bio_v2 import target_for
from alma_lang.miko_brain import FEAT_DIM, _encode_feats


def _stop_rule(run, best, n_links):
    pages = int(run.get("pages_read", 0) or 0)
    y3 = float(run.get("yield_last3", 1.0) or 0.0)
    refs = int(run.get("reformulations", 0) or 0)
    if pages >= 3 and y3 == 0.0 and refs >= 1:
        return True, "base:reformulated-and-still-dry"
    return False, "base:keep-digging"


class BM25Brain:
    KIND = "bm25"

    def __init__(self, seed=0):
        self.step = 0

    def one_step(self, sparks):
        links = sparks.get("links") or []
        sc = [float(f.get("anchor_q_overlap", 0)) - 0.01 * float(f.get("depth", 0))
              for f in links]
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        stop, why = _stop_rule(sparks.get("run") or {}, max(sc) if sc else 0, len(sc))
        run = sparks.get("run") or {}
        ref = bool(int(run.get("pages_read", 0) or 0) >= 2
                   and float(run.get("yield_last3", 1.0) or 0.0) == 0.0)
        self.step += 1
        return {"rank": order, "reformulate": ref, "new_query": None,
                "stop": stop, "why": why, "step_id": self.step}

    def learn(self, reward):
        return None

    def state(self):
        return {"kind": self.KIND, "step": self.step}

    def load(self, st):
        self.step = int(st.get("step", 0))
        return self


class MLPBrain:  # NON-BIO (Gili): the vanilla baseline the bio brain must beat
    KIND = "mlp"

    def __init__(self, n_params: int | None = None, seed: int = 613, lr: float = 1e-3):
        if n_params is None:
            from alma_lang.miko_brain import MikoBrain
            n_params = MikoBrain(seed=seed).size_slots()
        d = 2 * FEAT_DIM
        self.h = max(2, int(round((n_params - 1) / (d + 2))))
        rng = np.random.default_rng(seed)
        self.p = {"W1": (rng.standard_normal((d, self.h)) / math.sqrt(d)).astype(np.float32),
                  "b1": np.zeros(self.h, np.float32),
                  "W2": (rng.standard_normal(self.h) / math.sqrt(self.h)).astype(np.float32),
                  "b2": np.zeros(1, np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.lr = lr
        self.step = 0
        self.mem: dict = {}
        self.n_params = sum(v.size for v in self.p.values())

    def _X(self, sparks):
        page, run = sparks.get("page") or {}, sparks.get("run") or {}
        ctx = (_encode_feats(page, "p", FEAT_DIM) + _encode_feats(run, "r", FEAT_DIM)).clip(0, 1)
        L = [_encode_feats(f, "l", FEAT_DIM) for f in (sparks.get("links") or [])]
        if not L:
            return None
        return np.stack([np.concatenate([ctx, l]) for l in L]).astype(np.float32)

    def _fwd(self, X):
        z = X @ self.p["W1"] + self.p["b1"]
        a = np.tanh(z)
        return a, a @ self.p["W2"] + self.p["b2"][0]

    def one_step(self, sparks):
        X = self._X(sparks)
        self.step += 1
        rank, best = [], 0.0
        if X is not None:
            _, s = self._fwd(X)
            rank = np.argsort(-s, kind="stable").tolist()
            best = float(s[rank[0]])
            self.mem[self.step] = X
            if len(self.mem) > 64:
                self.mem.pop(next(iter(self.mem)))
        stop, why = _stop_rule(sparks.get("run") or {}, best, len(rank))
        return {"rank": rank, "reformulate": False, "new_query": None,
                "stop": stop, "why": why, "step_id": self.step}

    def learn(self, reward):
        return None   # the scalar is not used: same dense targets as v2

    def credit(self, step_id, cand_idx, outcome):
        tgt = target_for(outcome)
        X = self.mem.get(step_id)
        if tgt is None or X is None or not (0 <= cand_idx < len(X)):
            return None
        return self.fit(X[cand_idx:cand_idx + 1], np.array([tgt], np.float32))

    def fit(self, X, T):
        a, s = self._fwd(X)
        y = np.tanh(s)
        err = y - T
        g_s = err * (1 - y * y)
        g = {"W2": a.T @ g_s, "b2": np.array([g_s.sum()], np.float32)}
        g_a = np.outer(g_s, self.p["W2"]) * (1 - a * a)
        g["W1"] = X.T @ g_a
        g["b1"] = g_a.sum(0)
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return float(np.mean(err))

    def state(self):
        return {"kind": self.KIND, "step": self.step, "t": self.t,
                "p": {k: v.copy() for k, v in self.p.items()},
                "m": self.m, "v": self.v}

    def load(self, st):
        self.step, self.t = int(st["step"]), int(st["t"])
        self.p = {k: np.asarray(v, np.float32) for k, v in st["p"].items()}
        self.m, self.v = st["m"], st["v"]
        return self
