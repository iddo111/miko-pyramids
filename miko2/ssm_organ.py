"""MIKO state-space organ.

Vanilla: Mamba selective SSM (input-dependent Delta,B,C; ZOH-style discretized A; linear-time scan)
Novel: carried ALONG A WEB CRAWL as MIKO's constant-size memory; its state h conditions
       (a) outlink scoring, (b) a keep-in-memory gate, (c) a stop/branch gate; online-trained
       from the crawl's own outcome scalar (Friday law), autosaved inside the brain checkpoint,
       switchable (MIKO_SSM=1) so the old path runs untouched.

Pure PyTorch reference selective scan, no custom CUDA. Rollback: unset MIKO_SSM / delete this file.
"""
from __future__ import annotations
import math, os, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HASH_DIM = 256


def hash_feats(d, prefix="", dim=HASH_DIM):
    """Presence-only hashed encoding of a feature dict (stable crc32, no python hash())."""
    v = np.zeros(dim, np.float32)
    for k, val in (d or {}).items():
        if val is None or val is False or val == 0:
            continue
        key = "%s%s=%s" % (prefix, k, val if isinstance(val, str) else "")
        i = zlib.crc32(key.encode("utf-8")) % dim
        mag = 1.0 if isinstance(val, str) else min(1.0, math.log1p(abs(float(val))) / 3.0)
        v[i] = max(v[i], mag)
    return v


class SelectiveSSM(nn.Module):
    """h in R^{D x N}. h_t = exp(dt*A) h_{t-1} + dt*B_t*x_t ; y_t = C_t.h_t + Dskip*x_t."""

    def __init__(self, d_in=HASH_DIM, d_model=32, d_state=64, dt_min=1e-5, dt_max=0.1):
        super().__init__()
        self.D, self.N = d_model, d_state
        self.inp = nn.Linear(d_in, d_model)
        self.x_dt = nn.Linear(d_model, d_model)
        self.x_B = nn.Linear(d_model, d_state)
        self.x_C = nn.Linear(d_model, d_state)
        # S4D-real init: A = -(1..N); dt bias log-uniform so timescales span 10..1e5 steps
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(d_model, 1))
        self.Dskip = nn.Parameter(torch.ones(d_model))
        dt = torch.exp(torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.x_dt.bias.data = dt + torch.log(-torch.expm1(-dt))  # inverse softplus
        self.x_dt.weight.data *= 0.1

    def zero_state(self):
        return torch.zeros(self.D, self.N)

    def params_t(self, u):
        """u [...,d_in] -> x, dt, B, C (input-dependent: the selective part)."""
        x = F.silu(self.inp(u))
        dt = F.softplus(self.x_dt(x))
        return x, dt, self.x_B(x), self.x_C(x)

    def step(self, h, u):
        x, dt, B, C = self.params_t(u)
        A = -torch.exp(self.A_log)                              # [D,N]
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # [D,N]
        h = dA * h + (dt * x).unsqueeze(-1) * B.unsqueeze(-2)   # [D,N]
        y = (h * C.unsqueeze(-2)).sum(-1) + self.Dskip * x      # [D]
        return h, y

    def scan(self, U, h0=None):
        """U [T,d_in] or [B,T,d_in] -> y [..,T,D], h_T. Sequential reference scan."""
        sq = U.dim() == 2
        if sq:
            U = U.unsqueeze(0)
        x, dt, B, C = self.params_t(U)                          # [B,T,*]
        A = -torch.exp(self.A_log)
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # [B,T,D,N]
        dBx = (dt * x).unsqueeze(-1) * B.unsqueeze(2)           # [B,T,D,N]
        h = torch.zeros(U.shape[0], self.D, self.N) if h0 is None else h0
        hs = []
        for t in range(U.shape[1]):
            h = dA[:, t] * h + dBx[:, t]
            hs.append(h)
        H = torch.stack(hs, 1)                                  # [B,T,D,N]
        y = (H * C.unsqueeze(2)).sum(-1) + self.Dskip * x
        return (y[0], h[0]) if sq else (y, h)


class SSMOrgan(nn.Module):
    """Crawl-facing wrapper: carries h, scores links, keep/stop gates, learns online."""

    def __init__(self, d_model=32, d_state=64, seed=613, lr=2e-3):
        super().__init__()
        torch.manual_seed(seed)
        self.ssm = SelectiveSSM(HASH_DIM, d_model, d_state)
        self.lnk = nn.Linear(HASH_DIM, d_model)
        self.q = nn.Linear(d_model, d_model)
        self.score = nn.Linear(d_model, 1)
        self.keep = nn.Linear(d_model, 1)
        self.stop = nn.Linear(d_model, 1)
        self.register_buffer("h", self.ssm.zero_state())
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.steps = 0
        self._pend = None   # (h_prev, u, link_vec) for the one-step credit
        self.last_y = torch.zeros(d_model)

    def link_scores(self, y, link_vecs):
        L = torch.tanh(self.lnk(link_vecs) + self.q(y))
        return self.score(L).squeeze(-1)

    @torch.no_grad()
    def observe(self, page_feats, run_feats=None):
        u = torch.from_numpy(np.maximum(hash_feats(page_feats, "p"), hash_feats(run_feats, "r")))
        h_prev = self.h.clone()
        h, y = self.ssm.step(self.h, u)
        self.h = h
        self.last_y = y
        self.steps += 1
        self._pend = (h_prev, u, None)
        return y

    @torch.no_grad()
    def rank_links(self, link_feat_dicts):
        if not link_feat_dicts:
            return np.zeros(0, np.float32)
        V = torch.from_numpy(np.stack([hash_feats(f, "l") for f in link_feat_dicts]))
        s = self.link_scores(self.last_y, V)
        if self._pend is not None:
            self._pend = (self._pend[0], self._pend[1], V[int(torch.argmax(s))])
        return s.numpy()

    @torch.no_grad()
    def gates(self):
        return (float(torch.sigmoid(self.keep(self.last_y))), float(torch.sigmoid(self.stop(self.last_y))))

    def learn(self, reward):
        """One-step credit (h_prev detached): link scorer, keep gate and the selective
        projections (dt,B,C) are pushed toward the outcome scalar. Truncated on purpose."""
        if self._pend is None or self._pend[2] is None or not math.isfinite(reward):
            return None
        h_prev, u, lv = self._pend
        r = max(-1.0, min(1.0, float(reward)))
        _, y = self.ssm.step(h_prev, u)
        s = self.link_scores(y, lv.unsqueeze(0))[0]
        k = torch.sigmoid(self.keep(y))[0]
        loss = (torch.tanh(s) - r) ** 2 + (k - float(r > 0)) ** 2
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()
        self._pend = None
        return float(loss)

    # AUTOSAVE (plain numpy so the brain pickle stays torch-free)
    def _cv(self, o):
        if torch.is_tensor(o):
            return o.detach().cpu().numpy()
        if isinstance(o, dict):
            return {k: self._cv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self._cv(v) for v in o]
        return o

    def state_np(self):
        return {"sd": self._cv(self.state_dict()), "steps": self.steps,
                "opt": self._cv(self.opt.state_dict())}

    def load_np(self, st):
        self.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in st["sd"].items()})
        self.steps = int(st["steps"])

        def tv(o):
            if isinstance(o, np.ndarray):
                return torch.from_numpy(o)
            if isinstance(o, dict):
                return {k: tv(v) for k, v in o.items()}
            if isinstance(o, list):
                return [tv(v) for v in o]
            return o
        try:
            self.opt.load_state_dict(tv(st["opt"]))
        except Exception:
            pass  # optimizer moments are a nicety; weights + h + counters are the law
        return self


class SSMWrapBrain:
    """Wraps any MIKO brain. Same interface; old brain's decisions stay, SSM re-blends the rank,
    adds keep/branch hints, and may only ADD a stop (never remove one)."""
    SSM_MIX = float(os.environ.get("MIKO_SSM_MIX", "0.3"))
    STOP_P = float(os.environ.get("MIKO_SSM_STOP_P", "0.95"))

    def __init__(self, inner, organ=None):
        self.inner = inner
        self.ssm = organ or SSMOrgan()
        self.KIND = inner.KIND  # checkpoints stay compatible with the old path

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @staticmethod
    def _split(sparks):
        if isinstance(sparks, dict):
            return sparks.get("page") or {}, sparks.get("run") or {}, sparks.get("links") or []
        return {}, {}, []

    def one_step(self, sparks):
        act = self.inner.one_step(sparks)
        page, run, links = self._split(sparks)
        try:
            self.ssm.observe(page, run)
            n = len(links)
            if n and act.get("rank"):
                s = self.ssm.rank_links(links)
                inner_rank = [i for i in act["rank"] if 0 <= i < n]
                base = np.zeros(n, np.float32)
                for pos, i in enumerate(inner_rank):
                    base[i] = (n - pos) / n
                z = (s - s.mean()) / (s.std() + 1e-6) if n > 1 else s
                comb = (1 - self.SSM_MIX) * base + self.SSM_MIX * (1 / (1 + np.exp(-z)))
                act["rank"] = [int(i) for i in np.argsort(-comb, kind="stable")]
            keep, stop_p = self.ssm.gates()
            act["ssm_keep"] = keep
            act["ssm_stop_p"] = stop_p
            act["ssm_branch"] = bool(stop_p > 0.5 and keep > 0.5)  # dry here but worth branching
            if stop_p > self.STOP_P and int(run.get("pages_read", 0) or 0) >= 6 and not act.get("stop"):
                act["stop"], act["why"] = True, "ssm:stop-gate"
        except Exception as e:  # the organ must never take the crawl down
            act["ssm_error"] = "%s: %s" % (type(e).__name__, e)
        return act

    def learn(self, reward):
        try:
            self.ssm.learn(float(reward))
        except Exception:
            pass
        return self.inner.learn(reward)

    def state(self):
        st = self.inner.state()
        st["ssm"] = {"organ": self.ssm.state_np(), "h": self.ssm.h.numpy().copy()}
        return st

    def load(self, st):
        self.inner.load(st)
        s = st.get("ssm")
        if s:
            self.ssm.load_np(s["organ"])
            self.ssm.h = torch.from_numpy(np.asarray(s["h"]))
        return self
