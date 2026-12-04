#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ELLAssoc -- the TwoBead synapse in ELL (slot) form, with 3-D growth and prune.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md section 12.1 (layout), 12.4 (growth and
prune, exactly), 12.10 (state table). Section 12 wins over section 11. The MATH of every
synapse slot is alma_lang/synapse2.py TwoBeadAssoc's, unchanged (8.6, 9.4, 9.9).

WHAT IS BROKEN / WHAT IS ONLY ASSUMED (said first, per Iddo's law):
  * NOTHING HERE HAS TOUCHED A LIVING CHILD. Every number was measured on synthetic data by
    alma_lang/test_synapse3.py and alma_lang/bench_synapse3.py (PC, and eran4 v4-lab for
    CUDA). Nothing is wired into kita_v3.py -- that is the integrator's (HANDOVER file).
  * THE GROWTH SCORE DOES NOT LOOK AT RELEVANCE. score_ij = a_i * e_j * (eps + k(d_ij)) is
    activity x hunger x proximity (12.4, verbatim). Nothing in it says "this axon predicts
    this neuron's error". Relevance is found only by grow-then-prune: a slot opens, learns,
    and is freed if its debiased slow bead stays small. With near-uniform activity the score
    ranking is nearly FIXED (the nearest / most active free candidate wins every event), so
    a freed slot tends to be re-opened on the same axon. test_synapse3.py test (4) measures
    whether a 16-of-512 column still finds its inputs; read its printed numbers before
    trusting growth on the child.
  * PRUNE uses the RUNNING bias product D (the same one relax() uses): S_hat = S/(1-D).
    Spec 12.4 writes the closed form 1-exp(-age*GROW_EVERY/ts_ij). The two agree for a slot
    that has only relaxed, but the closed form (a) ignores consolidation (D *= 1-c) and
    (b) saturates with the 5-bit age at 31 events. D is exact by construction, so D is used.
    Deliberate deviation, flagged for Fable.
  * "KEPT" (the growth drive's sensor) needs "passed 3 eligible checks". The 8-bit meta has
    no room for a pass counter (2 bits patience + 1 bit unchecked + 5 bits age), so a slot
    of the new cohort (unchecked bit set) is KEPT at the first prune check at which
    age >= KEEP_AGE growth events, KEEP_AGE = GRACE + 3 * PRUNE_EVERY/GROW_EVERY = 27 with
    the shipped schedule (= 27,648 steps, the spec's "~27.6k steps lag"). A proxy, said so.
  * FANIN_MIN "priority" is implemented as: a column with fewer than FANIN_MIN occupied slots
    is processed at EVERY growth event (not only in its eighth) and its per-event cap is
    raised to reach FANIN_MIN. The THRESHOLD still applies to it (12.4: threshold, not quota).
    An underfull column whose candidates all score below the mean of its own slots stays
    underfull. An EMPTY column has threshold 0 (no occupied slots to average), so it opens
    any candidate with a positive score.
  * finite tau_ltm is NOT supported here (TwoBeadAssoc decays S toward its dense ROW mean,
    which has no slot meaning). BIRTH["TAU_LTM"] = inf ships; a finite value raises.
  * grow_rows() REBUILDS every candidate list (new axons are neighbours of old neurons).
    Deterministic, but it costs a birth-sized candidate build (measured in the bench).
    grow_cols()/grow_rows() reallocate (concatenate); the spec's NEURO_BLOCK over-allocation
    is NOT implemented.

LAYOUT (12.1), per post-neuron j, slot f in [0, F):
    idx  int32 [out, F]   input axon of the slot, -1 = free
    W    f32   [out, F]   FAST bead      S  f32 [out, F]  SLOW bead
    D    f32   [out, F]   running bias product (1 at a fresh slot, 0 when free or inherited)
    Ff   f32   [out, F]   1-exp(-RELAX_EVERY/tf_ij)   (not persisted; rebuilt from the body)
    Es   f32   [out, F]   exp(-RELAX_EVERY/ts_ij)     (not persisted; rebuilt from the body)
    meta u8    [out, F]   bits 0-1 prune patience, bit 2 "unchecked" (new-cohort), bits 3-7
                          age in growth events saturating at 31
    a    f32   [in]       EMA of |x_i|        e  f32 [out]  EMA of |err_j|
  The gather uses x extended by ONE zero (x_ext[n_in] = 0), so idx = -1 reads 0 by Python's
  wrap-around. That is why appending input axons never has to touch idx.

INVARIANT (finite_check): a free slot has W = S = D = Ff = Es = 0 and meta = 0.

GROWDRIVE (claude-cli-GROWDRIVE, 2026-09-23, v4.x proposal -- NOT deployed until Fable signs):
  * GROW_SCORE="filo" = the BIOLOGICAL core (biogrow.py's rule, proven on test (4), now in
    the base class, numpy AND torch/GB10). Filopodia: at every growth event each column of the
    NEXT event's set sends out a random p_touch share of its candidate contacts (a coprime
    stride over its candidate list -> unique, O(n) to draw). Only a touching contact keeps an
    NMDA-like coincidence tag  Tc <- (1-r) Tc + r * x_i * d_j  (d_j = this step's signed error,
    the third factor). The column's own slots keep the same tag on its PRUNE_SAMPLE positions
    (Ts), which sets the bar. At the event: score = |Tc| * (eps + k(d)); bar = THETA_G * mean
    over occupied sampled slots of |Ts| * (eps + k); then filopodia retract and re-extend
    (window reset). Declared bias: E[x_i d_j] IS the local delta gradient on a linear readout.
    Cost: only the next event's columns are traced (1/ROUND_ROBIN of them + the underfull ones);
    the tag of a retracted filopodium is dropped (biogrow's decays by (1-r)^GROW_EVERY ~ 1e-7).
    A column that becomes underfull BETWEEN events was not traced and opens nothing until its
    next event (said, not hidden).
  * "gradient" (the 64-step replay ring) stays as the OPTIONAL cyborg add-on.
  * grow(cap_mult=, theta_g=) and prune(theta_p=) are the trophic organ's EFFECTORS
    (alma_lang/trophic.py): they change how many sprouts open and how strict the keep-bar is.
  * FULL COLUMNS: grow() skips a column with 0 free slots (no overwrite, no exception). That was
    silent; gauges() now reports full_cols and full_frac.

BACKENDS: ONE class, `xp='numpy'|'torch'`, `device='cpu'|'cuda'`. state() always returns
host numpy arrays, so a checkpoint written on the GB10 loads on a CPU-only box and back.

THE RNG: there is none at life time. Body draws (tf/ts/gf/gs) are TwoBeadAssoc's draw,
verbatim, for the birth block; appended blocks draw from default_rng(seed_from_tag(...)).
Positions are default_rng(seed_from_tag(tag)).random((n, 3)) -- prefix-stable, no rng state.
Growth and prune are deterministic functions of the persisted state.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

try:
    from kita.constants_v3 import BEHAVIOUR, BIRTH
    from alma_lang.entropy import seed_from_tag
except ImportError:  # running without the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kita.constants_v3 import BEHAVIOUR, BIRTH
    from alma_lang.entropy import seed_from_tag

_F32 = np.float32
STATE_VERSION = 1

# ---------------------------------------------------------------- ELL constants (12.1, 12.4)
# The integrator moves these into kita/constants_v3.py (this lane does not own that file).
ELL_BIRTH = {
    "F_A": 1024,          # channel A slots per post-neuron
    "F_VF": 256,          # V_f
    "F_P": 512,           # door predictors
    "F_V": 512,           # video eye
    "SIGMA_GROW": 0.15,   # 3-D kernel width; candidate radius = 3 sigma
    "CAND": 4096,         # candidate list cap per post-neuron
    "FANIN_BIRTH": 64,    # Eran's fresh birth: slots per neuron by 3-D proximity
    "GROW_BUF": 64,       # last-B (x, err) ring for GROW_SCORE="gradient" (a shape: BIRTH)
}
ELL_BEHAVIOUR = {
    "GROW_EVERY": 1024,        # awake steps between growth events (the integrator's clock)
    "PRUNE_EVERY": 8192,       # awake steps between prune checks (+ once per sleep)
    "THETA_G": 1.0,            # [IDDO] open when score > THETA_G * mean(score of j's slots)
    "EPS_G": 0.05,             # score floor term eps in (eps + k(d))
    "GROW_CAP_FRAC": 0.05,     # at most ceil(0.05 * free_j) per event
    "THETA_P": 0.05,           # prune when |S_hat|*a < THETA_P * median over the column
    "PRUNE_PATIENCE": 3,       # consecutive weak checks before a slot is freed (<= 3: 2 bits)
    "PRUNE_GRACE": 3,          # age (growth events) before a slot can be checked
    "FANIN_MIN": 16,           # growth priority below this; prune never goes below it
    "PRUNE_SAMPLE": 64,        # fixed sample of slot positions for the column median
    "KEEP_AGE": 27,            # GRACE + 3*PRUNE_EVERY/GROW_EVERY (the 'kept' proxy, <= 31)
    "EMA_RATE": 1.0 / 1024,    # a (pre) and e (post) EMA rate per learn step
    "ROUND_ROBIN": 8,          # columns processed in eighths
    # "activity" = 12.4 verbatim: a_i*e_j*(eps+k). "gradient" = RULED for the child (12.15.1,
    # proven in P2): |mean over the last GROW_BUF steps of x_i*err_j| * (eps+k) (RigL-style).
    # See test_synapse3.py test (4): the spec score MEASURED fails the 16-of-512 toy. This
    # module default stays "activity" for the organ's own tests; kita_v4 ALWAYS passes the
    # ruled value from constants_v3.STRINGS (knobs_from_cli), for A, V_f and every door organ.
    "GROW_SCORE": "activity",
    # GROWDRIVE: the filopodia score's two knobs ("filo" only)
    "FILO_P_TOUCH": 0.5,       # share of a column's candidate contacts touching at a time
    "FILO_RATE": 1.0 / 64,     # tag EMA rate per learn step (NMDA/calcium window ~64 steps)
}
GROW_SCORES = ("activity", "gradient", "filo")

_P_MASK = np.uint8(0b011)
_U_BIT = np.uint8(0b100)
_AGE_SHIFT = 3
_AGE_MAX = 31
_NOT_P = 0xFC     # meta & _NOT_P clears the patience bits
_NOT_U = 0xFB     # meta & _NOT_U clears the unchecked bit

_REQUIRED_KEYS = (
    "v", "cls", "n_in", "n_out", "F", "idx", "W", "S", "D", "meta", "a", "e",
    "tf", "ts", "gf", "gs", "xyz_in", "xyz_out", "xyz_in_sha", "xyz_out_sha",
    "tag_in", "tag_out", "sigma", "cand", "seed", "tau_fast", "tau_slow", "neuron_gain",
    "tau_ltm", "blocks_in", "blocks_out", "t", "bias_scale", "eta_gain", "salience",
    "occupied", "grown_total", "freed_total", "kept", "freed_after_grace", "n_epoch",
    "n_grow_events", "n_prune_checks", "grown_last", "freed_last", "kept_last",
    "n_learn", "n_relax", "n_consolidate", "n_skipped", "cand_cap", "xp", "device",
    "grow_buf", "xbuf", "dbuf", "bpos", "bfill")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def xyz_for(tag: str, n: int) -> np.ndarray:
    """Positions in [0,1)^3 for a space. Prefix-stable: xyz_for(t, n+k)[:n] == xyz_for(t, n)."""
    return np.random.default_rng(seed_from_tag("xyz:" + str(tag))).random((int(n), 3)) \
        .astype(_F32)


def _space(tag, n: int) -> list:
    """Normalise a space spec to its BLOCK TABLE [[tag, n0, k], ...] (12.3/12.4: positions
    per space AND per block). A plain str is one block covering the whole axis."""
    if isinstance(tag, str):
        return [[tag, 0, int(n)]]
    out, n0 = [], 0
    for t, k in tag:
        out.append([str(t), n0, int(k)])
        n0 += int(k)
    if n0 != int(n):
        raise ValueError(f"block table covers {n0} units, the axis has {n}")
    return out


def xyz_space(blocks) -> np.ndarray:
    """Positions of a whole axis from its block table: each block draws from its own tag,
    so appending a block never moves an old unit (and needs no rng state)."""
    return np.vstack([xyz_for(t, k) for t, _n0, k in blocks]).astype(_F32) if blocks \
        else np.zeros((0, 3), _F32)


def _cos_np(a, b) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b) / (na * nb) if na > 1e-9 and nb > 1e-9 else 0.0


# =============================================================================== backend
class _Ops:
    """The xp switch. Every array op the class needs, once for numpy and once for torch."""

    def __init__(self, xp: str, device: str):
        self.name = str(xp)
        self.device = str(device)
        self.torch = self.name == "torch"
        if self.torch:
            import torch
            self.T = torch
            self.dev = torch.device(self.device)
            self._dt = {"f32": torch.float32, "i32": torch.int32, "i64": torch.int64,
                        "u8": torch.uint8, "bool": torch.bool, "f64": torch.float64}
        elif self.name == "numpy":
            if self.device != "cpu":
                raise ValueError("xp='numpy' runs on device='cpu' only")
            self._dt = {"f32": np.float32, "i32": np.int32, "i64": np.int64,
                        "u8": np.uint8, "bool": np.bool_, "f64": np.float64}
        else:
            raise ValueError(f"xp must be 'numpy' or 'torch', got {xp!r}")

    # --- construction / transfer
    def zeros(self, shape, dt="f32"):
        if self.torch:
            return self.T.zeros(shape, dtype=self._dt[dt], device=self.dev)
        return np.zeros(shape, self._dt[dt])

    def full(self, shape, val, dt="f32"):
        if self.torch:
            return self.T.full(shape, val, dtype=self._dt[dt], device=self.dev)
        return np.full(shape, val, self._dt[dt])

    def arange(self, n, dt="i64"):
        if self.torch:
            return self.T.arange(int(n), dtype=self._dt[dt], device=self.dev)
        return np.arange(int(n), dtype=self._dt[dt])

    def asarr(self, x, dt="f32"):
        if self.torch:
            if isinstance(x, self.T.Tensor):
                return x.to(device=self.dev, dtype=self._dt[dt])
            return self.T.as_tensor(np.ascontiguousarray(np.asarray(x, self._dt_np(dt))),
                                    device=self.dev)
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        return np.asarray(x, self._dt[dt])

    def copyarr(self, x, dt):
        """A fresh, owned array on this backend (never a view of the caller's data)."""
        if self.torch:
            if isinstance(x, self.T.Tensor):
                return x.detach().to(device=self.dev, dtype=self._dt[dt]).clone()
            return self.T.tensor(np.ascontiguousarray(np.asarray(x, self._dt_np(dt))),
                                 device=self.dev)
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        return np.array(x, self._dt[dt], copy=True)

    @staticmethod
    def _dt_np(dt):
        return {"f32": np.float32, "i32": np.int32, "i64": np.int64, "u8": np.uint8,
                "bool": np.bool_, "f64": np.float64}[dt]

    def np(self, a):
        """Host numpy COPY."""
        if self.torch:
            return a.detach().cpu().numpy().copy()
        return np.array(a, copy=True)

    def cat(self, parts, axis=0):
        if self.torch:
            return self.T.cat(parts, dim=axis)
        return np.concatenate(parts, axis=axis)

    # --- elementwise
    def exp(self, a):
        return self.T.exp(a) if self.torch else np.exp(a)

    def expm1(self, a):
        return self.T.expm1(a) if self.torch else np.expm1(a)

    def abs(self, a):
        return self.T.abs(a) if self.torch else np.abs(a)

    def where(self, c, a, b):
        return self.T.where(c, a, b) if self.torch else np.where(c, a, b)

    def maximum_scalar(self, a, s):
        if self.torch:
            return self.T.clamp(a, min=float(s))
        return np.maximum(a, a.dtype.type(s))

    def minimum(self, a, b):
        return self.T.minimum(a, b) if self.torch else np.minimum(a, b)

    def maximum(self, a, b):
        return self.T.maximum(a, b) if self.torch else np.maximum(a, b)

    def isfinite_all(self, a) -> bool:
        if self.torch:
            return bool(self.T.isfinite(a).all().item())
        return bool(np.isfinite(a).all())

    # --- reductions
    def rowdot(self, a, b):
        if self.torch:
            return (a * b).sum(1)
        return np.einsum("jf,jf->j", a, b)

    def sum(self, a, axis=None):
        if self.torch:
            return a.sum() if axis is None else a.sum(axis)
        return a.sum() if axis is None else a.sum(axis=axis)

    def count(self, m, axis=None):
        if self.torch:
            return m.sum(dtype=self.T.int64) if axis is None else m.sum(axis, dtype=self.T.int64)
        return np.count_nonzero(m) if axis is None else np.count_nonzero(m, axis=axis) \
            .astype(np.int64)

    def item(self, a):
        return a.item() if self.torch else (a.item() if hasattr(a, "item") else a)

    # --- ordering
    def sort_rows(self, a):
        """Ascending, stable, along axis 1: (values, indices int64)."""
        if self.torch:
            v, i = self.T.sort(a, dim=1, stable=True)
            return v, i
        i = np.argsort(a, axis=1, kind="stable")
        return np.take_along_axis(a, i, axis=1), i

    def take_rows(self, a, ind):
        if self.torch:
            return self.T.gather(a, 1, ind.to(self.T.int64))
        return np.take_along_axis(a, ind, axis=1)

    def topk_rows(self, a, k):
        """k largest per row, sorted descending: (values, indices int64)."""
        if self.torch:
            v, i = self.T.topk(a, int(k), dim=1, largest=True, sorted=True)
            return v, i
        n = a.shape[1]
        if k < n:
            part = np.argpartition(-a, int(k) - 1, axis=1)[:, :int(k)]
        else:
            part = np.broadcast_to(np.arange(n), a.shape).copy()
        vals = np.take_along_axis(a, part, axis=1)
        order = np.lexsort((part, -vals), axis=1)       # score desc, then index asc
        return np.take_along_axis(vals, order, axis=1), np.take_along_axis(part, order, axis=1)

    def searchsorted(self, sorted1d, q):
        if self.torch:
            return self.T.searchsorted(sorted1d, q)
        return np.searchsorted(sorted1d, q)

    def nonzero(self, m):
        if self.torch:
            return tuple(self.T.nonzero(m, as_tuple=True))
        return np.nonzero(m)


# =============================================================================== the class
class ELLAssoc:
    """TwoBeadAssoc in slot form. See the module docstring for the layout and the caveats.

    Construct EMPTY (every slot free) and then either
      * connect_dense()                 all slots occupied, idx[j, f] = f  (needs F == n_in),
                                        a fresh TwoBead birth (D = 1) -- test (1)'s twin;
      * from_dense_topk(W, F)           12.3 inheritance: top-F by |W| per column, W = S;
      * fill_by_proximity(fanin)        Eran's fresh birth: FANIN_BIRTH per neuron by 3-D
                                        proximity (deterministic, seed_from_tag);
      * connect(cols, rows)             low level: open these (j, i) pairs as fresh slots;
      * grow() / prune()                life.
    """

    # ------------------------------------------------------------------ birth
    def __init__(self, n_in: int, n_out: int, F: int,
                 eta: float = BEHAVIOUR["ETA_A"], err: str = "cos", seed: int = 0,
                 xp: str = "numpy", device: str = "cpu",
                 tag_in="in", tag_out="out",
                 sigma: float = ELL_BIRTH["SIGMA_GROW"], cand_cap: int = ELL_BIRTH["CAND"],
                 tau_fast: tuple = (BIRTH["TAU_FAST_MIN"], BIRTH["TAU_FAST_MAX"]),
                 tau_slow: tuple = (BIRTH["TAU_SLOW_MIN"], BIRTH["TAU_SLOW_MAX"]),
                 neuron_gain: tuple = (BIRTH["NEURON_GAIN_MIN"], BIRTH["NEURON_GAIN_MAX"]),
                 tau_ltm: float = BIRTH["TAU_LTM"],
                 relax_every: int = BEHAVIOUR["RELAX_EVERY"],
                 eta_min: float = BEHAVIOUR["ETA_MIN"], eta_max: float = BEHAVIOUR["ETA_MAX"],
                 salience_max: float = 1.0 + BEHAVIOUR["B_SALIENCE"],
                 knobs_from_cli: dict | None = None, build_candidates: bool = True,
                 grow_buf: int = ELL_BIRTH["GROW_BUF"],
                 **ell_knobs):
        if math.isfinite(float(tau_ltm)):
            raise NotImplementedError("ELLAssoc: finite tau_ltm has no slot meaning; "
                                      "BIRTH['TAU_LTM'] = inf ships (see module docstring)")
        self.n_in, self.n_out, self.F = int(n_in), int(n_out), int(F)
        if self.F < 1 or self.n_in < 1 or self.n_out < 1:
            raise ValueError("ELLAssoc: n_in, n_out, F must be >= 1")
        self.o = _Ops(xp, device)
        self.xp, self.device = self.o.name, self.o.device
        # ---- BEHAVIOUR knobs (B1: this run's launch line wins over the checkpoint)
        k = {"eta": float(eta), "relax_every": int(relax_every), "eta_min": float(eta_min),
             "eta_max": float(eta_max), "err": str(err), "salience_max": float(salience_max)}
        for kk, vv in ELL_BEHAVIOUR.items():
            k[kk.lower()] = vv
        for kk, vv in ell_knobs.items():
            if kk.lower() not in k:
                raise TypeError(f"ELLAssoc: unknown knob {kk!r}")
            k[kk.lower()] = vv
        if knobs_from_cli:
            k.update({kk: knobs_from_cli[kk] for kk in list(k) if kk in knobs_from_cli})
        self.knobs = k
        # ---- BIRTH
        self.seed = int(seed)
        self.tau_fast = (float(tau_fast[0]), float(tau_fast[1]))
        self.tau_slow = (float(tau_slow[0]), float(tau_slow[1]))
        self.neuron_gain = (float(neuron_gain[0]), float(neuron_gain[1]))
        self.tau_ltm = float(tau_ltm)
        # block tables: [[tag, n0, k], ...]; tag_in/tag_out = the space's base name (body
        # draws of appended blocks and fill_by_proximity key on it)
        self.blocks_in = _space(tag_in, self.n_in)
        self.blocks_out = _space(tag_out, self.n_out)
        self.tag_in, self.tag_out = self.blocks_in[0][0], self.blocks_out[0][0]
        self.sigma = float(sigma)
        self.cand_cap = int(cand_cap)
        tf, ts, gf, gs = self._draw_body(self.seed, self.n_in, self.n_out)
        o = self.o
        self.tf, self.ts = o.copyarr(tf, "f32"), o.copyarr(ts, "f32")
        self.gf, self.gs = o.copyarr(gf, "f32"), o.copyarr(gs, "f32")
        self.xyz_in_np = xyz_space(self.blocks_in)
        self.xyz_out_np = xyz_space(self.blocks_out)
        self._alloc_slots(self.n_out)
        self._a = o.zeros((self.n_in + 1,), "f32")    # [n_in] = sentinel 0, forever
        self.e = o.zeros((self.n_out,), "f32")
        self._xe = o.zeros((self.n_in + 1,), "f32")
        self.grow_buf = max(1, int(grow_buf))
        self._xbuf = o.zeros((self.grow_buf, self.n_in + 1), "f32")   # [:, n_in] = 0
        self._dbuf = o.zeros((self.grow_buf, self.n_out), "f32")
        self.bpos = self.bfill = 0
        self._upload_xyz()
        self.cand = (self._build_candidates(np.arange(self.n_out)) if build_candidates
                     else o.full((self.n_out, 0), -1, "i32"))
        self._frng = np.random.default_rng(int(seed) + 7919)
        self._filo_J = None                        # the traced columns (None = no window yet)
        # ---- life counters
        self.t = 0
        self.bias_scale = 1.0
        self.occupied = 0
        self.grown_total = self.freed_total = 0
        self.kept = self.freed_after_grace = 0
        self.n_epoch = 0
        self.n_grow_events = self.n_prune_checks = 0
        self.grown_last = self.freed_last = self.kept_last = 0
        self.n_learn = self.n_relax = self.n_consolidate = self.n_skipped = 0
        self.salience = 1.0
        self.relax_every = None
        self._apply_knobs()
        self.set_eta_gain(1.0)

    # ------------------------------------------------------------------ body (BIRTH)
    def _draw_body(self, seed: int, n_in: int, n_out: int):
        """TwoBeadAssoc._draw_body, VERBATIM (draw order is the contract): tf[in], then ts's
        uniforms[in], then gf[out], then gs[out]. Same seed + ranges -> the same body as a
        TwoBeadAssoc of the same shape (test (1) relies on this)."""
        rng = np.random.default_rng(int(seed))
        lo_f, hi_f = self.tau_fast
        tf = np.exp(rng.uniform(math.log(lo_f), math.log(max(hi_f, lo_f)), n_in))
        lo_s = np.maximum(self.tau_slow[0], 2.0 * tf)
        hi_s = np.maximum(np.full(n_in, self.tau_slow[1]), lo_s)
        u = rng.uniform(0.0, 1.0, n_in)
        ts = np.exp(np.log(lo_s) + u * (np.log(hi_s) - np.log(lo_s)))
        lo_g, hi_g = self.neuron_gain
        gf = np.exp(rng.uniform(math.log(lo_g), math.log(max(hi_g, lo_g)), n_out))
        gs = np.exp(rng.uniform(math.log(lo_g), math.log(max(hi_g, lo_g)), n_out))
        return (tf.astype(_F32), ts.astype(_F32), gf.astype(_F32), gs.astype(_F32))

    def _draw_block_in(self, n0: int, k: int):
        """Appended input axons: their own seed from the tag and the offset (no rng state)."""
        rng = np.random.default_rng(seed_from_tag(f"body_in:{self.tag_in}:{self.seed}:{n0}"))
        lo_f, hi_f = self.tau_fast
        tf = np.exp(rng.uniform(math.log(lo_f), math.log(max(hi_f, lo_f)), k))
        lo_s = np.maximum(self.tau_slow[0], 2.0 * tf)
        hi_s = np.maximum(np.full(k, self.tau_slow[1]), lo_s)
        u = rng.uniform(0.0, 1.0, k)
        ts = np.exp(np.log(lo_s) + u * (np.log(hi_s) - np.log(lo_s)))
        return tf.astype(_F32), ts.astype(_F32)

    def _draw_block_out(self, n0: int, k: int):
        rng = np.random.default_rng(seed_from_tag(f"body_out:{self.tag_out}:{self.seed}:{n0}"))
        lo_g, hi_g = self.neuron_gain
        gf = np.exp(rng.uniform(math.log(lo_g), math.log(max(hi_g, lo_g)), k))
        gs = np.exp(rng.uniform(math.log(lo_g), math.log(max(hi_g, lo_g)), k))
        return gf.astype(_F32), gs.astype(_F32)

    # ------------------------------------------------------------------ storage
    def _alloc_slots(self, n_out: int) -> None:
        o, F = self.o, self.F
        self.idx = o.full((n_out, F), -1, "i32")
        self.W = o.zeros((n_out, F), "f32")
        self.S = o.zeros((n_out, F), "f32")
        self.D = o.zeros((n_out, F), "f32")
        self.Ff = o.zeros((n_out, F), "f32")
        self.Es = o.zeros((n_out, F), "f32")
        self.meta = o.zeros((n_out, F), "u8")
        self._xg = o.zeros((n_out, F), "f32")
        self._gi = o.full((n_out, F), self.n_in, "i64")   # gather index: free -> sentinel
        self._scr = o.zeros((n_out, F), "f32")

    def _upload_xyz(self) -> None:
        o = self.o
        self._xyz_in = o.copyarr(np.vstack([self.xyz_in_np, np.zeros((1, 3), _F32)]), "f32")
        self._xyz_out = o.copyarr(self.xyz_out_np, "f32")

    @property
    def a(self):
        return self._a[: self.n_in]

    # ------------------------------------------------------------------ candidates (12.4)
    def _build_candidates(self, cols) -> object:
        """Per post-neuron: the input axons within 3 sigma, nearest first, capped at CAND,
        then stored sorted by index ascending, padded with -1. Width = min(CAND, n_in).
        Computed once per block and persisted -- there is no distance matrix."""
        cols = np.asarray(cols, np.int64)
        width = min(self.cand_cap, self.n_in)
        r2 = _F32((3.0 * self.sigma) ** 2)
        out = np.full((len(cols), width), -1, np.int32)
        if len(cols) == 0:
            return self.o.copyarr(out, "i32")
        xin, xout = self.xyz_in_np, self.xyz_out_np
        if self.o.torch:
            T = self.o.T
            txin = T.as_tensor(xin, device=self.o.dev)
            blk = max(1, int(2 ** 24 // max(1, self.n_in)))
            res = []
            for c0 in range(0, len(cols), blk):
                cc = cols[c0:c0 + blk]
                txo = T.as_tensor(xout[cc], device=self.o.dev)
                d2 = sum((txo[:, c, None] - txin[None, :, c]) ** 2 for c in range(3))
                v, i = T.topk(d2, width, dim=1, largest=False, sorted=True)
                i = T.where(v <= float(r2), i, T.full_like(i, self.n_in))
                i, _ = T.sort(i, dim=1)
                i = T.where(i >= self.n_in, T.full_like(i, -1), i)
                # -1 pads sorted to the END: move them after the valid ones
                res.append(i.to(T.int32).cpu().numpy())
            out = np.concatenate(res, 0)
        else:
            blk = max(1, int(2 ** 22 // max(1, self.n_in)))
            for c0 in range(0, len(cols), blk):
                cc = cols[c0:c0 + blk]
                xo = xout[cc]
                d2 = sum((xo[:, c, None] - xin[None, :, c]) ** 2 for c in range(3))
                if width < self.n_in:
                    part = np.argpartition(d2, width - 1, axis=1)[:, :width]
                else:
                    part = np.broadcast_to(np.arange(self.n_in), d2.shape).copy()
                dv = np.take_along_axis(d2, part, axis=1)
                part = np.where(dv <= r2, part, self.n_in)
                part.sort(axis=1)
                part[part >= self.n_in] = -1
                out[c0:c0 + len(cc)] = part.astype(np.int32)
        # valid entries first (ascending), -1 pads at the end
        return self.o.copyarr(out, "i32")

    # ------------------------------------------------------------------ knobs (B1)
    def _apply_knobs(self) -> None:
        k = self.knobs
        self.eta = float(k["eta"])
        self.eta_min, self.eta_max = float(k["eta_min"]), float(k["eta_max"])
        self.salience_max = max(1.0, float(k.get("salience_max", 1.0)))
        self.err_mode = str(k["err"])
        if int(k["prune_patience"]) > 3 or int(k["prune_patience"]) < 1:
            raise ValueError("PRUNE_PATIENCE must be in [1, 3] (2 bits)")
        if int(k["keep_age"]) > _AGE_MAX or int(k["prune_grace"]) > _AGE_MAX:
            raise ValueError("KEEP_AGE and PRUNE_GRACE must be <= 31 (5-bit age)")
        if str(k["grow_score"]) not in GROW_SCORES:
            raise ValueError(f"GROW_SCORE must be one of {GROW_SCORES}")
        if not 0.0 < float(k["filo_p_touch"]) <= 1.0:
            raise ValueError("FILO_P_TOUCH must be in (0, 1]")
        if getattr(self, "cand", None) is not None and str(k["grow_score"]) == "filo" \
                and getattr(self, "_filo_J", None) is None:
            self.filo_rearm()
        new_every = int(k["relax_every"])
        if self.relax_every != new_every:
            self.relax_every = new_every
            self._rebuild_factors()
        self.set_eta_gain(getattr(self, "eta_gain", 1.0))

    def _factors_for(self, rows, cols, n: float):
        """Ff, Es for slots (cols[k] = post j, rows[k] = pre i >= 0). Elementwise only, so a
        subset gives the same bits as the whole (test (8) checks this across a resume)."""
        tf_ij = self.tf[rows] * self.gf[cols]
        ts_ij = self.ts[rows] * self.gs[cols]
        Ff = -self.o.expm1(-float(n) / tf_ij)
        Es = self.o.exp(-float(n) / ts_ij)
        return Ff, Es

    def _rebuild_factors(self) -> None:
        o = self.o
        self.Ff[...] = 0
        self.Es[...] = 0
        jj, ff = o.nonzero(self.idx >= 0)
        if len(jj):
            ii = self.idx[jj, ff]
            ii = ii.long() if o.torch else ii.astype(np.int64)
            Ff, Es = self._factors_for(ii, jj, self.relax_every)
            self.Ff[jj, ff] = Ff
            self.Es[jj, ff] = Es

    def set_eta_gain(self, g: float) -> float:
        g = float(g)
        if not math.isfinite(g):
            g = 1.0
        self.eta_gain = min(max(g, self.eta_min), self.eta_max)
        self.eta_eff = self.eta * self.eta_gain * self.salience
        return self.eta_eff

    def set_salience(self, s: float) -> float:
        s = float(s)
        if not math.isfinite(s):
            s = 1.0
        self.salience = min(max(s, 1.0), self.salience_max)
        self.eta_eff = self.eta * self.eta_gain * self.salience
        return self.eta_eff

    # ------------------------------------------------------------------ connect (births)
    def connect(self, cols, rows, W=None, S=None, inherited: bool = False) -> int:
        """Open (cols[k] -> post j, rows[k] -> pre i) as slots in the first free positions of
        each column, in the order given. Fresh (default): W = S = 0, D = 1, age 0, unchecked.
        inherited=True: W, S as given, D = 0 (an inherited weight already IS a long-term
        memory -- TwoBeadAssoc.from_v2's rule), age 31, not in the new cohort.
        Refuses duplicates and full columns (ValueError). Returns the number opened."""
        o = self.o
        cols = np.asarray(cols, np.int64).ravel()
        rows = np.asarray(rows, np.int64).ravel()
        if cols.shape != rows.shape:
            raise ValueError("connect: cols and rows differ in length")
        if len(cols) == 0:
            return 0
        if rows.min() < 0 or rows.max() >= self.n_in or cols.min() < 0 \
                or cols.max() >= self.n_out:
            raise ValueError("connect: index out of range")
        idx_np = o.np(self.idx)
        order = np.argsort(cols, kind="stable")
        cols_s, rows_s = cols[order], rows[order]
        occ = (idx_np >= 0)
        ff = np.empty(len(cols_s), np.int64)
        start = 0
        for j in np.unique(cols_s):
            n = int(np.searchsorted(cols_s, j, side="right") - start)
            free_pos = np.flatnonzero(~occ[j])
            if n > len(free_pos):
                raise ValueError(f"connect: column {j} has {len(free_pos)} free slots, "
                                 f"asked for {n}")
            have = set(idx_np[j][occ[j]].tolist())
            new = rows_s[start:start + n]
            if len(set(new.tolist())) != n or have.intersection(new.tolist()):
                raise ValueError(f"connect: duplicate input in column {j}")
            ff[start:start + n] = free_pos[:n]
            start += n
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        ff = ff[inv]                      # back to the caller's order
        jj, fi, ii = (o.asarr(cols, "i64"), o.asarr(ff, "i64"), o.asarr(rows, "i64"))
        self.idx[jj, fi] = o.asarr(rows, "i32")
        self._gi[jj, fi] = ii
        if inherited:
            Wv = o.asarr(np.asarray(W, _F32).ravel(), "f32")
            Sv = o.asarr(np.asarray(W if S is None else S, _F32).ravel(), "f32")
            self.W[jj, fi] = Wv
            self.S[jj, fi] = Sv
            self.D[jj, fi] = 0.0
            self.meta[jj, fi] = int(_AGE_MAX << _AGE_SHIFT)
        else:
            self.W[jj, fi] = 0.0
            self.S[jj, fi] = 0.0
            self.D[jj, fi] = 1.0                         # a fresh TwoBead birth: D = 1
            self.meta[jj, fi] = int(_U_BIT)
        Ff, Es = self._factors_for(ii, jj, self.relax_every)
        self.Ff[jj, fi] = Ff
        self.Es[jj, fi] = Es
        self.occupied += len(cols)
        return len(cols)

    def connect_dense(self) -> None:
        """Every slot occupied, idx[j, f] = f (F must equal n_in). With a fresh object this is
        EXACTLY a TwoBeadAssoc birth of the same seed, in slot form."""
        if self.F != self.n_in:
            raise ValueError("connect_dense needs F == n_in")
        cols = np.repeat(np.arange(self.n_out), self.F)
        rows = np.tile(np.arange(self.n_in), self.n_out)
        self.connect(cols, rows)

    @classmethod
    def from_dense_topk(cls, W_dense, F: int, exclude_rows=None, S_dense=None, **kw):
        """12.3 inheritance: per column j, the top-F entries of |W_dense[:, j]| (ties -> lower
        index first), zeros and exclude_rows never taken; W = S = W_dense on those slots
        (S = S_dense if given), D = 0, age 31. W_dense is [in, out] (TwoBeadAssoc's layout)."""
        W_dense = np.asarray(W_dense, _F32)
        n_in, n_out = W_dense.shape
        obj = cls(n_in, n_out, F, **kw)
        A = np.abs(W_dense).astype(np.float64)
        if exclude_rows is not None:
            ex = np.asarray(exclude_rows, np.int64)
            if ex.size:
                A[ex, :] = -1.0
        order = np.argsort(-A, axis=0, kind="stable")[: min(F, n_in)]      # [F', out]
        take = np.take_along_axis(A, order, axis=0) > 0.0
        cols_l, rows_l = [], []
        for j in range(n_out):
            r = np.sort(order[take[:, j], j])
            rows_l.append(r)
            cols_l.append(np.full(len(r), j, np.int64))
        rows = np.concatenate(rows_l) if rows_l else np.zeros(0, np.int64)
        cols = np.concatenate(cols_l) if cols_l else np.zeros(0, np.int64)
        Sd = W_dense if S_dense is None else np.asarray(S_dense, _F32)
        obj.connect(cols, rows, W=W_dense[rows, cols], S=Sd[rows, cols], inherited=True)
        obj.bias_scale = 0.0
        return obj

    def fill_by_proximity(self, fanin: int = ELL_BIRTH["FANIN_BIRTH"], cols=None,
                          tag: str = "birth") -> int:
        """Eran's fresh birth (11.2): up to `fanin` slots per neuron drawn WITHOUT replacement
        from its candidate list with p ~ exp(-d^2 / 2 sigma^2). Deterministic: the rng is
        default_rng(seed_from_tag(f"fill:{tag_out}:{tag}:{j}")) per neuron."""
        cols = np.arange(self.n_out) if cols is None else np.asarray(cols, np.int64)
        cand = self.o.np(self.cand)
        idx_np = self.o.np(self.idx)
        cc, rr = [], []
        two_s2 = 2.0 * self.sigma ** 2
        for j in cols:
            c = cand[j][cand[j] >= 0].astype(np.int64)
            have = set(idx_np[j][idx_np[j] >= 0].tolist())
            c = np.array([i for i in c if i not in have], np.int64)
            free = int((idx_np[j] < 0).sum())
            n = min(int(fanin), free, len(c))
            if n <= 0:
                continue
            d2 = ((self.xyz_in_np[c].astype(np.float64)
                   - self.xyz_out_np[j].astype(np.float64)) ** 2).sum(1)
            p = np.exp(-d2 / two_s2)
            p /= p.sum()
            rng = np.random.default_rng(seed_from_tag(f"fill:{self.tag_out}:{tag}:{int(j)}"))
            pick = np.sort(rng.choice(c, size=n, replace=False, p=p))
            rr.append(pick)
            cc.append(np.full(n, j, np.int64))
        if not rr:
            return 0
        return self.connect(np.concatenate(cc), np.concatenate(rr))

    # ------------------------------------------------------------------ act
    def _to_x(self, x):
        o = self.o
        x = o.asarr(x, "f32")
        if x.shape[-1] != self.n_in:
            raise ValueError(f"ELLAssoc: x has {x.shape[-1]} inputs, expected {self.n_in}")
        return x

    def _sync_gi(self) -> None:
        """Rebuild the int64 gather index from idx (free slot -> n_in, the zero sentinel).
        MEASURED on the PC at S1: np.take with an int64 index is ~1.5-2x faster than with
        the int32 idx, and torch.index_select needs int64 without negatives."""
        o = self.o
        if o.torch:
            T = o.T
            self._gi = T.where(self.idx < 0, T.full_like(self.idx, self.n_in),
                               self.idx).to(T.int64)
        else:
            self._gi = np.where(self.idx < 0, self.n_in, self.idx).astype(np.int64)

    def _gather(self, x) -> object:
        """_xg <- x_ext[idx]  (free slots read the sentinel 0)."""
        o = self.o
        if o.torch:
            self._xe[: self.n_in].copy_(x)
            o.T.index_select(self._xe, 0, self._gi.view(-1), out=self._xg.view(-1))
        else:
            self._xe[: self.n_in] = x
            np.take(self._xe, self._gi, out=self._xg, mode="wrap")
        return self._xg

    def predict_learn(self, x, target, err: str | None = None):
        """predict(x) then learn(x, target) with ONE gather: returns (prediction before the
        write, err). Identical arithmetic to calling the two; for the organ step where both
        happen on the same x (the per-step cost is dominated by the gather)."""
        e = self.learn(x, target, err=err, _keep_pred=True)
        pred = self._last_pred
        if pred is None:
            pred = self.predict(x, native=True)
        return (self.o.np(pred) if self.o.torch else pred), e

    def predict(self, x, native: bool = False):
        x = self._to_x(x)
        y = self.o.rowdot(self._gather(x), self.W)
        return y if (native or not self.o.torch) else self.o.np(y)

    def predict_batch(self, X, native: bool = False):
        o = self.o
        X = o.asarr(X, "f32")
        B = X.shape[0]
        out = o.zeros((B, self.n_out), "f32")
        for b in range(B):
            out[b] = o.rowdot(self._gather(X[b]), self.W)
        return out if (native or not o.torch) else o.np(out)

    def learn(self, x, target, err: str | None = None, _keep_pred: bool = False) -> float:
        """TwoBeadAssoc.learn in slot form with PER-COLUMN normalisation (12.1, dyn L2):
            n_j = sum_f x[idx_jf]^2
            W[j, f] += eta_eff / max(1e-6, n_j) * x[idx_jf] * (target_j - pred_j)
        At F = n_in with every slot occupied n_j == x@x and this IS TwoBeadAssoc.learn.
        err is measured on the prediction before the write ('cos' or 'nmse', as synapse2).
        Returns nan and writes NOTHING when x@x < 1e-9 (a silent axon teaches nothing).
        Also updates a (EMA |x|) and e (EMA |err_j|) -- the growth score's two vectors."""
        o = self.o
        mode = self.err_mode if err is None else str(err)
        x = self._to_x(x)
        tg = o.asarr(target, "f32")
        xx = float(o.item(o.sum(x * x)))
        self._last_pred = None
        if not math.isfinite(xx) or xx < 1e-9:
            self.n_skipped += 1
            return float("nan")
        xg = self._gather(x)
        pred = o.rowdot(xg, self.W)
        if _keep_pred:
            self._last_pred = pred
        nrm = o.rowdot(xg, xg)
        d = tg - pred
        if mode == "nmse":
            e = float(o.item(o.sum(d * d))) / self.n_out / max(
                1e-9, float(o.item(o.sum(tg * tg))) / self.n_out)
        else:
            pn = float(o.item(o.sum(pred * pred))) ** 0.5
            tn = float(o.item(o.sum(tg * tg))) ** 0.5
            if pn < 1e-9:
                e = 1.0
            elif tn < 1e-9:
                e = 0.5
            else:
                e = 0.5 * (1.0 - float(o.item(o.sum(pred * tg))) / (pn * tn))
        eta = _F32(self.eta_eff)
        if o.torch:
            coef = (float(eta) / o.maximum_scalar(nrm, 1e-6)) * d
            self.T_mul_add(xg, coef)
        else:
            coef = (eta / np.maximum(nrm, _F32(1e-6))) * d
            np.multiply(xg, coef[:, None], out=self._scr)
            self.W += self._scr
        # the growth score's vectors (12.1): EMA |x| and EMA |err|
        b = _F32(self.knobs["ema_rate"])
        if o.torch:
            self._a.mul_(1.0 - float(b)).add_(o.abs(self._xe), alpha=float(b))
            self.e.mul_(1.0 - float(b)).add_(o.abs(d), alpha=float(b))
        else:
            self._a *= _F32(1.0) - b
            self._a += b * np.abs(self._xe)
            self.e *= _F32(1.0) - b
            self.e += b * np.abs(d)
        # the (x, err) ring for GROW_SCORE="gradient" -- always kept, so the knob can flip
        self._xbuf[self.bpos] = self._xe
        self._dbuf[self.bpos] = d
        self.bpos = (self.bpos + 1) % self.grow_buf
        if self._filo_J is not None and str(self.knobs["grow_score"]) == "filo":
            self._filo_tag(d)
        self.bfill = min(self.bfill + 1, self.grow_buf)
        self.n_learn += 1
        self.n_epoch += 1
        return float(e)

    def T_mul_add(self, xg, coef) -> None:
        """torch: W += xg * coef[:, None] through the scratch buffer (no new [out,F] alloc)."""
        T = self.o.T
        T.mul(xg, coef[:, None], out=self._scr)
        self.W.add_(self._scr)

    # ------------------------------------------------------------------ forget / consolidate
    def relax(self, n_steps: int | None = None) -> None:
        """TwoBeadAssoc.relax on the slot arrays (same four lines):
            t += n;  S += (W-S)*(1-Es);  D *= Es;  W += (S/(1-D) - W) * Ff
        Free slots have W = S = D = Ff = Es = 0 and stay so."""
        n = int(self.relax_every if n_steps is None else n_steps)
        if n <= 0:
            return
        self.t += n
        self.n_relax += 1
        if n == self.relax_every:
            Ff, Es = self.Ff, self.Es
        else:
            o = self.o
            Ff = o.zeros(self.W.shape, "f32")
            Es = o.zeros(self.W.shape, "f32")
            jj, ff = o.nonzero(self.idx >= 0)
            if len(jj):
                ii = self.idx[jj, ff]
                ii = ii.long() if o.torch else ii.astype(np.int64)
                f1, e1 = self._factors_for(ii, jj, n)
                Ff[jj, ff] = f1
                Es[jj, ff] = e1
        W, S, D, scr = self.W, self.S, self.D, self._scr
        if self.o.torch:
            T = self.o.T
            T.sub(W, S, out=scr)
            scr.mul_(Es)
            T.sub(W, scr, out=S)
            D.mul_(Es)
            scr.copy_(D).neg_().add_(1.0)
            scr.clamp_(min=1e-12)
            T.div(S, scr, out=scr)
            scr.sub_(W)
            scr.mul_(Ff)
            W.add_(scr)
        else:
            np.subtract(W, S, out=scr)
            scr *= Es
            np.subtract(W, scr, out=S)
            D *= Es
            np.subtract(_F32(1.0), D, out=scr)
            np.maximum(scr, _F32(1e-12), out=scr)
            np.divide(S, scr, out=scr)
            scr -= W
            scr *= Ff
            W += scr

    def consolidate(self, gain: float) -> None:
        """Sleep: S += c*(W-S) AND D *= (1-c) (synapse2's required correction)."""
        c = float(gain)
        if not math.isfinite(c) or c <= 0.0:
            return
        c = min(c, 1.0)
        if self.o.torch:
            T = self.o.T
            T.sub(self.W, self.S, out=self._scr)
            self._scr.mul_(c)
            self.S.add_(self._scr)
            self.D.mul_(1.0 - c)
        else:
            np.subtract(self.W, self.S, out=self._scr)
            self._scr *= _F32(c)
            self.S += self._scr
            self.D *= _F32(1.0 - c)
        self.bias_scale *= (1.0 - c)
        self.n_consolidate += 1

    # ------------------------------------------------------------------ growth (12.4)
    def _occ(self):
        return self.idx >= 0

    def _k_of(self, rows_ext, cols):
        """k(d) = exp(-|xyz_i - xyz_j|^2 / 2 sigma^2) for rows (may hold -1 -> sentinel)."""
        o = self.o
        pi = self._xyz_in[rows_ext]                    # [..., 3]
        pj = self._xyz_out[cols]                        # [n, 3]
        d = pi - pj[:, None, :]
        d2 = (d * d).sum(-1)
        return o.exp(d2 * (-1.0 / (2.0 * self.sigma ** 2)))

    def grow(self, theta_g: float | None = None, eps: float | None = None,
             cols=None, cap_mult: float = 1.0) -> dict:
        """One growth event (see _grow_core). cap_mult scales GROW_CAP_FRAC (the trophic
        organ's sprout effector; 1.0 = the shipped rate). With GROW_SCORE="filo" the filopodia
        retract and re-extend after the event (the next event's columns get a fresh window)."""
        r = self._grow_core(theta_g=theta_g, eps=eps, cols=cols, cap_mult=cap_mult)
        if str(self.knobs["grow_score"]) == "filo":
            self.filo_rearm()
        return r

    def _grow_core(self, theta_g: float | None = None, eps: float | None = None,
                   cols=None, cap_mult: float = 1.0) -> dict:
        """One growth event (every GROW_EVERY awake steps; never in sleep or Shabbat).

        1. every occupied slot ages by one event (saturating at 31);
        2. columns processed: the round-robin eighth (j % 8 == n_grow_events % 8) plus EVERY
           column under FANIN_MIN (priority), or `cols` if given;
        3. per column j with free slots: candidates i (its persisted 3-sigma list, minus the
           axons already connected) score a_i * e_j * (eps + k(d_ij)); i opens when its score
           is STRICTLY above theta_g * mean(score of j's occupied slots) (0 for an empty
           column), best first, at most ceil(GROW_CAP_FRAC * free_j) -- raised to
           min(free_j, FANIN_MIN - occ_j) for an underfull column;
        4. slots open in the lowest free positions: W = S = 0, D = bias-fresh 1, age 0,
           unchecked. Returns {"opened", "cols", "phase"}."""
        o = self.o
        kn = self.knobs
        theta_g = float(kn["theta_g"] if theta_g is None else theta_g)
        eps = float(kn["eps_g"] if eps is None else eps)
        fmin = int(kn["fanin_min"])
        rr = max(1, int(kn["round_robin"]))
        phase = self.n_grow_events % rr
        # 1. age
        occ = self._occ()
        if o.torch:
            inc = occ & (self.meta < (_AGE_MAX << _AGE_SHIFT))
            self.meta.add_(inc.to(self.meta.dtype) * (1 << _AGE_SHIFT))
        else:
            inc = occ & (self.meta < np.uint8(_AGE_MAX << _AGE_SHIFT))
            self.meta += inc.astype(np.uint8) << np.uint8(_AGE_SHIFT)
        self.n_grow_events += 1
        self.n_epoch = 0
        # 2. columns
        occ_n = o.np(o.count(occ, axis=1)).astype(np.int64)
        if cols is None:
            J = np.union1d(np.arange(phase, self.n_out, rr), np.flatnonzero(occ_n < fmin))
        else:
            J = np.unique(np.asarray(cols, np.int64))
        free_n = self.F - occ_n[J]
        J = J[free_n > 0]
        free_n = free_n[free_n > 0]
        self.grown_last = 0
        if len(J) == 0 or self.cand.shape[1] == 0:
            return {"opened": 0, "cols": 0, "phase": phase}
        occ_J = occ_n[J]
        cfrac = max(0.0, float(kn["grow_cap_frac"]) * float(cap_mult))
        cap = np.minimum(free_n, np.ceil(cfrac * free_n).astype(np.int64))
        under = occ_J < fmin
        cap[under] = np.maximum(cap[under], np.minimum(free_n[under], fmin - occ_J[under]))
        K = int(min(max(1, cap.max()), self.cand.shape[1]))
        Jb = o.asarr(J, "i64")
        # 3. scores
        C = self.cand[Jb]                                   # [nJ, CW] int32, -1 pad
        C64 = C.long() if o.torch else C.astype(np.int64)
        valid = C64 >= 0
        R = self.idx[Jb]
        R64 = R.long() if o.torch else R.astype(np.int64)
        # connected? rows offset into one globally sorted key array
        span = self.n_in + 1
        off = o.arange(len(J), "i64")[:, None] * span
        Rs, _ = o.sort_rows(R64)
        keys = (Rs + off).reshape(-1)
        Q = (C64 + off).reshape(-1)
        pos = o.searchsorted(keys, Q)
        pos = o.minimum(pos, o.full(pos.shape, keys.shape[0] - 1, "i64"))
        conn = (keys[pos] == Q).reshape(C64.shape)
        ok = valid & ~conn
        eJ = self.e[Jb]
        kC = self._k_of(C64, Jb)
        gradient = str(kn["grow_score"]) == "gradient"
        filo = str(kn["grow_score"]) == "filo"
        if filo:
            tc, ts_w, ts_n, traced = self._filo_scores(J)
            score = tc * (eps + kC)
            ok = ok & traced[:, None]
        elif gradient:
            score = self._grad_score(Jb, C64) * (eps + kC)
        else:
            score = self._a[C64] * eJ[:, None] * (eps + kC)
        ninf = o.full(score.shape, -np.inf, "f32")
        score = o.where(ok, score, ninf)
        occR = R64 >= 0
        if filo:
            P = o.asarr(self._sample_positions(), "i64")
            RP = R64[:, P]
            kR = self._k_of(RP, Jb)
            sR = ts_w * (eps + kR)
            sR = o.where(RP >= 0, sR, o.zeros(sR.shape, "f32"))
            meanR = o.sum(sR, axis=1) / o.maximum_scalar(ts_n, 1.0)
        else:
            kR = self._k_of(R64, Jb)
            if gradient:
                sR = self._grad_score(Jb, R64) * (eps + kR)
            else:
                sR = self._a[R64] * eJ[:, None] * (eps + kR)
            sR = o.where(occR, sR, o.zeros(sR.shape, "f32"))
            occ_Jb = o.asarr(occ_J, "f32")
            meanR = o.sum(sR, axis=1) / o.maximum_scalar(occ_Jb, 1.0)
        thr = theta_g * meanR                               # 0 for an empty column
        # 4. select and open
        top_v, top_i = o.topk_rows(score, K)
        elig = top_v > thr[:, None]
        n_elig = o.np(o.count(elig, axis=1)).astype(np.int64)
        n_open = np.minimum(cap, n_elig)
        if int(n_open.sum()) == 0:
            return {"opened": 0, "cols": int(len(J)), "phase": phase}
        pick = o.take_rows(C64, top_i)                      # candidate axon ids, best first
        occ_key = occR.to(o.T.int64) if o.torch else occR.astype(np.int64)
        _, freepos = o.sort_rows(occ_key)                   # free positions first, ascending
        freepos = freepos[:, :K]
        m = o.arange(K, "i64")[None, :] < o.asarr(n_open, "i64")[:, None]
        rsel, csel = o.nonzero(m)
        jj = Jb[rsel]
        ff = freepos[rsel, csel]
        ii = pick[rsel, csel]
        self.idx[jj, ff] = ii.to(o.T.int32) if o.torch else ii.astype(np.int32)
        self._gi[jj, ff] = ii
        self.W[jj, ff] = 0.0
        self.S[jj, ff] = 0.0
        self.D[jj, ff] = 1.0
        self.meta[jj, ff] = int(_U_BIT) if o.torch else _U_BIT
        Ff, Es = self._factors_for(ii, jj, self.relax_every)
        self.Ff[jj, ff] = Ff
        self.Es[jj, ff] = Es
        n = int(n_open.sum())
        self.grown_total += n
        self.grown_last = n
        self.occupied += n
        return {"opened": n, "cols": int(len(J)), "phase": phase}

    # ------------------------------------------------------------------ GROWDRIVE: filopodia
    def _filo_next_cols(self) -> np.ndarray:
        """The columns the NEXT growth event processes (its round-robin phase + every column
        under FANIN_MIN now) -- exactly _grow_core's J, known one event ahead."""
        rr = max(1, int(self.knobs["round_robin"]))
        phase = self.n_grow_events % rr
        occ_n = self.o.np(self.o.count(self._occ(), axis=1)).astype(np.int64)
        return np.union1d(np.arange(phase, self.n_out, rr),
                          np.flatnonzero(occ_n < int(self.knobs["fanin_min"])))

    def filo_rearm(self) -> None:
        """Filopodia retract and re-extend: pick the next event's columns, draw which of each
        column's candidate contacts touch (offset + coprime stride over the candidate width ->
        K unique positions per column), zero every tag. Deterministic from the saved rng."""
        o = self.o
        CW = int(self.cand.shape[1])
        J = self._filo_next_cols()
        if CW == 0 or len(J) == 0:
            self._filo_J = np.zeros(0, np.int64)
            self._filo_pos = np.zeros((0, 0), np.int64)
            self._filo_tc = o.zeros((0, 0), "f32")
            self._filo_ts = o.zeros((self.n_out, len(self._sample_positions())), "f32")
            self._filo_ids = o.asarr(np.zeros((0, 0), np.int64), "i64")
            self._filo_sids = o.asarr(np.zeros((0, 0), np.int64), "i64")
            return
        K = max(1, min(CW, int(math.ceil(float(self.knobs["filo_p_touch"]) * CW))))
        cop = np.array([v for v in range(1, CW + 1) if math.gcd(v, CW) == 1], np.int64)
        off = self._frng.integers(0, CW, len(J))
        stride = cop[self._frng.integers(0, len(cop), len(J))]
        pos = (off[:, None] + stride[:, None] * np.arange(K)[None, :]) % CW
        self._filo_J = np.asarray(J, np.int64)
        self._filo_pos = pos.astype(np.int64)
        Jb = o.asarr(self._filo_J, "i64")
        Cj = self.cand[Jb]
        C64 = Cj.long() if o.torch else Cj.astype(np.int64)
        ids = o.take_rows(C64, o.asarr(self._filo_pos, "i64"))
        self._filo_ids = o.where(ids >= 0, ids, o.full(ids.shape, self.n_in, "i64"))
        self._filo_tc = o.zeros(tuple(self._filo_ids.shape), "f32")
        S = len(self._sample_positions())
        ts = getattr(self, "_filo_ts", None)
        if ts is None or tuple(ts.shape) != (self.n_out, S):
            self._filo_ts = o.zeros((self.n_out, S), "f32")   # continuous; reset only on resize
        self._filo_refresh_sids()

    def _filo_refresh_sids(self) -> None:
        """Axon ids behind EVERY column's sampled slot positions (prune/grow move them)."""
        o = self.o
        if self._filo_J is None:
            return
        P = o.asarr(self._sample_positions(), "i64")
        self._filo_sids = self._gi[:, P]

    def _filo_tag(self, d) -> None:
        """One learn step's coincidence tag on every touching filopodium and sampled slot."""
        o = self.o
        if len(self._filo_J) == 0:
            return
        r = float(self.knobs["filo_rate"])
        dJ = d[o.asarr(self._filo_J, "i64")][:, None]
        xe = self._xe
        if o.torch:
            self._filo_tc.mul_(1.0 - r).add_(xe[self._filo_ids] * dJ, alpha=r)
            self._filo_ts.mul_(1.0 - r).add_(xe[self._filo_sids] * d[:, None], alpha=r)
        else:
            self._filo_tc *= _F32(1.0 - r)
            self._filo_tc += _F32(r) * xe[self._filo_ids] * dJ
            self._filo_ts *= _F32(1.0 - r)
            self._filo_ts += _F32(r) * xe[self._filo_sids] * d[:, None]

    def _filo_scores(self, J):
        """For the event's columns J: |tag| scattered to the candidate grid [nJ, CW] (0 where
        not touching), the sampled slot tags |Ts| [nJ, S], the occupied-sample count, and a
        traced mask (a column outside the window scores nothing this event)."""
        o = self.o
        CW = int(self.cand.shape[1])
        nJ = len(J)
        S = len(self._sample_positions())
        tc = o.zeros((nJ, CW), "f32")
        ts = o.zeros((nJ, S), "f32")
        traced_np = np.zeros(nJ, bool)
        if self._filo_J is not None and len(self._filo_J):
            loc = np.searchsorted(self._filo_J, J)
            loc = np.minimum(loc, len(self._filo_J) - 1)
            hit = self._filo_J[loc] == J
            traced_np = hit
            if hit.any():
                rows = np.flatnonzero(hit)
                src = loc[hit]
                rb, sb = o.asarr(rows, "i64"), o.asarr(src, "i64")
                vals = o.abs(self._filo_tc[sb])
                posb = o.asarr(self._filo_pos[src], "i64")
                if o.torch:
                    sub = tc[rb]
                    sub.scatter_(1, posb, vals)
                    tc[rb] = sub
                else:
                    sub = tc[rows]
                    np.put_along_axis(sub, posb, vals, axis=1)
                    tc[rows] = sub
        P = o.asarr(self._sample_positions(), "i64")
        Jb = o.asarr(np.asarray(J, np.int64), "i64")
        if getattr(self, "_filo_ts", None) is not None and tuple(self._filo_ts.shape)[0] == self.n_out:
            ts = o.abs(self._filo_ts[Jb])
        occP = self.idx[Jb][:, P] >= 0
        ts_n = o.count(occP, axis=1)
        ts_n = ts_n.float() if o.torch else ts_n.astype(np.float32)
        return tc, ts, ts_n, o.asarr(traced_np, "bool")

    def _filo_state(self) -> dict | None:
        if getattr(self, "_filo_J", None) is None:
            return None
        o = self.o
        return {"J": np.array(self._filo_J, copy=True), "pos": np.array(self._filo_pos, copy=True),
                "tc": o.np(self._filo_tc), "ts": o.np(self._filo_ts),
                "rng": self._frng.bit_generator.state, "n_in": int(self.n_in),
                "n_out": int(self.n_out), "cw": int(self.cand.shape[1])}

    def _filo_load(self, fs) -> bool:
        """Restore the window exactly; False (caller re-arms) if absent or the shapes moved."""
        o = self.o
        if not fs:
            return False
        self._frng.bit_generator.state = fs["rng"]
        if (int(fs["n_in"]), int(fs["n_out"]), int(fs["cw"])) != \
                (self.n_in, self.n_out, int(self.cand.shape[1])):
            return False
        self._filo_J = np.asarray(fs["J"], np.int64)
        self._filo_pos = np.asarray(fs["pos"], np.int64)
        if len(self._filo_J):
            Jb = o.asarr(self._filo_J, "i64")
            Cj = self.cand[Jb]
            C64 = Cj.long() if o.torch else Cj.astype(np.int64)
            ids = o.take_rows(C64, o.asarr(self._filo_pos, "i64"))
            self._filo_ids = o.where(ids >= 0, ids, o.full(ids.shape, self.n_in, "i64"))
        else:
            self._filo_ids = o.asarr(np.zeros((0, 0), np.int64), "i64")
            self._filo_sids = o.asarr(np.zeros((0, 0), np.int64), "i64")
        self._filo_tc = o.copyarr(fs["tc"], "f32")
        self._filo_ts = o.copyarr(fs["ts"], "f32")
        self._filo_refresh_sids()
        return True

    def _grad_score(self, cols_b, rows64):
        """|mean_b x_b[i] * err_b[j]| over the ring's filled rows, for rows64 [nJ, W] (may
        hold -1 -> the sentinel column, 0). Summed in fixed ring-index order, chunked so the
        [B, rows, W] temporary stays under 2**24 elements."""
        o = self.o
        nb = int(self.bfill)
        out = o.zeros(tuple(rows64.shape), "f32")
        if nb == 0 or rows64.shape[0] == 0:
            return out
        Xb = self._xbuf[:nb]
        Db = self._dbuf[:nb][:, cols_b]                     # [nb, nJ]
        W_ = int(rows64.shape[1])
        ch = max(1, int(2 ** 24 // max(1, nb * max(1, W_))))
        for r0 in range(0, int(rows64.shape[0]), ch):
            r1 = min(int(rows64.shape[0]), r0 + ch)
            Xg = Xb[:, rows64[r0:r1]]                         # [nb, ch, W]
            if o.torch:
                acc = (Xg * Db[:, r0:r1, None]).sum(0)
            else:
                acc = np.einsum("bcw,bc->cw", Xg, Db[:, r0:r1])
            out[r0:r1] = o.abs(acc) * (1.0 / nb)
        return out

    # ------------------------------------------------------------------ prune (12.4)
    def _sample_positions(self) -> np.ndarray:
        s = int(self.knobs["prune_sample"])
        if self.F <= s:
            return np.arange(self.F)
        return np.unique(np.round(np.linspace(0, self.F - 1, s)).astype(np.int64))

    def s_hat(self):
        """Bias-corrected slow bead per slot, S / max(1 - D, 1e-12) (0 on free slots)."""
        o = self.o
        return self.S / o.maximum_scalar(1.0 - self.D, 1e-12)

    def prune(self, theta_p: float | None = None, patience: int | None = None) -> dict:
        """One prune check (every PRUNE_EVERY awake steps and once per sleep, after
        consolidate). v_ij = |S_hat_ij| * a_i. Per column, m_j = LOWER median of v over the
        fixed sample positions that are occupied with |S_hat| > 1e-6 (no such slot -> the
        column is not checked). An eligible slot (age >= PRUNE_GRACE) is WEAK when
        v < theta_p * m_j: patience += 1 (sat. 3), else patience = 0. A slot whose patience
        reaches PRUNE_PATIENCE is freed -- never taking the column below FANIN_MIN (the
        weakest go first; ties -> lower slot position). A new-cohort slot that survives a
        check at age >= KEEP_AGE is counted KEPT and leaves the cohort."""
        o = self.o
        kn = self.knobs
        theta_p = float(kn["theta_p"] if theta_p is None else theta_p)
        pat_n = int(kn["prune_patience"] if patience is None else patience)
        grace, fmin, keep_age = int(kn["prune_grace"]), int(kn["fanin_min"]), int(kn["keep_age"])
        self.n_prune_checks += 1
        occ = self._occ()
        idx64 = self.idx.long() if o.torch else self.idx.astype(np.int64)
        sh = o.abs(self.s_hat())
        v = sh * self._a[self._gi]
        P = o.asarr(self._sample_positions(), "i64")
        vs = v[:, P]
        okS = occ[:, P] & (sh[:, P] > 1e-6)
        inf = o.full(vs.shape, np.inf, "f32")
        vs = o.where(okS, vs, inf)
        vsorted, _ = o.sort_rows(vs)
        kvalid = o.count(okS, axis=1)
        mid = o.maximum((kvalid - 1) // 2, o.zeros(kvalid.shape, "i64"))
        med = o.take_rows(vsorted, mid[:, None])[:, 0]
        has = kvalid > 0
        age = self.meta >> _AGE_SHIFT
        pat = self.meta & (int(_P_MASK) if o.torch else _P_MASK)
        elig = occ & (age >= grace) & has[:, None]
        weak = elig & (v < (theta_p * med)[:, None])
        strong = elig & ~weak
        if o.torch:
            newpat = o.where(weak, o.T.clamp(pat + 1, max=3), pat)
            newpat = o.where(strong, o.T.zeros_like(pat), newpat)
            self.meta.copy_((self.meta & _NOT_P) | newpat)
        else:
            newpat = np.where(weak, np.minimum(pat + np.uint8(1), np.uint8(3)), pat)
            newpat = np.where(strong, np.uint8(0), newpat).astype(np.uint8)
            self.meta[...] = (self.meta & np.uint8(_NOT_P)) | newpat
        cand_free = weak & (newpat >= pat_n)
        # FANIN_MIN floor: allowed_j = occ_j - fanin_min, weakest first
        occ_n = o.count(occ, axis=1)
        allowed = o.maximum(occ_n - fmin, o.zeros(occ_n.shape, "i64"))
        want = o.count(cand_free, axis=1)
        tofree = cand_free
        over = o.np(want > allowed)
        if over.any():
            rows_over = np.flatnonzero(over)
            ro = o.asarr(rows_over, "i64")
            vv = o.where(cand_free[ro], v[ro], o.full(v[ro].shape, np.inf, "f32"))
            _, order = o.sort_rows(vv)                        # weakest first, stable
            rank = o.zeros(order.shape, "i64")
            ar = o.arange(self.F, "i64")[None, :].expand(order.shape).contiguous() if o.torch else \
                np.broadcast_to(np.arange(self.F), order.shape)
            if o.torch:
                rank.scatter_(1, order, ar)
            else:
                np.put_along_axis(rank, order, ar, axis=1)
            keep_mask = rank < allowed[ro][:, None]
            sub = cand_free[ro] & keep_mask
            if o.torch:
                tofree = tofree.clone()
            else:
                tofree = tofree.copy()
            tofree[ro] = sub
        jj, ff = o.nonzero(tofree)
        n_free = int(len(jj))
        cohort = (self.meta & (int(_U_BIT) if o.torch else _U_BIT)) != 0
        n_free_cohort = int(o.item(o.count(tofree & cohort)))
        if n_free:
            self.idx[jj, ff] = -1
            self._gi[jj, ff] = self.n_in
            for arr in (self.W, self.S, self.D, self.Ff, self.Es):
                arr[jj, ff] = 0.0
            self.meta[jj, ff] = 0
        # the kept sensor: survivors of the new cohort old enough
        keptm = elig & ~tofree & cohort & (age >= keep_age)
        n_kept = int(o.item(o.count(keptm)))
        if n_kept:
            if o.torch:
                self.meta.copy_(o.where(keptm, self.meta & _NOT_U, self.meta))
            else:
                self.meta[keptm] &= np.uint8(_NOT_U)
        self.occupied -= n_free
        self.freed_total += n_free
        if getattr(self, "_filo_J", None) is not None:
            self._filo_refresh_sids()
        self.freed_after_grace += n_free_cohort
        self.kept += n_kept
        self.freed_last = n_free
        self.kept_last = n_kept
        return {"freed": n_free, "freed_cohort": n_free_cohort, "kept": n_kept,
                "checked": int(o.item(o.count(elig)))}

    # ------------------------------------------------------------------ neurogenesis (12.5)
    def grow_rows(self, k: int, tag: str | None = None) -> None:
        """Append k input axons at the END (append-only; old slots bit-identical). Body from
        a tag seed, positions from the new block's own tag (default f"{tag_in}@{n_in}"):
        no old position moves. Candidate lists
        are REBUILT for every column (new axons are neighbours of old neurons)."""
        k = int(k)
        if k <= 0:
            return
        o = self.o
        n0 = self.n_in
        tf, ts = self._draw_block_in(n0, k)
        self.tf = o.cat([self.tf, o.copyarr(tf, "f32")])
        self.ts = o.cat([self.ts, o.copyarr(ts, "f32")])
        tag = f"{self.tag_in}@{n0}" if tag is None else str(tag)
        if any(b[0] == tag for b in self.blocks_in):
            raise ValueError(f"grow_rows: block tag {tag!r} already used")
        self.blocks_in.append([tag, n0, k])
        self.xyz_in_np = np.vstack([self.xyz_in_np, xyz_for(tag, k)]).astype(_F32)
        self.n_in = n0 + k
        self._a = o.cat([self._a[:n0], o.zeros((k + 1,), "f32")])
        self._sync_gi()                                   # the sentinel moved to n_in
        self._xbuf = o.cat([self._xbuf[:, :n0], o.zeros((self.grow_buf, k + 1), "f32")], 1)
        self._xe = o.zeros((self.n_in + 1,), "f32")
        self._upload_xyz()
        self.cand = self._build_candidates(np.arange(self.n_out))
        if getattr(self, "_filo_J", None) is not None:
            self.filo_rearm()                             # GROWDRIVE: traces follow the resize

    def grow_cols(self, k: int, tag: str | None = None) -> None:
        """Append k post-neurons at the END, born with NO slots (they grow). Old slots,
        their meta, D and factors are bit-identical (test (9))."""
        k = int(k)
        if k <= 0:
            return
        o = self.o
        n0 = self.n_out
        gf, gs = self._draw_block_out(n0, k)
        self.gf = o.cat([self.gf, o.copyarr(gf, "f32")])
        self.gs = o.cat([self.gs, o.copyarr(gs, "f32")])
        tag = f"{self.tag_out}@{n0}" if tag is None else str(tag)
        if any(b[0] == tag for b in self.blocks_out):
            raise ValueError(f"grow_cols: block tag {tag!r} already used")
        self.blocks_out.append([tag, n0, k])
        self.xyz_out_np = np.vstack([self.xyz_out_np, xyz_for(tag, k)]).astype(_F32)
        self.n_out = n0 + k
        F = self.F
        self.idx = o.cat([self.idx, o.full((k, F), -1, "i32")])
        self._gi = o.cat([self._gi, o.full((k, F), self.n_in, "i64")])
        for name in ("W", "S", "D", "Ff", "Es"):
            setattr(self, name, o.cat([getattr(self, name), o.zeros((k, F), "f32")]))
        self.meta = o.cat([self.meta, o.zeros((k, F), "u8")])
        self.e = o.cat([self.e, o.zeros((k,), "f32")])
        self._dbuf = o.cat([self._dbuf, o.zeros((self.grow_buf, k), "f32")], 1)
        self._xg = o.zeros((self.n_out, F), "f32")
        self._scr = o.zeros((self.n_out, F), "f32")
        self._upload_xyz()
        if self.cand.shape[1]:
            self.cand = o.cat([self.cand, self._build_candidates(np.arange(n0, n0 + k))])
        else:
            self.cand = o.full((self.n_out, 0), -1, "i32")
        if getattr(self, "_filo_J", None) is not None:
            self.filo_rearm()                             # GROWDRIVE: traces follow the resize

    # ------------------------------------------------------------------ surgery (self-edit)
    def _lut(self, ids):
        lut = np.zeros(self.n_in + 1, np.bool_)
        ids = np.asarray(ids, np.int64)
        lut[ids] = True
        return self.o.asarr(lut, "bool")

    def zero_rows(self, ids) -> None:
        """Code-neuron rewrite of INPUT axons `ids`: every slot reading them gets W = S = 0
        and age 0 + patience 0 (young, immune for the grace -- 12.4). The slots STAY. D is
        left alone (synapse2's rule)."""
        ids = np.asarray(ids, np.int64)
        if not ids.size:
            return
        o = self.o
        idx64 = self.idx.long() if o.torch else self.idx.astype(np.int64)
        m = self._lut(ids)[idx64] & (idx64 >= 0)
        self._zero_mask(m)

    def zero_cols(self, ids) -> None:
        ids = np.asarray(ids, np.int64)
        if not ids.size:
            return
        o = self.o
        m = o.zeros(self.idx.shape, "bool")
        m[o.asarr(ids, "i64")] = True
        m = m & (self.idx >= 0)
        self._zero_mask(m)

    def _zero_mask(self, m) -> None:
        o = self.o
        if o.torch:
            self.W.masked_fill_(m, 0.0)
            self.S.masked_fill_(m, 0.0)
            self.meta.copy_(o.where(m, self.meta & int(_U_BIT), self.meta))
        else:
            self.W[m] = 0.0
            self.S[m] = 0.0
            self.meta[m] &= _U_BIT

    def snapshot_cols(self, ids) -> dict:
        """Pre-edit snapshot of whole post-neurons (idx/W/S/D/meta rows). Host copies."""
        o = self.o
        ids = np.asarray(ids, np.int64)
        J = o.asarr(ids, "i64")
        return {"kind": "cols", "ids": ids.copy(),
                **{n: o.np(getattr(self, n)[J]) for n in ("idx", "W", "S", "D", "meta")}}

    def restore_cols(self, snap: dict) -> int:
        """Undo: put the snapshot rows back (slots, beads, bias, meta), recompute their
        factors, fix the occupied counter. Returns the number of slots restored."""
        o = self.o
        J = o.asarr(snap["ids"], "i64")
        old_occ = int(o.item(o.count(self.idx[J] >= 0)))
        for n, dt in (("idx", "i32"), ("W", "f32"), ("S", "f32"), ("D", "f32"),
                      ("meta", "u8")):
            getattr(self, n)[J] = o.asarr(snap[n], dt)
        self.Ff[J] = 0.0
        self.Es[J] = 0.0
        sub = self.idx[J]
        rr, ff = o.nonzero(sub >= 0)
        if len(rr):
            jj = J[rr]
            ii = sub[rr, ff]
            ii = ii.long() if o.torch else ii.astype(np.int64)
            f1, e1 = self._factors_for(ii, jj, self.relax_every)
            self.Ff[jj, ff] = f1
            self.Es[jj, ff] = e1
        self._sync_gi()
        new_occ = int(len(rr))
        self.occupied += new_occ - old_occ
        return new_occ

    def snapshot_rows(self, ids) -> dict:
        """Pre-edit snapshot of every slot reading input axons `ids`: coordinates + values."""
        o = self.o
        ids = np.asarray(ids, np.int64)
        idx64 = self.idx.long() if o.torch else self.idx.astype(np.int64)
        m = self._lut(ids)[idx64] & (idx64 >= 0)
        jj, ff = o.nonzero(m)
        return {"kind": "rows", "ids": ids.copy(), "j": o.np(jj), "f": o.np(ff),
                **{n: o.np(getattr(self, n)[jj, ff]) for n in ("idx", "W", "S", "D", "meta")}}

    def restore_rows(self, snap: dict) -> int:
        """Undo a row edit: restore W/S/D/meta at each snapshotted slot whose idx is still the
        same axon (a slot that was pruned or re-grown since is NOT touched). Returns the
        number restored; the caller treats restored < len(snap['j']) as a partial undo."""
        o = self.o
        if len(snap["j"]) == 0:
            return 0
        jj = o.asarr(snap["j"], "i64")
        ff = o.asarr(snap["f"], "i64")
        same = o.np(self.idx[jj, ff]) == snap["idx"]
        if not same.any():
            return 0
        s = o.asarr(np.flatnonzero(same), "i64")
        j2, f2 = jj[s], ff[s]
        for n, dt in (("W", "f32"), ("S", "f32"), ("D", "f32"), ("meta", "u8")):
            getattr(self, n)[j2, f2] = o.asarr(snap[n][same], dt)
        return int(same.sum())

    # ------------------------------------------------------------------ sensors
    def fanin(self) -> np.ndarray:
        return self.o.np(self.o.count(self._occ(), axis=1)).astype(np.int64)

    def fanout(self) -> np.ndarray:
        """Slots per input axon (host)."""
        idx = self.o.np(self.idx).ravel()
        return np.bincount(idx[idx >= 0], minlength=self.n_in).astype(np.int64)

    def gap(self) -> float:
        """TwoBeadAssoc.gap over OCCUPIED slots (free slots are 0 in both beads)."""
        o = self.o
        n = max(1, self.occupied)
        num = float(o.item(o.sum(o.abs(self.W - self.S)))) / n
        den = (float(o.item(o.sum(o.abs(self.S)))) + float(o.item(o.sum(o.abs(self.W))))) / n \
            + 1e-6
        g = num / den
        return min(max(g, 0.0), 1.0) if math.isfinite(g) else 0.0

    def gap_hat(self) -> float:
        o = self.o
        n = max(1, self.occupied)
        sh = self.s_hat()
        num = float(o.item(o.sum(o.abs(self.W - sh)))) / n
        den = (float(o.item(o.sum(o.abs(sh)))) + float(o.item(o.sum(o.abs(self.W))))) / n \
            + 1e-6
        g = num / den
        return min(max(g, 0.0), 1.0) if math.isfinite(g) else 0.0

    def syn_len_mean(self) -> float:
        o = self.o
        occ = self._occ()
        if self.occupied == 0:
            return 0.0
        idx64 = self.idx.long() if o.torch else self.idx.astype(np.int64)
        d = self._xyz_in[idx64] - self._xyz_out[:, None, :]
        L = ((d * d).sum(-1)) ** 0.5
        L = o.where(occ, L, o.zeros(L.shape, "f32"))
        return float(o.item(o.sum(L))) / self.occupied

    def gauges(self) -> dict:
        """Heartbeat keys (12.4 gauges, per organ). Every value finite."""
        o = self.o
        n = max(1, self.occupied)
        fin = self.fanin()
        denom = self.kept + self.freed_after_grace
        g = {"syn_open": float(self.occupied),
             "syn_frac": self.occupied / float(self.n_out * self.F),
             "syn_grown_epoch": float(self.grown_last),
             "syn_pruned_epoch": float(self.freed_last),
             "syn_kept_epoch": float(self.kept_last),
             "syn_grown_total": float(self.grown_total),
             "syn_pruned_total": float(self.freed_total),
             "syn_kept_frac": (self.kept / denom) if denom else 0.0,
             "fanin_median": float(np.median(fin)) if fin.size else 0.0,
             "fanin_min_cols": float((fin < int(self.knobs["fanin_min"])).sum()),
             "full_cols": float((fin >= self.F).sum()),
             "full_frac": float((fin >= self.F).mean()) if fin.size else 0.0,
             "syn_len_mean": self.syn_len_mean(),
             "gap": self.gap(), "gap_hat": self.gap_hat(),
             "stm_norm": float(o.item(o.sum(o.abs(self.W)))) / n,
             "ltm_norm": float(o.item(o.sum(o.abs(self.S)))) / n,
             "eta_eff": float(self.eta_eff), "eta_gain": float(self.eta_gain),
             "salience": float(self.salience), "t": float(self.t),
             "bias_scale": float(self.bias_scale),
             "n_learn": float(self.n_learn), "n_relax": float(self.n_relax),
             "n_consolidate": float(self.n_consolidate), "n_skipped": float(self.n_skipped),
             "n_grow_events": float(self.n_grow_events),
             "n_prune_checks": float(self.n_prune_checks),
             "a_mean": float(o.item(o.sum(self.a))) / self.n_in,
             "e_mean": float(o.item(o.sum(self.e))) / self.n_out,
             "mem_mib": self.memory_mib()}
        for kk, vv in list(g.items()):
            if not math.isfinite(vv):
                g[kk] = 0.0
        return g

    def memory_mib(self) -> float:
        """Resident bytes, counted: per slot idx(4) + gather index(8) + W,S,D,Ff,Es(20) +
        meta(1) + 2 scratch(8) = 41 B, plus the candidate lists, the (x, err) ring and the
        vectors. (torch on CUDA adds allocator slack and per-call temporaries: the bench
        reports torch.cuda.max_memory_allocated beside this.)"""
        slots = self.n_out * self.F
        b = slots * (4 + 8 + 5 * 4 + 1 + 2 * 4)
        b += int(self.cand.shape[0]) * int(self.cand.shape[1]) * 4
        b += self.grow_buf * ((self.n_in + 1) + self.n_out) * 4
        b += (self.n_in + 1) * (4 * 2 + 12) + self.n_out * (4 * 3 + 12) + self.n_in * 8
        return b / (1024 * 1024)

    def finite_check(self) -> dict:
        """Raises AssertionError (explicitly, not `assert`) on any violated invariant:
        finite beads, free slots W = S = D = Ff = Es = 0 and meta = 0, idx in range, no
        duplicate axon in a column, D in [0, 1], occupied counter exact."""
        o = self.o
        for n in ("W", "S", "D", "Ff", "Es"):
            if not o.isfinite_all(getattr(self, n)):
                raise AssertionError(f"ELLAssoc.finite_check: {n} not finite")
        if not (o.isfinite_all(self._a) and o.isfinite_all(self.e)):
            raise AssertionError("ELLAssoc.finite_check: a/e not finite")
        free = self.idx < 0
        for n in ("W", "S", "D", "Ff", "Es"):
            bad = int(o.item(o.count(free & (getattr(self, n) != 0))))
            if bad:
                raise AssertionError(f"ELLAssoc.finite_check: {bad} free slots with {n} != 0")
        if int(o.item(o.count(free & (self.meta != 0)))):
            raise AssertionError("ELLAssoc.finite_check: free slot with meta != 0")
        idx = o.np(self.idx)
        if idx.min(initial=0) < -1 or idx.max(initial=-1) >= self.n_in:
            raise AssertionError("ELLAssoc.finite_check: idx out of range")
        occ = int((idx >= 0).sum())
        if occ != self.occupied:
            raise AssertionError(f"ELLAssoc.finite_check: occupied {self.occupied} != {occ}")
        s = np.sort(idx, axis=1)
        dup = (s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)
        if dup.any():
            raise AssertionError("ELLAssoc.finite_check: duplicate axon in a column")
        gi = o.np(self._gi)
        if not np.array_equal(gi, np.where(idx < 0, self.n_in, idx)):
            raise AssertionError("ELLAssoc.finite_check: gather index out of sync with idx")
        D = o.np(self.D)
        if (D < 0).any() or (D > 1).any():
            raise AssertionError("ELLAssoc.finite_check: D outside [0, 1]")
        if float(o.item(self._a[self.n_in])) != 0.0:
            raise AssertionError("ELLAssoc.finite_check: sentinel a[n_in] != 0")
        return {"occupied": occ, "free": int(idx.size - occ)}

    def weights_hash(self) -> str:
        o = self.o
        return _sha(o.np(self.idx).tobytes() + o.np(self.W).tobytes() + o.np(self.S).tobytes())

    # ------------------------------------------------------------------ autosave (12.10)
    def state(self) -> dict:
        """EVERY field, as host numpy COPIES (the child keeps learning while the checkpoint
        pickles). Ff/Es are NOT persisted -- they are elementwise functions of idx and the
        body and are rebuilt on load (bit-identically: test (8))."""
        o = self.o
        st = {"v": STATE_VERSION, "cls": "ELLAssoc",
              "n_in": self.n_in, "n_out": self.n_out, "F": self.F,
              "idx": o.np(self.idx), "W": o.np(self.W), "S": o.np(self.S),
              "D": o.np(self.D), "meta": o.np(self.meta),
              "a": o.np(self.a), "e": o.np(self.e),
              "tf": o.np(self.tf), "ts": o.np(self.ts), "gf": o.np(self.gf),
              "gs": o.np(self.gs),
              "xyz_in": np.array(self.xyz_in_np, copy=True),
              "xyz_out": np.array(self.xyz_out_np, copy=True),
              "xyz_in_sha": _sha(self.xyz_in_np.tobytes()),
              "xyz_out_sha": _sha(self.xyz_out_np.tobytes()),
              "tag_in": self.tag_in, "tag_out": self.tag_out, "sigma": float(self.sigma),
              "cand": o.np(self.cand), "cand_cap": int(self.cand_cap),
              "seed": int(self.seed), "tau_fast": list(self.tau_fast),
              "tau_slow": list(self.tau_slow), "neuron_gain": list(self.neuron_gain),
              "tau_ltm": float(self.tau_ltm),
              "blocks_in": [list(b) for b in self.blocks_in],
              "blocks_out": [list(b) for b in self.blocks_out],
              "t": int(self.t), "bias_scale": float(self.bias_scale),
              "eta_gain": float(self.eta_gain), "salience": float(self.salience),
              "occupied": int(self.occupied), "grown_total": int(self.grown_total),
              "freed_total": int(self.freed_total), "kept": int(self.kept),
              "freed_after_grace": int(self.freed_after_grace), "n_epoch": int(self.n_epoch),
              "n_grow_events": int(self.n_grow_events),
              "n_prune_checks": int(self.n_prune_checks),
              "grown_last": int(self.grown_last), "freed_last": int(self.freed_last),
              "kept_last": int(self.kept_last),
              "n_learn": int(self.n_learn), "n_relax": int(self.n_relax),
              "n_consolidate": int(self.n_consolidate), "n_skipped": int(self.n_skipped),
              "xp": self.xp, "device": self.device,
              "grow_buf": int(self.grow_buf), "xbuf": o.np(self._xbuf[:, : self.n_in]),
              "dbuf": o.np(self._dbuf), "bpos": int(self.bpos), "bfill": int(self.bfill)}
        fs = self._filo_state()
        if fs is not None:
            st["filo"] = fs                       # GROWDRIVE (optional key: old states load)
        return st

    @staticmethod
    def peek(st: dict) -> dict:
        """The structural record (two-phase resume, 12.5): what to construct before load."""
        return {k: st[k] for k in ("n_in", "n_out", "F", "blocks_in", "blocks_out", "sigma",
                                   "cand_cap", "seed", "grow_buf")}

    @classmethod
    def from_state(cls, st: dict, xp: str = "numpy", device: str = "cpu", **kw) -> "ELLAssoc":
        """peek -> construct (no candidate build: they come from the state) -> load."""
        p = cls.peek(st)
        obj = cls(p["n_in"], p["n_out"], p["F"], seed=p["seed"], xp=xp, device=device,
                  tag_in=[(t, k) for t, _n0, k in p["blocks_in"]],
                  tag_out=[(t, k) for t, _n0, k in p["blocks_out"]], sigma=p["sigma"],
                  cand_cap=p["cand_cap"], grow_buf=p["grow_buf"], build_candidates=False,
                  **kw)
        obj.load(st)
        return obj

    def load(self, st: dict) -> None:
        """LEARNED + BODY + TOPOLOGY state from the checkpoint; BEHAVIOUR knobs from this run
        (B1). RAISES KeyError on ANY missing key (the CodeLayer rule), ValueError on a shape
        mismatch or on positions that do not re-derive from their tags."""
        missing = [k for k in _REQUIRED_KEYS if k not in st]
        if missing:
            raise KeyError(f"ELLAssoc.load: state is missing {missing}")
        if st["cls"] != "ELLAssoc":
            raise ValueError(f"ELLAssoc.load: state is a {st['cls']}")
        if (int(st["n_in"]), int(st["n_out"]), int(st["F"])) != (self.n_in, self.n_out, self.F):
            raise ValueError(f"ELLAssoc.load shape mismatch: state {st['n_in']}x{st['n_out']}"
                             f" F={st['F']} vs {self.n_in}x{self.n_out} F={self.F}")
        xin = np.asarray(st["xyz_in"], _F32)
        xout = np.asarray(st["xyz_out"], _F32)
        if _sha(xin.tobytes()) != st["xyz_in_sha"] or _sha(xout.tobytes()) != st["xyz_out_sha"]:
            raise ValueError("ELLAssoc.load: xyz sha mismatch (torn checkpoint?)")
        if not (np.array_equal(xin, xyz_space(st["blocks_in"]))
                and np.array_equal(xout, xyz_space(st["blocks_out"]))):
            raise ValueError("ELLAssoc.load: xyz do not re-derive from their tags")
        o = self.o
        self.idx = o.copyarr(st["idx"], "i32")
        self.W = o.copyarr(st["W"], "f32")
        self.S = o.copyarr(st["S"], "f32")
        self.D = o.copyarr(st["D"], "f32")
        self.meta = o.copyarr(st["meta"], "u8")
        self._a = o.cat([o.copyarr(st["a"], "f32"), o.zeros((1,), "f32")])
        self.e = o.copyarr(st["e"], "f32")
        self.tf, self.ts = o.copyarr(st["tf"], "f32"), o.copyarr(st["ts"], "f32")
        self.gf, self.gs = o.copyarr(st["gf"], "f32"), o.copyarr(st["gs"], "f32")
        self.xyz_in_np, self.xyz_out_np = np.array(xin, copy=True), np.array(xout, copy=True)
        self.tag_in, self.tag_out = str(st["tag_in"]), str(st["tag_out"])
        self.sigma = float(st["sigma"])
        self.cand = o.copyarr(st["cand"], "i32")
        self.cand_cap = int(st["cand_cap"])
        self.seed = int(st["seed"])
        self.tau_fast = tuple(float(v) for v in st["tau_fast"])
        self.tau_slow = tuple(float(v) for v in st["tau_slow"])
        self.neuron_gain = tuple(float(v) for v in st["neuron_gain"])
        self.tau_ltm = float(st["tau_ltm"])
        self.blocks_in = [list(b) for b in st["blocks_in"]]
        self.blocks_out = [list(b) for b in st["blocks_out"]]
        self.t = int(st["t"])
        self.bias_scale = float(st["bias_scale"])
        for k in ("occupied", "grown_total", "freed_total", "kept", "freed_after_grace",
                  "n_epoch", "n_grow_events", "n_prune_checks", "grown_last", "freed_last",
                  "kept_last", "n_learn", "n_relax", "n_consolidate", "n_skipped"):
            setattr(self, k, int(st[k]))
        self.eta_gain = float(st["eta_gain"])
        self.salience = min(max(float(st["salience"]), 1.0),
                            max(1.0, float(self.knobs.get("salience_max", 1.0))))
        self._xe = o.zeros((self.n_in + 1,), "f32")
        if int(st["grow_buf"]) != self.grow_buf:
            raise ValueError("ELLAssoc.load: grow_buf (BIRTH) differs from the state")
        xb = o.copyarr(st["xbuf"], "f32")
        self._xbuf = o.cat([xb, o.zeros((self.grow_buf, 1), "f32")], 1)
        self._dbuf = o.copyarr(st["dbuf"], "f32")
        self.bpos, self.bfill = int(st["bpos"]), int(st["bfill"])
        self._xg = o.zeros((self.n_out, self.F), "f32")
        self._scr = o.zeros((self.n_out, self.F), "f32")
        self.Ff = o.zeros((self.n_out, self.F), "f32")
        self.Es = o.zeros((self.n_out, self.F), "f32")
        self._upload_xyz()
        self._sync_gi()
        self.relax_every = None                       # force the factor rebuild
        self._filo_J = None
        if not self._filo_load(st.get("filo")) and not st.get("filo"):
            self._frng = np.random.default_rng(int(self.seed) + 7919 + int(self.n_grow_events))
        self._apply_knobs()                           # re-arms the window when filo has none

    def __repr__(self) -> str:
        return (f"ELLAssoc({self.n_in}->{self.n_out}, F={self.F}, xp={self.xp}:{self.device},"
                f" open={self.occupied}, t={self.t})")


def selftest() -> None:
    """Cheap smoke test. The real proof is alma_lang/test_synapse3.py."""
    rng = np.random.default_rng(0)
    M = rng.normal(0, 1, (24, 12)).astype(_F32)
    a = ELLAssoc(24, 12, 24, eta=0.5, seed=3, sigma=1.0)
    a.connect_dense()
    X = rng.normal(0, 1, (300, 24)).astype(_F32)
    e = 1.0
    for _ in range(6):
        for x in X:
            e = a.learn(x, x @ M)
    assert e < 0.1, e
    a.consolidate(1.0)
    assert a.gap() == 0.0
    a.finite_check()
    b = ELLAssoc.from_state(a.state())
    assert b.weights_hash() == a.weights_hash()
    print("synapse3 selftest OK:", a, {k: round(v, 4) for k, v in a.gauges().items()})


if __name__ == "__main__":
    selftest()
