#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TwoBeadAssoc -- STM + LTM in one synapse, and forgetting that never points at zero.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md section 3.1 as REPLACED by section 8.6.

WHAT IS BROKEN / WHAT IS ONLY ASSUMED (said first, per Iddo's law):
  * NOTHING HERE HAS TOUCHED A LIVING CHILD. Every number below was measured on synthetic
    data on the PC with `alma_lang/test_synapse2.py`. Whether channel A actually learns the
    board better with two beads than with v2's single leaky W_d is NOT measured here.
  * The spec's memory figure for channel A ("W+S+Ff+Fs+D = 5 x 25.9 MB") UNDERCOUNTS. The
    allocation-free relax needs a scratch buffer as well, and this implementation stores
    Es = exp(-RELAX_EVERY/ts_ij) instead of Fs (one matrix either way). MEASURED for
    5153x1256 float32 in full mode: 6 matrices = 148.1 MiB resident (W, S, Ff, Es, D,
    scratch). The checkpoint carries W + S = 49.4 MiB (computed: 2 x 24.7 MiB): since spec
    9.9 `state()` no longer persists D; `load()` rebuilds it from (t, bias_scale, ts, gs) by
    the closed form D = bias_scale*exp(-t/ts_ij) (the light-mode path). The running product
    and the closed form differ by float32 rounding, so a relax after a load is NOT bit-equal
    to a relax without the reload: MEASURED in test_synapse2.py
    (test_relax_after_load_matches_relax_without_reload) -- the spec's bound is 1e-6 relative
    and the test prints the measured maximum.
  * SALIENCE (spec 9.4) is applied AFTER the arousal clip: eta_eff = eta * clip(eta_gain,
    ETA_MIN, ETA_MAX) * clip(salience, 1, SALIENCE_MAX) with SALIENCE_MAX = 1 + B_SALIENCE.
    Before 9.4 the integrator multiplied the salience INTO the gain before the clip, so at
    ETA_MAX the birthright bought nothing (the proof measured eta_gain pinned at 2.0).
  * `light=True` IS NOT FOR CHANNEL A. MEASURED relax(64), PC, numpy 2.5, THREADS default:

        shape                 full                      light
        5153x1256 (chan A)    54,061 us / 148.1 MiB     495,478 us / 49.4 MiB
        5153x80   (door)       3,670 us /   9.4 MiB      38,895 us /  3.1 MiB
        1256x80   (V_f)          654 us /   2.3 MiB       6,709 us /  0.8 MiB

    Channel A relax runs once per 64 steps = once per 0.70 s at 91 steps/s, so FULL costs
    7.7% of the wall clock and LIGHT costs 71% -- light on channel A would halve his life.
    RECOMMENDATION to the integrator: full for all three. Light exists for a memory-bound
    box, and on the small organs it costs 3.7 ms and 6.7 ms per relax, which is affordable.
  * gap() is 0.0 at the LITERAL zero birth (W = S = 0), not 1.0 as section 8.6's prose says.
    It reaches ~1.0 after the first learn() while S is still empty. The bound [0, 1] holds.
  * BIGGER: gap() AS SPECIFIED IS A CLOCK, NOT A SENSOR, FOR THE FIRST ~100k STEPS. Because
    S warms up from zero on the ts timescale, S ~ (1-D)*W and therefore gap ~ D/(2-D) almost
    regardless of what the child has learned. MEASURED over a 10k-step run from a zero birth:
    gap stayed in [0.933, 1.000] the whole way. Spec 8.4 feeds it into fatigue
    (`fatigue += FATIGUE_RISE*(1 + GAP_COUPLING*gap)`), so the newborn will sit at the
    MAXIMUM fatigue multiplier for his first ~100k steps and then drift down as a function of
    AGE, not of learning. Section 8 is the contract, so gap() is implemented exactly as
    written and is what Drives should read; `gap_hat()` is provided beside it (debiased, ~0
    at birth, rises with genuinely unconsolidated learning) as a gauge, for Fable to rule on.
  * The bias-correction denominator 1 - D is formed in float32 from D ~ 0.9987 at the first
    relax, so it carries ~1e-4 relative error there. MEASURED consequence on W: the first
    relax moves W by (S_hat - W) * Ff with |S_hat/W - 1| < 2e-4 and Ff < 7e-3, i.e. a
    relative perturbation below 1.4e-6. Irrelevant, but it is there and it is not zero.

THE ONE THING THIS FILE EXISTS TO PREVENT.
  v2's Assoc leaked every strand toward ZERO (`W_d *= (1 - leak_d)`). The 2x2 workflow
  measured what that does to Yigal: 0.75 -> 0.46 -> 0.31 -> 0.24 as the leak was raised.
  Monotonic destruction. Here forgetting is Benna-Fusi: the FAST bead W leaks toward the
  SLOW bead S (which is W's own long average), and S follows W. Nothing is pulled toward
  zero. The unit test `test_leak_to_zero_killer` is the guard: mean|W| after 50,000 learn
  steps WITH relax must stay >= 0.8x the same run WITHOUT relax, same data, same seed.
  MEASURED: 0.9997. But that test is WEAK at the shipped taus and the report must say so:
  Ff averages 1.19e-3 per relax, and the delta rule re-drives W every step, so even a leak
  pointed at ZERO at that same rate scores 0.984. The direction only becomes decisive at a
  rate that bites. MEASURED at 0.002 per learn step (inside v2's own leak_d range), 50,000
  steps, same data and seed:

        no forgetting     mean|W| = 0.8245   (1.000x)
        leak toward ZERO  mean|W| = 0.3163   (0.384x)   <- v2, the measured scar
        leak toward S     mean|W| = 0.7921   (0.961x)   <- this file

  THE CONSEQUENCE FOR THE INTEGRATOR: at TAU_FAST_MIN = 20000 the forgetting this synapse
  does is very gentle. If Fable wants forgetting that is actually felt in his behaviour,
  TAU_FAST has to come down -- and the point of this file is that it now CAN, safely.

WHY THE BIAS CORRECTION.
  At birth S = 0. A naive `W += (S - W) * Ff` with an empty S IS a leak toward zero, which
  is the very bug this file exists to prevent, just wearing a nicer name. So relax uses the
  Adam-style debiased S_hat = S / (1 - D), where D is the running product of
  Es = exp(-RELAX_EVERY/ts_ij). At the first relax S = W*(1-Es) and 1-D = 1-Es, so
  S_hat == W exactly and relax moves nothing. The leak only starts to bite once S carries a
  real average.

  consolidate(c) does `S += c*(W-S)` (spec) AND `D *= (1-c)`. The second half is NOT in the
  spec and is REQUIRED: without it, a sleep's `S += 0.9*(W-S)` followed by a relax would
  divide the new S by a warm-up denominator of ~0.0013. MEASURED without the correction:
  W moves 4.4x on the first relax after a sleep and 23.2x over the first forty, compounding.
  With it, W moves 1.0000x (measured) and mean|W| survives a sleep at 1.0000x. With it the
  bookkeeping stays consistent -- in the warm-up regime S ~ (1-D)*W, so after consolidation
  S ~ (1 - (1-c)D)*W = (1 - D_new)*W, which is exactly what D *= (1-c) records. c = 1.0
  gives S == W and D == 0: fully consolidated, no bias, gap() == 0.

THE RNG.
  BODY draws only (per-axon tf/ts, per-neuron gf/gs), from np.random.default_rng(seed) --
  NEVER alma_lang.entropy, which under ALMA_ENTROPY=hardware gives a different draw at every
  birth (the body bug of 2026-09-21; alma_lang/loom.py fixed_projection has exactly this
  defect). There is no life RNG in this class at all, so there is no bit-generator state to
  restore, tolerantly or otherwise.

KNOB CLASSES (spec 8.2).
  BIRTH     seed, tau_fast, tau_slow, neuron_gain, tau_ltm -> drawn once, persisted, NEVER
            re-applied after load.
  BEHAVIOUR eta, relax_every, eta_min, eta_max, err -> kept in self.knobs and re-applied by
            _apply_knobs() after every load (the B1 pattern).
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

try:
    from kita.constants_v3 import BEHAVIOUR, BIRTH
except ImportError:  # running without the repo root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kita.constants_v3 import BEHAVIOUR, BIRTH

_F32 = np.float32
STATE_VERSION = 1


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    """v2's _cos (kita_v2.py line 305), verbatim: 0.0 when either side is empty."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b) / (na * nb) if na > 1e-9 and nb > 1e-9 else 0.0


class TwoBeadAssoc:
    """One normalised-delta associator carrying two beads per strand.

    W  float32 [in, out]   the FAST bead (STM). This is the weight that acts: predict() is
                           x @ W and learn() writes ONLY here, with v2 Assoc.learn's
                           arithmetic verbatim, so W behaves exactly like today's W_d.
    S  float32 [in, out]   the SLOW bead (LTM). Never learned directly; it follows W.
    tf float32 [in]        per-AXON fast time constant, log-uniform in TAU_FAST     [IDDO]
    ts float32 [in]        per-AXON slow time constant, log-uniform in
                           [max(TAU_SLOW_MIN, 2*tf_i), TAU_SLOW_MAX] -- ts_i > tf_i always
    gf float32 [out]       per-NEURON factor on tf, log-uniform in NEURON_GAIN      [IDDO]
    gs float32 [out]       per-NEURON factor on ts, log-uniform in NEURON_GAIN      [IDDO]
                           effective constants tf_ij = tf_i*gf_j, ts_ij = ts_i*gs_j
                           ("per axon AND per neuron" -- Iddo, spec 8.6)
    tau_ltm                life-long decay of S. BIRTH["TAU_LTM"] = inf = OFF       [IDDO]
                           A FINITE value decays S toward its ROW MEAN, never toward 0.
    """

    def __init__(self, in_dim: int, out_dim: int,
                 eta: float = BEHAVIOUR["ETA_A"],
                 tau_fast: tuple = (BIRTH["TAU_FAST_MIN"], BIRTH["TAU_FAST_MAX"]),
                 tau_slow: tuple = (BIRTH["TAU_SLOW_MIN"], BIRTH["TAU_SLOW_MAX"]),
                 neuron_gain: tuple = (BIRTH["NEURON_GAIN_MIN"], BIRTH["NEURON_GAIN_MAX"]),
                 tau_ltm: float = BIRTH["TAU_LTM"],
                 relax_every: int = BEHAVIOUR["RELAX_EVERY"],
                 eta_min: float = BEHAVIOUR["ETA_MIN"],
                 eta_max: float = BEHAVIOUR["ETA_MAX"],
                 err: str = "cos", seed: int = 0, light: bool = False,
                 knobs_from_cli: dict | None = None,
                 salience_max: float = 1.0 + BEHAVIOUR["B_SALIENCE"]):
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        # ---- BEHAVIOUR knobs (B1 pattern: this run's launch line wins over the checkpoint)
        k = {"eta": float(eta), "relax_every": int(relax_every),
             "eta_min": float(eta_min), "eta_max": float(eta_max), "err": str(err),
             "salience_max": float(salience_max)}
        if knobs_from_cli:
            k.update({kk: knobs_from_cli[kk] for kk in list(k) if kk in knobs_from_cli})
        self.knobs = k
        # ---- BIRTH knobs: read once; the arrays they draw are persisted and never re-drawn
        self.seed = int(seed)
        self.tau_fast = (float(tau_fast[0]), float(tau_fast[1]))
        self.tau_slow = (float(tau_slow[0]), float(tau_slow[1]))
        self.neuron_gain = (float(neuron_gain[0]), float(neuron_gain[1]))
        self.tau_ltm = float(tau_ltm)
        self.light = bool(light)

        self.W = np.zeros((self.in_dim, self.out_dim), _F32)
        self.S = np.zeros((self.in_dim, self.out_dim), _F32)
        self.tf, self.ts, self.gf, self.gs = self._draw_body(self.seed)
        self.t = 0                 # relax-steps elapsed; drives the bias correction
        self.bias_scale = 1.0      # product of (1-c) over consolidations
        self.n_learn = 0
        self.n_relax = 0
        self.n_consolidate = 0
        self.n_skipped = 0         # learn() calls refused because x@x was ~0
        self._Ff = self._Es = self._D = self._scr = None
        self.relax_every = None
        self.salience = 1.0        # spec 9.4: the birthright's effector, in [1, salience_max]
        self._apply_knobs()        # sets the knobs and builds Ff/Es/D/scratch
        self.set_eta_gain(1.0)

    # ------------------------------------------------------------------ birth draws (BODY)
    def _draw_body(self, seed: int):
        """Seeded, reproducible, persisted. Draw ORDER is part of the contract (changing it
        re-rolls every body): tf[in], then ts's uniforms[in], then gf[out], then gs[out]."""
        rng = np.random.default_rng(int(seed))
        lo_f, hi_f = self.tau_fast
        tf = np.exp(rng.uniform(math.log(lo_f), math.log(max(hi_f, lo_f)), self.in_dim))
        lo_s = np.maximum(self.tau_slow[0], 2.0 * tf)
        hi_s = np.maximum(np.full(self.in_dim, self.tau_slow[1]), lo_s)
        u = rng.uniform(0.0, 1.0, self.in_dim)
        ts = np.exp(np.log(lo_s) + u * (np.log(hi_s) - np.log(lo_s)))
        lo_g, hi_g = self.neuron_gain
        gf = np.exp(rng.uniform(math.log(lo_g), math.log(max(hi_g, lo_g)), self.out_dim))
        gs = np.exp(rng.uniform(math.log(lo_g), math.log(max(hi_g, lo_g)), self.out_dim))
        return (tf.astype(_F32), ts.astype(_F32), gf.astype(_F32), gs.astype(_F32))

    # ------------------------------------------------------------------ knobs (B1 pattern)
    def _apply_knobs(self) -> None:
        """BEHAVIOUR knobs only. tf/ts/gf/gs/tau_ltm/seed are BIRTH and are NOT touched."""
        self.eta = float(self.knobs["eta"])
        self.eta_min = float(self.knobs["eta_min"])
        self.eta_max = float(self.knobs["eta_max"])
        self.salience_max = max(1.0, float(self.knobs.get("salience_max", 1.0)))
        self.err_mode = str(self.knobs["err"])
        new_every = int(self.knobs["relax_every"])
        rebuild = (self.relax_every != new_every) or (self._scr is None and not self.light)
        self.relax_every = new_every
        if rebuild:
            self._build_factors()
        self.set_eta_gain(getattr(self, "eta_gain", 1.0))

    def _build_factors(self) -> None:
        """Ff = 1-exp(-n/tf_ij), Es = exp(-n/ts_ij), the scratch buffer and (full mode only)
        the running bias product D. In light mode nothing [in,out] beyond W and S exists."""
        n = float(self.relax_every)
        self._chunk = max(1, int(1_000_000 // max(1, self.out_dim)))
        if self.light:
            self._Ff = self._Es = self._D = self._scr = None
            return
        shp = (self.in_dim, self.out_dim)
        self._Ff = np.empty(shp, _F32)
        self._Es = np.empty(shp, _F32)
        self._scr = np.empty(shp, _F32)
        for i0 in range(0, self.in_dim, self._chunk):
            i1 = min(self.in_dim, i0 + self._chunk)
            tf_ij = self.tf[i0:i1, None] * self.gf[None, :]
            ts_ij = self.ts[i0:i1, None] * self.gs[None, :]
            # expm1, not 1-exp: 1 - 0.99680 in float32 throws away three significant digits.
            np.negative(np.expm1(-n / tf_ij), out=self._Ff[i0:i1])
            np.exp(-n / ts_ij, out=self._Es[i0:i1])
        if self._D is None or self._D.shape != shp:
            self._D = self._rebuild_D()

    def _rebuild_D(self) -> np.ndarray:
        """D = bias_scale * exp(-t/ts_ij) -- the closed form of the running product, used to
        materialise D after a load and to derive it on the fly in light mode."""
        D = np.empty((self.in_dim, self.out_dim), _F32)
        chunk = max(1, int(1_000_000 // max(1, self.out_dim)))
        for i0 in range(0, self.in_dim, chunk):
            i1 = min(self.in_dim, i0 + chunk)
            ts_ij = self.ts[i0:i1, None] * self.gs[None, :]
            np.exp(-float(self.t) / ts_ij, out=D[i0:i1])
        D *= _F32(self.bias_scale)
        return D

    def set_eta_gain(self, g: float) -> float:
        """Arousal effector (Drives.eta_gain): eta_eff = eta * clip(g, ETA_MIN, ETA_MAX) *
        salience. The salience (9.4) sits OUTSIDE the clip and survives this call."""
        g = float(g)
        if not math.isfinite(g):
            g = 1.0
        self.eta_gain = min(max(g, self.eta_min), self.eta_max)
        self.eta_eff = self.eta * self.eta_gain * self.salience
        return self.eta_eff

    def set_salience(self, s: float) -> float:
        """Spec 9.4: the birthright as an effector, applied to eta_eff AFTER the arousal clip,
        bounded to [1, salience_max] (= [1, 1 + B_SALIENCE]). Non-finite -> 1.0."""
        s = float(s)
        if not math.isfinite(s):
            s = 1.0
        self.salience = min(max(s, 1.0), self.salience_max)
        self.eta_eff = self.eta * self.eta_gain * self.salience
        return self.eta_eff

    # ------------------------------------------------------------------ act
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, _F32) @ self.W

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, _F32) @ self.W

    def learn(self, x: np.ndarray, target: np.ndarray, err: str | None = None) -> float:
        """One consequence. v2 Assoc.learn's arithmetic for the fast weight, verbatim: err is
        measured on the prediction BEFORE the write, and the write is
            W += eta_eff / max(1e-6, x@x) * outer(x, target - pred)

        err='cos'  -> 0.5*(1 - cos(pred, target)) in [0,1]; 1.0 when ||pred|| < 1e-9
                      (channel A, channel B)
        err='nmse' -> mean((target-pred)^2) / max(1e-9, mean(target^2)) -- v2's err_f units
                      (V_f, the door predictor)
        Returns nan and writes NOTHING when x@x < 1e-9: a silent axon teaches nothing."""
        mode = self.err_mode if err is None else str(err)
        x = np.asarray(x, _F32)
        target = np.asarray(target, _F32)
        xx = float(x @ x)
        if not math.isfinite(xx) or xx < 1e-9:
            self.n_skipped += 1
            return float("nan")
        pred = x @ self.W
        d = target - pred
        if mode == "nmse":
            e = float(np.mean(d * d)) / max(1e-9, float(np.mean(target * target)))
        elif float(np.linalg.norm(pred)) < 1e-9:
            e = 1.0            # spec 8.6: a zero prediction is maximally wrong, not 0.5
        else:
            e = 0.5 * (1.0 - _cos(pred, target))
        self.W += _F32(self.eta_eff / max(1e-6, xx)) * np.outer(x, d).astype(_F32)
        self.n_learn += 1
        return float(e)

    # ------------------------------------------------------------------ forget / consolidate
    def relax(self, n_steps: int | None = None) -> None:
        """Called every RELAX_EVERY awake steps with n = RELAX_EVERY.

            t  += n
            S  += (W - S) * Fs           slow follows fast    (consolidation)
            D  *= Es                     bias bookkeeping
            W  += (S/(1-D) - W) * Ff     fast leaks toward the DEBIASED slow (forgetting)

        With the default n the fast path runs entirely in preallocated buffers: no allocation
        per call. Any other n takes the chunked path, which allocates row-chunk temporaries
        and recomputes the factors -- correct, just not free. relax(1e9) therefore gives
        W == S exactly (Ff = Fs = 1, D = 0), which is spec 3.1 test (c)."""
        n = int(self.relax_every if n_steps is None else n_steps)
        if n <= 0:
            return
        self.t += n
        self.n_relax += 1
        if self.light or n != self.relax_every:
            self._relax_chunked(n)
        else:
            self._relax_fast()
        if math.isfinite(self.tau_ltm) and self.tau_ltm > 0:
            self._ltm_decay(n)

    def _relax_fast(self) -> None:
        W, S, scr = self.W, self.S, self._scr
        np.subtract(W, S, out=scr)             # d = W - S
        scr *= self._Es
        np.subtract(W, scr, out=S)             # S = W - d*Es  ==  S + (W-S)*(1-Es)
        self._D *= self._Es
        np.subtract(_F32(1.0), self._D, out=scr)
        np.maximum(scr, _F32(1e-12), out=scr)
        np.divide(S, scr, out=scr)             # S_hat = S / (1-D)
        scr -= W
        scr *= self._Ff
        W += scr

    def _relax_chunked(self, n: int) -> None:
        nf = float(n)
        for i0 in range(0, self.in_dim, self._chunk):
            i1 = min(self.in_dim, i0 + self._chunk)
            tf_ij = self.tf[i0:i1, None] * self.gf[None, :]
            ts_ij = self.ts[i0:i1, None] * self.gs[None, :]
            Ff = (-np.expm1(-nf / tf_ij)).astype(_F32)
            Es = np.exp(-nf / ts_ij).astype(_F32)
            W = self.W[i0:i1]
            S = self.S[i0:i1]
            S[:] = W - (W - S) * Es
            if self.light:
                # D is never materialised in light mode: D = bias_scale*exp(-t/ts_ij) is the
                # same product, recomputed from the two scalars that survive a checkpoint.
                D = (_F32(self.bias_scale) * np.exp(-float(self.t) / ts_ij)).astype(_F32)
            else:
                self._D[i0:i1] *= Es
                D = self._D[i0:i1]
            den = np.maximum((1.0 - D).astype(_F32), _F32(1e-12))
            W += (S / den - W) * Ff

    def _ltm_decay(self, n: int) -> None:
        """A FINITE tau_ltm decays S toward its ROW MEAN -- never toward zero (spec 8.6).
        OFF by default (BIRTH["TAU_LTM"] = inf). Never run against a living child."""
        f = _F32(-math.expm1(-float(n) / self.tau_ltm))
        rm = self.S.mean(axis=1, dtype=np.float32)
        self.S *= _F32(1.0) - f
        self.S += (f * rm)[:, None]

    def consolidate(self, gain: float) -> None:
        """Sleep effector. S += c*(W-S) (spec) AND D *= (1-c) (required -- see the module
        docstring: without it the first relax after a sleep divides by a warm-up denominator
        and multiplies W by ~700). c = 1.0 -> S == W, D == 0, gap() == 0."""
        c = float(gain)
        if not math.isfinite(c) or c <= 0.0:
            return
        c = min(c, 1.0)
        if self.light:
            for i0 in range(0, self.in_dim, self._chunk):
                i1 = min(self.in_dim, i0 + self._chunk)
                self.S[i0:i1] += _F32(c) * (self.W[i0:i1] - self.S[i0:i1])
        else:
            scr = self._scr
            np.subtract(self.W, self.S, out=scr)
            scr *= _F32(c)
            self.S += scr
            self._D *= _F32(1.0 - c)
        self.bias_scale *= (1.0 - c)
        self.n_consolidate += 1

    # ------------------------------------------------------------------ sensors
    def gap(self) -> float:
        """G = mean|W-S| / (mean|S| + mean|W| + 1e-6), in [0, 1]. The interoceptive
        "how much have I learned that is not yet consolidated" sensor; Drives couples it into
        fatigue (spec 8.4). 0.0 at the literal zero birth, ~1.0 after the first learn while S
        is still empty, 0.0 after consolidate(1.0)."""
        num = float(np.mean(np.abs(self.W - self.S)))
        den = float(np.mean(np.abs(self.S))) + float(np.mean(np.abs(self.W))) + 1e-6
        g = num / den
        if not math.isfinite(g):
            return 0.0
        return min(max(g, 0.0), 1.0)

    def gap_hat(self) -> float:
        """NOT the spec's gap -- an alternative offered because gap() was MEASURED to be a
        clock, not a sensor, for the child's first ~100k steps (see the module docstring).
        Uses the DEBIASED slow bead: mean|W-S_hat| / (mean|S_hat| + mean|W| + 1e-6). This one
        is ~0 at birth, rises when W departs from its own long average, and falls again on
        consolidation -- which is what "unconsolidated learning" was supposed to mean.
        Drives uses gap() unless Fable rules otherwise; this is a gauge only."""
        if self._D is not None:
            den_b = np.maximum(1.0 - self._D, 1e-12)
            s_hat = self.S / den_b
        else:
            s_hat = self.S / max(1e-12, 1.0 - self.bias_scale
                                 * math.exp(-self.t / max(1e-9, float(np.median(self.ts))
                                                          * float(np.median(self.gs)))))
        num = float(np.mean(np.abs(self.W - s_hat)))
        den = float(np.mean(np.abs(s_hat))) + float(np.mean(np.abs(self.W))) + 1e-6
        g = num / den
        return min(max(g, 0.0), 1.0) if math.isfinite(g) else 0.0

    def gauges(self) -> dict:
        if self._D is not None:
            bias_mean = float(np.mean(1.0 - self._D))
        else:
            ts_med = float(np.median(self.ts)) * float(np.median(self.gs))
            bias_mean = 1.0 - self.bias_scale * math.exp(-self.t / max(1e-9, ts_med))
        g = {"gap": self.gap(),
             "gap_hat": self.gap_hat(),
             "stm_norm": float(np.mean(np.abs(self.W))),
             "ltm_norm": float(np.mean(np.abs(self.S))),
             "tf_median": float(np.median(self.tf)),
             "ts_median": float(np.median(self.ts)),
             "eta_eff": float(self.eta_eff),
             "eta_gain": float(self.eta_gain),
             "salience": float(self.salience),
             "t": float(self.t),
             "bias_scale": float(self.bias_scale),
             "bias_mean": bias_mean,
             "n_learn": float(self.n_learn),
             "n_relax": float(self.n_relax),
             "n_consolidate": float(self.n_consolidate),
             "n_skipped": float(self.n_skipped),
             "light": 1.0 if self.light else 0.0,
             "mem_mib": self.memory_mib()}
        for kk, vv in list(g.items()):
            if not math.isfinite(vv):
                g[kk] = 0.0
        return g

    def memory_mib(self) -> float:
        """Resident [in,out] float32 matrices. Counted, not guessed: full mode holds
        W, S, Ff, Es, D and one scratch; light mode holds W and S."""
        one = self.in_dim * self.out_dim * 4 / (1024 * 1024)
        return one * (2 if self.light else 6)

    # ------------------------------------------------------------------ surgery
    def zero_rows(self, ids) -> None:
        """Code-neuron rewrite: zero W AND S for these input axons. D is left alone -- a
        zeroed row has W = S = 0, so relax moves nothing there until it learns again."""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size:
            self.W[ids, :] = 0.0
            self.S[ids, :] = 0.0

    def zero_cols(self, ids) -> None:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size:
            self.W[:, ids] = 0.0
            self.S[:, ids] = 0.0

    @classmethod
    def from_v2(cls, W: np.ndarray, **kw) -> "TwoBeadAssoc":
        """Inherit a v2 single-bead weight: W = S = W, and NO warm-up bias (bias_scale = 0,
        D = 0), because an inherited weight already IS a long-term memory."""
        W = np.asarray(W, _F32)
        obj = cls(int(W.shape[0]), int(W.shape[1]), **kw)
        obj.W = np.array(W, _F32, copy=True)
        obj.S = np.array(W, _F32, copy=True)
        obj.bias_scale = 0.0
        if obj._D is not None:
            obj._D[:] = 0.0
        return obj

    def weights_hash(self) -> str:
        return _sha(self.W.tobytes() + self.S.tobytes())

    # ------------------------------------------------------------------ autosave
    def state(self) -> dict:
        """COPIES. The child keeps learning while save_atomic pickles; a reference here would
        hand the checkpoint a torn weight."""
        st = {"v": STATE_VERSION, "cls": "TwoBeadAssoc",
              "in_dim": self.in_dim, "out_dim": self.out_dim,
              "W": np.array(self.W, copy=True), "S": np.array(self.S, copy=True),
              "tf": np.array(self.tf, copy=True), "ts": np.array(self.ts, copy=True),
              "gf": np.array(self.gf, copy=True), "gs": np.array(self.gs, copy=True),
              "t": int(self.t), "bias_scale": float(self.bias_scale),
              "seed": int(self.seed), "tau_fast": tuple(self.tau_fast),
              "tau_slow": tuple(self.tau_slow), "neuron_gain": tuple(self.neuron_gain),
              "tau_ltm": float(self.tau_ltm), "light": bool(self.light),
              "relax_every": int(self.relax_every), "eta_gain": float(self.eta_gain),
              "salience": float(self.salience),
              "n_learn": int(self.n_learn), "n_relax": int(self.n_relax),
              "n_consolidate": int(self.n_consolidate), "n_skipped": int(self.n_skipped)}
        # spec 9.9: D is NOT persisted. load() rebuilds it from (t, bias_scale, ts, gs).
        return st

    def load(self, st: dict) -> None:
        """LEARNED + BODY state from the checkpoint; BEHAVIOUR knobs from this run's launch
        line (B1). A resume with a changed TAU_* leaves tf/ts/gf/gs bit-identical -- the
        ranges are BIRTH knobs and the arrays they drew are already on disk."""
        if (int(st.get("in_dim", self.in_dim)) != self.in_dim
                or int(st.get("out_dim", self.out_dim)) != self.out_dim):
            raise ValueError(f"TwoBeadAssoc.load shape mismatch: state "
                             f"{st.get('in_dim')}x{st.get('out_dim')} vs "
                             f"{self.in_dim}x{self.out_dim}")
        self.W = np.array(st["W"], _F32, copy=True)
        self.S = np.array(st["S"], _F32, copy=True)
        self.tf = np.array(st["tf"], _F32, copy=True)
        self.ts = np.array(st["ts"], _F32, copy=True)
        self.gf = np.array(st["gf"], _F32, copy=True)
        self.gs = np.array(st["gs"], _F32, copy=True)
        self.t = int(st["t"])
        self.bias_scale = float(st["bias_scale"])
        # BIRTH knobs recorded for the heartbeat; they do NOT re-draw anything.
        self.seed = int(st.get("seed", self.seed))
        self.tau_fast = tuple(st.get("tau_fast", self.tau_fast))
        self.tau_slow = tuple(st.get("tau_slow", self.tau_slow))
        self.neuron_gain = tuple(st.get("neuron_gain", self.neuron_gain))
        self.tau_ltm = float(st.get("tau_ltm", self.tau_ltm))
        self.n_learn = int(st.get("n_learn", 0))
        self.n_relax = int(st.get("n_relax", 0))
        self.n_consolidate = int(st.get("n_consolidate", 0))
        self.n_skipped = int(st.get("n_skipped", 0))
        # eta_gain is the arousal LEVEL the body was at, not a launch knob: it is restored
        # here and then re-CLIPPED by _apply_knobs to this run's ETA_MIN/ETA_MAX. Missing it
        # was a real bug -- a resumed synapse silently learned at eta*1.0 while the live one
        # was at eta*1.7, and the round-trip test caught it.
        self.eta_gain = float(st.get("eta_gain", 1.0))
        self.salience = min(max(float(st.get("salience", 1.0)), 1.0),
                            max(1.0, float(self.knobs.get("salience_max", 1.0))))
        self._Ff = self._Es = self._D = self._scr = None
        self.relax_every = None                   # force a factor rebuild on the new taus
        self._apply_knobs()                       # full mode: _build_factors -> _rebuild_D()
        if not self.light and self._D is None:
            # spec 9.9: D is never read from a checkpoint (an old state's "D" key is ignored);
            # it is the closed form bias_scale*exp(-t/ts_ij) -- the light-mode path.
            self._D = self._rebuild_D()

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (f"TwoBeadAssoc({self.in_dim}x{self.out_dim}, eta={self.eta}, "
                f"light={self.light}, t={self.t}, gap={self.gap():.3f})")


def selftest() -> None:
    """Cheap smoke test. The real proof is alma_lang/test_synapse2.py."""
    rng = np.random.default_rng(0)
    M = rng.normal(0, 1, (24, 12)).astype(_F32)
    a = TwoBeadAssoc(24, 12, eta=0.5, seed=3)
    X = rng.normal(0, 1, (300, 24)).astype(_F32)
    e = 1.0
    for _ in range(6):
        for x in X:
            e = a.learn(x, x @ M)
    assert e < 0.1, e
    assert a.gap() > 0.2, a.gap()
    a.consolidate(1.0)
    assert a.gap() == 0.0, a.gap()
    a.relax(10 ** 9)
    assert np.array_equal(a.W, a.S)
    assert bool((a.ts > a.tf).all())
    b = TwoBeadAssoc(24, 12, seed=3)
    assert np.array_equal(a.tf, b.tf) and np.array_equal(a.gs, b.gs)
    st = a.state()
    c = TwoBeadAssoc(24, 12, seed=999)
    c.load(st)
    assert np.array_equal(c.W, a.W) and np.array_equal(c.tf, a.tf) and c.t == a.t
    assert "D" not in st and np.allclose(c._D, a._D, rtol=1e-5, atol=1e-7)
    a.set_eta_gain(9.0); a.set_salience(9.0)
    assert a.eta_gain == a.eta_max and a.salience == a.salience_max
    assert abs(a.eta_eff - a.eta * a.eta_max * a.salience_max) < 1e-12
    for v in a.gauges().values():
        assert math.isfinite(v)
    print("synapse2 selftest OK:", a, "| gauges:",
          {k: round(v, 4) for k, v in a.gauges().items()})


if __name__ == "__main__":
    selftest()
