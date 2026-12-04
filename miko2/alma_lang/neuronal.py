"""ALMA-neuronal strand v0.12 -- "search the shape, settle the weights" (FABLE2, 2026-09-19).

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

BIAS DECLARED (no leaderboard law): I believe the verdict-only MUTATION SEARCH carries
XOR by itself (it solved 4/4 in <1 s in the v0.10 diagnosis), that the local
three-factor rule adds little on XOR, and that the local rule earns its place only
where the context space is large (the Kita Aleph hand). The fingerprint below is
built to show exactly that, ingredient by ingredient, not to crown a winner.

PRE-REGISTERED FALSIFIER (T=1 XOR, verdict-only, 1 verdict per episode, 16000 episodes,
8 starts x 3 seeds, start solved = >= 2/3 seeds): v0.12 is WRONG if the full strand
(search + local) solves < 6/8 starts. Ablations search-only / local-only are recorded
as the fingerprint. NOTE: this is the alma-lang XOR harness (tests/test_neuronal_xor.py),
built to the xor-bench semantics (pairs cycle i%4, eval every 200 episodes on all 4
pairs, solved = 3 consecutive 4/4 evals). It is NOT an xor-bench row.

WHAT IT IS
  Genome = (n_hidden, strands[(src, dst, w)], thresholds). Neurons are threshold units
  (binary, one beat per layer: input -> hidden -> output), delays fixed at 1 beat.
  Yigal's law: the genome may add/remove hidden neurons and strands (SIZE and SHAPE are
  his), bounded only by `max_hidden`.
  Learning has exactly two ingredients, both label-free, both read ONLY the scalar
  verdict (Law 6: no label, only consequence):
    (1) SEARCH  (1+1)-ES over the genome: every `window` episodes the candidate's mean
        verdict is compared with the incumbent's; accept if >= (neutral drift allowed).
        Best-ever genome is kept as `last_good`. Mutations: perturb weights (p=0.6),
        add strand (0.15), drop strand (0.1), add hidden neuron (0.1), drop neuron (0.05).
    (2) LOCAL   three-factor eligibility on the incumbent's weights every episode:
        e_ij <- lam*e_ij + pre_i*post_j ; dw_ij = eta * verdict * e_ij (sign form, v0.9).
  ANTI-CHEAT: no torch, no autograd, no target ever read. numpy only.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

try:                                        # Yigal: package tree
    from alma_lang import entropy as _entropy
except ImportError:                         # Eran-zero: flat tree
    import entropy as _entropy

MUT_P = {"weights": 0.60, "add_strand": 0.15, "drop_strand": 0.10, "add_neuron": 0.10, "drop_neuron": 0.05}


@dataclass
class Genome:
    n_in: int
    n_hidden: int
    n_out: int
    strands: list[tuple[int, int, float]] = field(default_factory=list)   # (src, dst, w) global ids
    theta: float = 0.5

    # global ids: inputs [0, n_in), hidden [n_in, n_in+n_hidden), outputs after that
    def hid(self, i: int) -> int:
        return self.n_in + i

    def out(self, i: int) -> int:
        return self.n_in + self.n_hidden + i

    def n_total(self) -> int:
        return self.n_in + self.n_hidden + self.n_out

    def clone(self) -> "Genome":
        return Genome(self.n_in, self.n_hidden, self.n_out, [tuple(s) for s in self.strands], self.theta)

    def size(self) -> dict:
        return {"hidden": self.n_hidden, "strands": len(self.strands)}


def birth_genome(n_in: int, n_out: int, n_hidden: int, rng: np.random.Generator, density: float = 0.8) -> Genome:
    g = Genome(n_in, n_hidden, n_out)
    for i in range(n_in):
        for h in range(n_hidden):
            if rng.random() < density:
                g.strands.append((i, g.hid(h), float(rng.normal(0, 1.0))))
    for h in range(n_hidden):
        for o in range(n_out):
            if rng.random() < density:
                g.strands.append((g.hid(h), g.out(o), float(rng.normal(0, 1.0))))
    for i in range(n_in):                    # direct input->output strands, sparse
        for o in range(n_out):
            if rng.random() < 0.3:
                g.strands.append((i, g.out(o), float(rng.normal(0, 0.5))))
    return g


def forward(g: Genome, x: np.ndarray, stochastic_rng: np.random.Generator | None = None,
            noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Two beats: hidden fires on beat 1 from inputs; outputs fire on beat 2 from
    hidden + direct input strands. Returns (activity[n_total] in {0,1}, out_potential)."""
    act = np.zeros(g.n_total())
    act[: g.n_in] = (np.asarray(x, dtype=np.float64) > 0.5).astype(np.float64)
    pot = np.zeros(g.n_total())
    for s, d, w in g.strands:
        if d < g.n_in + g.n_hidden and s < g.n_in:       # input -> hidden
            pot[d] += act[s] * w
    if stochastic_rng is not None and noise > 0:
        pot[g.n_in: g.n_in + g.n_hidden] += stochastic_rng.normal(0, noise, g.n_hidden)
    act[g.n_in: g.n_in + g.n_hidden] = (pot[g.n_in: g.n_in + g.n_hidden] >= g.theta).astype(np.float64)
    out_pot = np.zeros(g.n_out)
    for s, d, w in g.strands:
        if d >= g.n_in + g.n_hidden:                       # anything -> output
            out_pot[d - g.n_in - g.n_hidden] += act[s] * w
    if stochastic_rng is not None and noise > 0:
        out_pot += stochastic_rng.normal(0, noise, g.n_out)
    act[g.n_in + g.n_hidden:] = (out_pot >= g.theta).astype(np.float64)
    return act, out_pot


def mutate(g: Genome, rng: np.random.Generator, sigma: float = 0.5, max_hidden: int = 64) -> Genome:
    c = g.clone()
    r = rng.random()
    acc = 0.0
    kind = "weights"
    for k, p in MUT_P.items():
        acc += p
        if r < acc:
            kind = k
            break
    if kind == "weights" or not c.strands:
        n = max(1, int(rng.integers(1, max(2, len(c.strands) // 3 + 1))))
        idx = rng.choice(len(c.strands), size=min(n, len(c.strands)), replace=False)
        for i in idx:
            s, d, w = c.strands[i]
            c.strands[i] = (s, d, float(w + rng.normal(0, sigma)))
    elif kind == "add_strand":
        srcs = list(range(c.n_in + c.n_hidden))
        dsts = list(range(c.n_in, c.n_total()))
        s = int(rng.choice(srcs))
        d = int(rng.choice(dsts))
        if d != s and not (s >= c.n_in and d < c.n_in + c.n_hidden):   # no hidden->hidden (2-beat net)
            c.strands.append((s, d, float(rng.normal(0, 1.0))))
    elif kind == "drop_strand":
        i = int(rng.integers(0, len(c.strands)))
        c.strands.pop(i)
    elif kind == "add_neuron" and c.n_hidden < max_hidden:
        # insert a hidden neuron: shift output ids by one
        new_h = c.n_in + c.n_hidden
        shifted = []
        for s, d, w in c.strands:
            s2 = s + 1 if s >= new_h else s
            d2 = d + 1 if d >= new_h else d
            shifted.append((s2, d2, w))
        c.strands = shifted
        c.n_hidden += 1
        for i in range(c.n_in):
            if rng.random() < 0.8:
                c.strands.append((i, new_h, float(rng.normal(0, 1.0))))
        for o in range(c.n_out):
            c.strands.append((new_h, c.out(o), float(rng.normal(0, 1.0))))
    elif kind == "drop_neuron" and c.n_hidden > 1:
        h = int(rng.integers(0, c.n_hidden))
        hid = c.n_in + h
        kept = []
        for s, d, w in c.strands:
            if s == hid or d == hid:
                continue
            s2 = s - 1 if s > hid else s
            d2 = d - 1 if d > hid else d
            kept.append((s2, d2, w))
        c.strands = kept
        c.n_hidden -= 1
    return c


class NeuronalStrand:
    """The ALMA-neuronal strand. act(x) -> output index (argmax of output potential);
    consequence(verdict) learns. State is fully serialisable for the AUTOSAVE law."""

    def __init__(self, n_in: int, n_out: int, seed: int, n_hidden: int = 4,
                 use_search: bool = True, use_local: bool = True, window: int = 8,
                 eta: float = 0.05, lam: float = 0.9, sigma: float = 0.5,
                 max_hidden: int = 64, noise: float = 0.0):
        self.rng = _entropy.get().numpy(int(seed))
        self.n_in, self.n_out = int(n_in), int(n_out)
        self.use_search, self.use_local = bool(use_search), bool(use_local)
        self.window, self.eta, self.lam, self.sigma = int(window), float(eta), float(lam), float(sigma)
        self.max_hidden, self.noise = int(max_hidden), float(noise)
        self.incumbent = birth_genome(self.n_in, self.n_out, int(n_hidden), self.rng)
        self.candidate: Genome | None = None
        self.last_good = self.incumbent.clone()
        self.last_good_score = -np.inf
        self.inc_score: float | None = None          # incumbent's mean verdict over its last window
        self.cand_verdicts: list[float] = []
        self.inc_verdicts: list[float] = []
        self.phase = "incumbent"                     # alternates incumbent-window / candidate-window
        self.elig: dict[tuple[int, int], float] = {}
        self._last_act: np.ndarray | None = None
        self.step = 0
        self.stats = {"accepted": 0, "rejected": 0, "local_writes": 0, "windows": 0,
                      "births": 0, "deaths": 0}

    # ------------------------------------------------------------------ acting
    def _active(self) -> Genome:
        return self.candidate if (self.phase == "candidate" and self.candidate is not None) else self.incumbent

    def act(self, x: np.ndarray) -> int:
        g = self._active()
        act, pot = forward(g, x, self.rng if self.noise > 0 else None, self.noise)
        self._last_act = act
        self._last_pot = pot
        if self.n_out == 1:
            return int(act[-1])
        top = np.flatnonzero(pot == pot.max())
        return int(self.rng.choice(top)) if len(top) > 1 else int(top[0])

    def predict(self, x: np.ndarray) -> int:
        """Deterministic read of the INCUMBENT (for evaluation), no state change."""
        act, pot = forward(self.incumbent, x)
        if self.n_out == 1:
            return int(act[-1])
        return int(np.argmax(pot))

    # ---------------------------------------------------------------- learning
    def consequence(self, verdict: float) -> None:
        """The only teacher: a scalar. +1 pleasure / -1 pain (or any real)."""
        v = float(verdict)
        self.step += 1
        if self.use_local and self._last_act is not None:
            self._local_write(self._active(), self._last_act, v)
        if not self.use_search:
            return
        if self.phase == "incumbent":
            self.inc_verdicts.append(v)
            if len(self.inc_verdicts) >= self.window:
                self.inc_score = float(np.mean(self.inc_verdicts))
                self.inc_verdicts = []
                if self.inc_score > self.last_good_score:
                    self.last_good, self.last_good_score = self.incumbent.clone(), self.inc_score
                self.candidate = mutate(self.incumbent, self.rng, self.sigma, self.max_hidden)
                self.phase = "candidate"
                self.elig = {}
        else:
            self.cand_verdicts.append(v)
            if len(self.cand_verdicts) >= self.window:
                cs = float(np.mean(self.cand_verdicts))
                self.cand_verdicts = []
                self.stats["windows"] += 1
                if self.inc_score is None or cs >= self.inc_score:
                    if self.candidate.n_hidden > self.incumbent.n_hidden:
                        self.stats["births"] += 1
                    elif self.candidate.n_hidden < self.incumbent.n_hidden:
                        self.stats["deaths"] += 1
                    self.incumbent = self.candidate
                    self.inc_score = cs
                    self.stats["accepted"] += 1
                else:
                    self.stats["rejected"] += 1
                self.candidate = None
                self.phase = "incumbent"
                self.elig = {}

    def _local_write(self, g: Genome, act: np.ndarray, v: float) -> None:
        for i, (s, d, w) in enumerate(g.strands):
            key = (s, d)
            e = self.lam * self.elig.get(key, 0.0) + act[s] * (2.0 * act[d] - 1.0)   # pre * signed post
            self.elig[key] = e
            if e != 0.0:
                g.strands[i] = (s, d, float(w + self.eta * np.sign(v) * e))
                self.stats["local_writes"] += 1

    # ------------------------------------------------------------------- state
    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state,
                "incumbent": copy.deepcopy(self.incumbent.__dict__),
                "candidate": None if self.candidate is None else copy.deepcopy(self.candidate.__dict__),
                "last_good": copy.deepcopy(self.last_good.__dict__), "last_good_score": self.last_good_score,
                "inc_score": self.inc_score, "cand_verdicts": list(self.cand_verdicts),
                "inc_verdicts": list(self.inc_verdicts), "phase": self.phase,
                "elig": dict(self.elig), "step": self.step, "stats": dict(self.stats),
                "cfg": {"n_in": self.n_in, "n_out": self.n_out, "use_search": self.use_search,
                        "use_local": self.use_local, "window": self.window, "eta": self.eta,
                        "lam": self.lam, "sigma": self.sigma, "max_hidden": self.max_hidden,
                        "noise": self.noise}}

    @classmethod
    def from_state(cls, st: dict) -> "NeuronalStrand":
        c = st["cfg"]
        obj = cls(c["n_in"], c["n_out"], seed=0, use_search=c["use_search"], use_local=c["use_local"],
                  window=c["window"], eta=c["eta"], lam=c["lam"], sigma=c["sigma"],
                  max_hidden=c["max_hidden"], noise=c["noise"])
        _entropy.restore_bitgen_state(obj.rng, st["rng"])
        obj.incumbent = Genome(**st["incumbent"])
        obj.candidate = None if st["candidate"] is None else Genome(**st["candidate"])
        obj.last_good = Genome(**st["last_good"])
        obj.last_good_score = st["last_good_score"]
        obj.inc_score = st["inc_score"]
        obj.cand_verdicts = list(st["cand_verdicts"])
        obj.inc_verdicts = list(st["inc_verdicts"])
        obj.phase = st["phase"]
        obj.elig = dict(st["elig"])
        obj.step = int(st["step"])
        obj.stats = dict(st["stats"])
        return obj

    def size(self) -> dict:
        return self.incumbent.size()
