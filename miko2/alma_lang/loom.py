"""The loom -- ALMA-LANG V2 interlingua, strand ports, zero-gated bridge, measured gate.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

DECIDED (see ALMA-LANG-V2-SPEC.md):
  * One gist space of dimension D (default 256). Every organ/strand enters it through
    a StrandPort: encode(x) -> Gist, decode(Gist) -> x'. Organs that only have an
    encoder (the ear today) register decode=None and the loom says so; nothing is
    faked.
  * The frozen core: the ear's LEGACY-192 block is carried UNTOUCHED as the first
    192 numbers of the ear gist. core_hash() hashes array BYTES (not a file), so a
    numpy re-save can never trip a false "core broken" (Muse M6 S4).
  * Bridges between strands are cross-attention with a scalar gate alpha born at
    exactly 0.0: at birth a bridge returns its input bit-identical. alpha moves only
    through a MeasuredGate.
  * MeasuredGate: a strand DECIDES only while its measured score on the same judge
    beats the base by >= margin over >= min_n paired evaluations; otherwise it is an
    ADVISOR (logged, never acted on). The numbers are recorded, never hand-set.
numpy only. No torch in this file.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

try:                                        # Yigal: package tree
    from alma_lang import entropy as _entropy
except ImportError:                         # Eran-zero: flat tree
    import entropy as _entropy

DEFAULT_DIM = 256
CORE_DIMS = 192


@dataclass
class Gist:
    v: np.ndarray                 # float64[D]
    organ: str
    meta: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.v.shape[0])


def fixed_projection(in_dim: int, out_dim: int, tag: str) -> np.ndarray:
    """Deterministic orthonormal-ish projection in_dim -> out_dim keyed by `tag`.
    Not learned, not random per run: the same organ always lands in the same place."""
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")
    rng = _entropy.get().numpy(seed)
    m = rng.standard_normal((in_dim, out_dim)) / np.sqrt(out_dim)
    return m


def core_hash(vectors: np.ndarray | list[np.ndarray]) -> str:
    """sha256 of the frozen [0:192) block bytes of one or more ear gists."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return hashlib.sha256(np.ascontiguousarray(arr[:, :CORE_DIMS]).tobytes()).hexdigest()


class StrandPort:
    """An organ's door into the loom. encode is mandatory; decode may be None."""

    def __init__(self, name: str, in_dim: int, dim: int = DEFAULT_DIM,
                 encode: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 decode: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 keep_core: bool = False):
        self.name = name
        self.in_dim = int(in_dim)
        self.dim = int(dim)
        self._encode = encode
        self._decode = decode
        self.keep_core = bool(keep_core)
        self.P = fixed_projection(self.in_dim, self.dim, f"alma-lang-v2/{name}/{in_dim}->{dim}")
        # least-squares pseudo-inverse for the default decode (linear, deterministic)
        self.Pinv = np.linalg.pinv(self.P)

    def encode(self, x: np.ndarray) -> Gist:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        feat = x if self._encode is None else np.asarray(self._encode(x), dtype=np.float64).reshape(-1)
        if feat.shape[0] != self.in_dim:
            raise ValueError(f"{self.name}: feature dim {feat.shape[0]} != {self.in_dim}")
        if self.keep_core:
            if self.in_dim < CORE_DIMS or self.dim < CORE_DIMS:
                raise ValueError(f"{self.name}: keep_core needs >= {CORE_DIMS} dims")
            g = np.zeros(self.dim)
            g[:CORE_DIMS] = feat[:CORE_DIMS]                       # frozen block, verbatim
            rest = feat[CORE_DIMS:] @ self.P[CORE_DIMS:, CORE_DIMS:] if self.in_dim > CORE_DIMS else 0.0
            g[CORE_DIMS:] = rest
        else:
            g = feat @ self.P
        return Gist(g, self.name)

    def can_decode(self) -> bool:
        return self._decode is not None or not self.keep_core

    def decode(self, g: Gist) -> np.ndarray:
        if self._decode is not None:
            return np.asarray(self._decode(g.v), dtype=np.float64)
        if self.keep_core:
            raise NotImplementedError(f"{self.name}: no decoder registered (BLOCKED: needs decode_{self.name})")
        return g.v @ self.Pinv


class Bridge:
    """Zero-gated cross-attention: y = x + tanh(alpha) * softmax(xWq (yWk)^T / sqrt(d)) (yWv).
    alpha == 0.0 at birth -> y is x, bit for bit. Only a MeasuredGate may move alpha."""

    def __init__(self, src: str, dst: str, dim: int = DEFAULT_DIM, heads_dim: int = 32):
        self.src, self.dst, self.dim = src, dst, int(dim)
        tag = f"alma-lang-v2/bridge/{src}->{dst}/{dim}"
        self.Wq = fixed_projection(dim, heads_dim, tag + "/q")
        self.Wk = fixed_projection(dim, heads_dim, tag + "/k")
        self.Wv = fixed_projection(dim, dim, tag + "/v")
        self.alpha = 0.0                     # BORN CLOSED
        self.history: list[dict] = []

    def gain(self) -> float:
        return float(np.tanh(self.alpha))

    def __call__(self, x: np.ndarray, context: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.alpha == 0.0:
            return x                          # exact identity at birth, no arithmetic touches x
        ctx = np.atleast_2d(np.asarray(context, dtype=np.float64))
        q = x @ self.Wq
        k = ctx @ self.Wk
        v = ctx @ self.Wv
        s = (k @ q) / np.sqrt(self.Wq.shape[1])
        s = s - s.max()
        a = np.exp(s)
        a = a / a.sum()
        return x + self.gain() * (a @ v)

    def _set_alpha(self, value: float, by: str) -> None:
        self.history.append({"t": time.time(), "from": self.alpha, "to": float(value), "by": by})
        self.alpha = float(value)


class MeasuredGate:
    """A strand decides only if it BEATS the base on the same judge. Paired scores."""

    def __init__(self, strand: str, base: str = "base", margin: float = 0.0, min_n: int = 20):
        self.strand, self.base = strand, base
        self.margin, self.min_n = float(margin), int(min_n)
        self.pairs: list[tuple[float, float]] = []      # (strand_score, base_score)

    def record(self, strand_score: float, base_score: float) -> None:
        self.pairs.append((float(strand_score), float(base_score)))

    def n(self) -> int:
        return len(self.pairs)

    def means(self) -> tuple[float, float]:
        if not self.pairs:
            return float("nan"), float("nan")
        a = np.asarray(self.pairs)
        return float(a[:, 0].mean()), float(a[:, 1].mean())

    def decides(self) -> bool:
        if len(self.pairs) < self.min_n:
            return False
        s, b = self.means()
        return s > b + self.margin

    def role(self) -> str:
        return "DECIDER" if self.decides() else "ADVISOR"

    def open_bridge(self, bridge: Bridge, alpha: float) -> bool:
        """The only legal way to move a bridge's alpha. Refuses unless the gate decides."""
        if not self.decides():
            return False
        bridge._set_alpha(alpha, by=f"gate:{self.strand}>{self.base} n={self.n()}")
        return True

    def report(self) -> dict:
        s, b = self.means()
        return {"strand": self.strand, "base": self.base, "n": self.n(), "strand_mean": s,
                "base_mean": b, "margin": self.margin, "role": self.role()}


class Loom:
    """Registry of ports, bridges and gates. Thin on purpose: the loom carries, it does
    not learn. Learning lives in the strands."""

    def __init__(self, dim: int = DEFAULT_DIM):
        self.dim = int(dim)
        self.ports: dict[str, StrandPort] = {}
        self.bridges: dict[tuple[str, str], Bridge] = {}
        self.gates: dict[str, MeasuredGate] = {}

    def add_port(self, port: StrandPort) -> StrandPort:
        if port.dim != self.dim:
            raise ValueError(f"port {port.name} dim {port.dim} != loom dim {self.dim}")
        self.ports[port.name] = port
        return port

    def add_bridge(self, src: str, dst: str) -> Bridge:
        b = Bridge(src, dst, self.dim)
        self.bridges[(src, dst)] = b
        return b

    def add_gate(self, strand: str, **kw) -> MeasuredGate:
        g = MeasuredGate(strand, **kw)
        self.gates[strand] = g
        return g

    def encode(self, organ: str, x) -> Gist:
        return self.ports[organ].encode(x)

    def decode(self, organ: str, g: Gist):
        return self.ports[organ].decode(g)

    def status(self) -> dict:
        return {"dim": self.dim,
                "ports": {n: {"in_dim": p.in_dim, "decode": p.can_decode(), "keep_core": p.keep_core}
                          for n, p in self.ports.items()},
                "bridges": {f"{s}->{d}": b.alpha for (s, d), b in self.bridges.items()},
                "gates": {n: g.report() for n, g in self.gates.items()}}

    def status_json(self) -> str:
        return json.dumps(self.status(), ensure_ascii=False, indent=1)
