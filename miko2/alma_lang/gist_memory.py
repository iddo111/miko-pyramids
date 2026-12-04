#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GIST MEMORY -- Gist 3D + logic in every row; STM = activation, LTM = strength.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md section 3.2 AS CORRECTED BY SECTION 8.7.
Where 3.2 and 8.7 disagree, 8.7 is what is implemented here, and the difference is named in
the method's docstring.

WHAT IS BROKEN / NOT PROVEN (said first, law 10):
  * `cluster_ratio()` is a GAUGE ONLY. Nothing in the child reads it, it decides nothing, and
    it has never been validated against any control but the isotropic one it divides by. The
    heartbeat key is `cluster_ratio_gauge_only`.
  * The 3-D map is a FIXED random projection of the gist. It is not learned and carries no
    structure the gist did not already have; it only makes locality cheap to compute.
  * The logic layer's dendrite wiring (`CodeLayer.__init__`) is drawn from
    `alma_lang.entropy.get().numpy(seed)`, which under `ALMA_ENTROPY=hardware` gives a
    DIFFERENT wiring at every birth. That is the 2026-09-21 body bug, in an organ this file
    does not own. GistMemory's own body draws (P_ear, P_gly, P_3d) come from
    `np.random.default_rng` and ARE reproducible. A resume is unaffected (`load()` restores
    `idx`); a re-BIRTH under hardware entropy is not.
  * `observe()` cost is measured and printed by test_gist_memory.py (microseconds per call at
    cap=4096, D=256, n_logic=512, one thread) ON THE PC, not on eran4. If the integrator's
    proof runs under 60 steps/s the first cut is `top_k`/affinity over a 512-row sample
    (8.7's own ruling).
  * The affinity rebuild is O(n^2 * D) and is NOT amortised: it lands whole on one step out
    of every 256 stores. The test prints that cost too.
  * Nothing here has been run inside kita_v3 or against real clips. Everything below was
    measured on synthetic vectors.

WHAT IT DOES
  A row is one episode's gist: the ear's vector and the eye's glyph vector projected into a
  common D-dimensional space (half each, unit-normalised, concatenated / sqrt(2)); door
  episodes have no glyph and carry a zero half. Every row also carries the firing pattern of a
  CodeLayer (logic in every neuron) over the sign bits of its gist, its 3-D coordinate, an
  ACTIVATION (STM, decays in ~TAU_ACT steps) and a STRENGTH (LTM, +1 whenever the row is in
  the top-k of activation, decaying over TAU_STRENGTH steps).

  Forgetting is inside the fence: when the store is full the WEAKEST row is replaced, so what
  is never retrieved is what goes. A newly stored row starts at strength 0.0 (8.7) -- an
  unretrieved novelty is the first thing to be replaced. The memory keeps what it USES.

  Door rows are capped at GIST_DOOR_FRAC of the store: an unlimited unlabelled radio stream
  can never evict the board.

numpy + stdlib only. Every [IDDO] constant comes from kita/constants_v3.py; nothing here has
a personality default of its own.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np

try:                                        # Yigal: package tree
    from alma_lang import entropy as _entropy  # noqa: F401  (symmetry with the other organs)
    from alma_lang.codeneuron import CodeLayer
except ImportError:                         # flat tree
    import entropy as _entropy              # noqa: F401
    from codeneuron import CodeLayer

try:
    from kita.constants_v3 import BEHAVIOUR, BIRTH
except ImportError:                         # kita/ is on sys.path when kita_v2 is imported
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from kita.constants_v3 import BEHAVIOUR, BIRTH

STATE_VERSION = 3

#  NOT personality constants -- numerical floors and gauge smoothing. They are read from
#  constants_v3 if Iddo ever gives them a name there, so there is never a second source of
#  truth for them (Five Laws #1).
_PRUNE_EPS = float(BEHAVIOUR.get("GIST_PRUNE_EPS", 1e-3))       # strength below which a row is prunable
_EMA_A = float(BEHAVIOUR.get("GIST_EMA_A", 1e-3))               # novelty_ema / fam_ema smoothing
_REBUILD_EVERY = int(BEHAVIOUR.get("GIST_REBUILD_EVERY", 256))  # stores between affinity rebuilds
_AFF_K = int(BEHAVIOUR.get("GIST_AFF_K", 8))                    # k-NN of the affinity (8.7)
_GRACE_OBS = int(BEHAVIOUR.get("GIST_GRACE_OBS", BEHAVIOUR["TAU_ACT"]))  # see GistMemory.store
_SIGMA3_FLOOR = 1e-3
_SAMPLE = 512                                                   # rows sampled by the cheap gauges
_POPCOUNT = hasattr(np, "bitwise_count")                        # numpy >= 2.0


def projection(tag: str, in_dim: int, out_dim: int) -> np.ndarray:
    """A fixed, REPRODUCIBLE projection keyed by `tag`.

    NOT `alma_lang.loom.fixed_projection`: that one draws from `entropy.get().numpy(seed)`,
    and under ALMA_ENTROPY=hardware the pool hands a different stream at every birth, so its
    "fixed" projection is different for every child born. That is the body bug of 2026-09-21
    in another shape. Body is drawn from `np.random.default_rng` with an explicit seed, always.
    """
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((in_dim, out_dim)) / math.sqrt(out_dim)).astype(np.float32)


def _sha_arrays(*arrs: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(a, dtype=np.float32)
        h.update(str(a.shape).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-9 else np.zeros_like(v, np.float32)


def _nn_dists(xyz: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance of every point in a [m,3] cloud (m <= ~512; O(m^2))."""
    m = xyz.shape[0]
    if m < 2:
        return np.zeros(0, np.float64)
    d2 = ((xyz[:, None, :].astype(np.float64) - xyz[None, :, :].astype(np.float64)) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    return np.sqrt(d2.min(1))


class GistMemory:
    """Episodic gist store with STM activation, LTM strength, 3-D locality and logic bits.

    Knob classes (spec 8.2):
      BIRTH      `D`, `cap`, `n_logic`, `seed`, `ear_dim`, `glyph_dim`, `innate_frac` --
                 read only when there is no checkpoint; `load()` REFUSES a checkpoint whose
                 shapes or projections differ, it never silently reshapes.
      BEHAVIOUR  `tau_act`, `tau_strength`, `store_thr`, `logic_w`, `spread_w`, `top_k`,
                 `door_frac`, `prune_eps` -- held in `self.knobs` and re-applied by
                 `_apply_knobs()` after every `load()` (the B1 pattern: the launch line wins
                 over the checkpoint).
      `sigma3` is STATE, not a knob: `sigma3_init` decides its value at birth only and is
      deliberately NOT re-applied after a load; re-applying it would throw away the child's
      own measured scale of his 3-D map.
    """

    def __init__(self, ear_dim: int, glyph_dim: int,
                 D: int = int(BIRTH["GIST_D"]),                      # [IDDO] BIRTH.GIST_D
                 cap: int = int(BIRTH["GIST_CAP"]),                  # [IDDO] BIRTH.GIST_CAP
                 seed: int = int(BIRTH["GIST_SEED"]),                # [IDDO] BIRTH.GIST_SEED
                 n_logic: int = int(BIRTH["GIST_N_LOGIC"]),          # [IDDO] BIRTH.GIST_N_LOGIC
                 tau_act: float = float(BEHAVIOUR["TAU_ACT"]),       # [IDDO] BEHAVIOUR.TAU_ACT
                 tau_strength: float = float(BEHAVIOUR["TAU_STRENGTH"]),  # [IDDO] TAU_STRENGTH
                 store_thr: float = float(BEHAVIOUR["STORE_THR"]),   # [IDDO] BEHAVIOUR.STORE_THR
                 sigma3_init: float = float(BEHAVIOUR["SIGMA3_INIT"]),  # [IDDO] SIGMA3_INIT
                 logic_w: float = float(BEHAVIOUR["LOGIC_W"]),       # [IDDO] BEHAVIOUR.LOGIC_W
                 spread_w: float = float(BEHAVIOUR["SPREAD_W"]),     # [IDDO] BEHAVIOUR.SPREAD_W
                 top_k: int = int(BEHAVIOUR["TOP_K"]),               # [IDDO] BEHAVIOUR.TOP_K
                 door_frac: float = float(BEHAVIOUR["GIST_DOOR_FRAC"]),  # [IDDO] GIST_DOOR_FRAC
                 prune_eps: float = _PRUNE_EPS,
                 grace_obs: int = _GRACE_OBS,
                 innate_frac: float = 0.25):
        if D % 2:
            raise ValueError("GIST_D must be even (two halves): got %d" % D)
        self.ear_dim, self.glyph_dim = int(ear_dim), int(glyph_dim)
        self.D, self.cap, self.n_logic, self.seed = int(D), int(cap), int(n_logic), int(seed)

        # ------------------------------------------------------------ body (reproducible)
        h = self.D // 2
        self._tags = (
            "yigal.gist.ear|%d|%d|%d" % (self.seed, self.ear_dim, h),
            "yigal.gist.glyph|%d|%d|%d" % (self.seed, self.glyph_dim, h),
            "yigal.gist3d|%d|%d|3" % (self.seed, self.D),
        )
        self.P_ear = projection(self._tags[0], self.ear_dim, h)
        self.P_gly = projection(self._tags[1], self.glyph_dim, h)
        self.P_3d = projection(self._tags[2], self.D, 3)
        self.proj_sha = _sha_arrays(self.P_ear, self.P_gly, self.P_3d)

        # ------------------------------------------------------------ the store
        self.rows = np.zeros((self.cap, self.D), np.float32)
        self.n_rows = 0
        self.kind = np.zeros(self.cap, np.uint8)             # 0 board, 1 door
        self.keys: list[str] = [""] * self.cap               # clip key, for sleep replay
        self.tids: list[str] = [""] * self.cap               # tile id (world bookkeeping only)
        self.ks = np.full(self.cap, -1, np.int32)            # proto index, -1 for the door
        self.born_obs = np.zeros(self.cap, np.int64)         # `retrievals` when the row landed
        self.act = np.zeros(self.cap, np.float32)            # STM
        self.strength = np.zeros(self.cap, np.float32)       # LTM
        self.xyz = np.zeros((self.cap, 3), np.float32)
        self._xyz_sq = np.zeros(self.cap, np.float32)        # |xyz|^2, kept so observe() never
        #                                                      materialises a [cap,3] temporary
        self.logic = CodeLayer(n_in=self.D, n=self.n_logic, seed=self.seed,
                               innate_frac=innate_frac)
        self.logic_bits = np.zeros((self.cap, self.n_logic), np.uint8)

        # ------------------------------------------------------------ adaptive state
        self.sigma3 = float(sigma3_init)
        self.stores = 0
        self.replaced = 0
        self.prunes = 0
        self.retrievals = 0
        self.logic_written = 0
        self.novelty_ema = float("nan")
        self.fam_ema = float("nan")
        self._since_rebuild = 0
        self.last_rebuild_s = 0.0                            # cost of the last affinity rebuild
        self._cr_cache = float("nan")                        # cluster_ratio is 40 ms: cached
        self._cr_at = -1

        # ------------------------------------------------------------ derived / scratch
        self._nbr_idx: np.ndarray | None = None              # [m, k] int32
        self._nbr_w: np.ndarray | None = None                # [m, k] float32, rows sum to 1
        self._nbr_rowsum: np.ndarray | None = None           # [m] 1.0 if the row has any edge
        self._aff_n = 0
        self._nbytes = (self.n_logic + 7) // 8               # meaningful packed bytes per row
        self._alloc_packed()
        self._act_prev = np.zeros(self.cap, np.float32)

        self.knobs = dict(tau_act=float(tau_act), tau_strength=float(tau_strength),
                          store_thr=float(store_thr), logic_w=float(logic_w),
                          spread_w=float(spread_w), top_k=int(top_k),
                          door_frac=float(door_frac), prune_eps=float(prune_eps),
                          grace_obs=int(grace_obs))
        self._apply_knobs()

    def _alloc_packed(self) -> None:
        """The logic bits, packed, padded to whole 64-bit words.

        `observe()` compares 512 bits per row against the query. MEASURED on the PC at
        cap=4096, n_logic=512: `logic_bits[:n] != bq` costs 4.9 ms, `np.bitwise_count` over
        uint8 costs 4.9 ms, a +-1 float32 matmul costs 1.6 ms, and `np.bitwise_count` over the
        uint64 VIEW of the same bytes costs 0.70 ms. The uint64 view is what is used; the
        padding bits are zero on both sides and so never enter the Hamming distance.
        """
        words = (self.n_logic + 63) // 64
        self._packed = np.zeros((self.cap, words * 8), np.uint8)   # byte view (what is written)
        self._p64 = self._packed.view(np.uint64)                   # word view (what is read)
        self._qbuf = np.zeros(words * 8, np.uint8)                 # the query's packed bits

    # ------------------------------------------------------------ knobs (B1 pattern)
    def _apply_knobs(self) -> None:
        """Re-apply the BEHAVIOUR knobs. Called at birth AND after every `load()`."""
        k = self.knobs
        self.tau_act = float(k["tau_act"])
        self.tau_strength = float(k["tau_strength"])
        self.store_thr = float(k["store_thr"])
        self.logic_w = float(k["logic_w"])
        self.spread_w = float(k["spread_w"])
        self.top_k = int(k["top_k"])
        self.door_frac = float(k["door_frac"])
        self.prune_eps = float(k["prune_eps"])
        self.grace_obs = int(k.get("grace_obs", _GRACE_OBS))
        self.cap_door = int(self.cap * self.door_frac)

    # ------------------------------------------------------------ encoding
    def gist(self, ear_vec, glyph_vec=None) -> np.ndarray:
        """(ear, glyph) -> a D-vector: unit-norm halves, concatenated / sqrt(2).

        `glyph_vec is None` (a door episode) leaves the glyph half at zero, so a door gist has
        norm 1/sqrt(2). Everything downstream compares by COSINE and stores the unit-normalised
        row, so the shorter norm costs nothing; it is kept because spec 3.2 says so and because
        `|g|` is then a one-line test of whether an episode had an eye.
        """
        e = np.asarray(ear_vec, np.float32).reshape(-1)
        if e.shape[0] != self.ear_dim:
            raise ValueError("ear_vec is %d wide, this memory was born %d"
                             % (e.shape[0], self.ear_dim))
        out = np.zeros(self.D, np.float32)
        h = self.D // 2
        out[:h] = _unit(e @ self.P_ear)
        if glyph_vec is not None:
            gl = np.asarray(glyph_vec, np.float32).reshape(-1)
            if gl.shape[0] != self.glyph_dim:
                raise ValueError("glyph_vec is %d wide, this memory was born %d"
                                 % (gl.shape[0], self.glyph_dim))
            out[h:] = _unit(gl @ self.P_gly)
        out /= math.sqrt(2.0)
        return out

    def _bits(self, gn: np.ndarray) -> np.ndarray:
        """The logic layer's firing over the sign bits of a unit gist -> uint8 {0,1}[n_logic]."""
        return self.logic.fire(gn > 0).astype(np.uint8)

    # ------------------------------------------------------------ reading
    def familiarity(self, g) -> float:
        """max cosine over stored rows, clipped to [0,1] (0 when empty).

        Clipped because `novelty = 1 - fam` is consumed by LPBook as a number in [0,1]
        (spec 8.3 item 7); an unclipped negative cosine would pay novelty > 1.
        """
        if self.n_rows == 0:
            return 0.0
        gn = _unit(np.asarray(g, np.float32).reshape(-1))
        return float(np.clip((self.rows[:self.n_rows] @ gn).max(), 0.0, 1.0))

    def recall(self, k: int = 8) -> np.ndarray:
        """The top-k rows by ACTIVATION (STM), [k, D], most active first."""
        n = self.n_rows
        if n == 0:
            return np.zeros((0, self.D), np.float32)
        k = int(min(k, n))
        ids = np.argpartition(self.act[:n], -k)[-k:]
        ids = ids[np.argsort(-self.act[ids])]
        return self.rows[ids].copy()

    def sample_by_strength(self, rng) -> int | None:
        """A row index drawn with probability proportional to STRENGTH, or None.

        Rows with strength 0 are excluded (8.5's sleep replay: a memory that was never
        retrieved is not replayed). `rng` is a LIFE draw -- the caller passes
        `alma_lang.entropy.get().numpy(seed)`. Only `rng.random()` is used, so a
        HardwareGenerator works here unchanged.
        """
        n = self.n_rows
        if n == 0:
            return None
        s = self.strength[:n]
        tot = float(s.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            return None
        u = float(rng.random()) * tot
        c = np.cumsum(s, dtype=np.float64)
        return int(min(int(np.searchsorted(c, u, side="right")), n - 1))

    # ------------------------------------------------------------ writing
    def _door_n(self) -> int:
        return int(np.count_nonzero(self.kind[:self.n_rows])) if self.n_rows else 0

    def _victim(self, cand: np.ndarray | None) -> int:
        """Which of `cand` (row indices) is replaced: the weakest MATURE row.

        A row stored less than `grace_obs` observes ago is young and is skipped -- its strength
        says 'newborn', not 'unused', because strength is a cumulative retrieval count and a
        newborn has had no time to count. This is the 2026-09-21 CodeLayer grace period, for
        the same reason and with the same fallback: if every candidate is young the OLDEST
        young one goes, so the pool can never run empty. Ties in strength go to the older row.
        """
        if cand is None:                                # the whole store: skip the arange
            cand = np.arange(self.n_rows)
        age = self.retrievals - self.born_obs[cand]
        mature = cand[age >= self.grace_obs]
        pool = mature if mature.size else cand[np.argsort(-age)][: max(1, cand.size // 2)]
        st = self.strength[pool]
        tied = pool[st == st.min()]                 # cheaper than lexsort (68 us vs 1.7 ms
        #                                             at cap 4096, and this runs on every store)
        return int(tied[int(np.argmin(self.born_obs[tied]))])

    def store(self, g, kind: int = 0, key: str = "", tid: str = "", k: int = -1,
              bits: np.ndarray | None = None) -> int:
        """Write one episode. Returns the row index it landed in, or -1 if it was refused.

        8.7: `strength = 0.0` at the birth of a row -- an unretrieved novelty is the first row
        to be replaced.
        DOOR SHARE CAP: when door rows are at `int(cap*GIST_DOOR_FRAC)` a door store replaces
        the weakest DOOR row only, so the unlimited radio can never evict the board. With
        `GIST_DOOR_FRAC = 0` the door may not store at all and `store()` returns -1.

        SECOND DEPARTURE FROM 8.7, AND WHY (measured): 8.7 says `act[j] = 1.0` at a store.
        Activation is NOT normalised -- with TAU_ACT=200 and a positive `relu(a)` arriving
        every step, a row that has been in the store a while sits at a steady state of roughly
        200 x mean(relu(a)) (~40 in the selftest), so a newborn at 1.0 is nowhere near the
        top-k, never earns strength, and is `argmin(strength)` again at the very next store.
        MEASURED with the literal rule: cap=32, 200 door episodes stored -> ONE door row; the
        store froze on the first `cap` episodes it ever saw and every later episode went into
        the same revolving slot (`replaced` climbed, `n_rows` and the contents did not change).
        This is the same shape as the 2026-09-21 CodeLayer scar ("a zeroed neuron is still
        bottom-1% long after 10,000 presses"), and it is repaired the same way -- by giving the
        newborn a fair start rather than a protected one:
            `act[j] = max(1.0, max(act over stored rows))`
        The episode he has just lived IS the most active thing in his short-term memory, so it
        is in the top-k on the next step, earns strength while it keeps being retrieved, and is
        replaced when it stops. `strength[j] = 0.0` is untouched, and an empty store still
        starts at exactly 1.0.

        THIRD DEPARTURE FROM 8.7, AND WHY (measured): 8.7's victim is `argmin(strength)`.
        `strength` is a cumulative retrieval COUNT whose only decay is `decay_strength`, which
        8.5 calls ONCE PER SLEEP with n=1 against TAU_STRENGTH=2e6 -- a factor of 0.9999995,
        i.e. no decay at all over a 12M-step life. A cumulative count is monotone in AGE, so
        the newest row is ALWAYS the weakest and always the victim: measured after the act fix
        above, cap=32, 300 door episodes still produced exactly ONE door row, because each new
        door episode was the weakest row and was overwritten by the next one. One slot in the
        whole store ever turned over. The repair is the grace period of `_victim()` (the same
        one CodeLayer needed on 2026-09-21, for the same reason): with `grace_obs = TAU_ACT`
        the same 300 door episodes fill all 8 door slots and the store turns over. A newborn
        that is genuinely not retrieved during its grace leaves it with strength near 0 and is
        the next victim -- which is what 8.7 asks for, and could not happen without this.
        """
        gn = _unit(np.asarray(g, np.float32).reshape(-1))
        kind = int(kind)
        if kind == 1 and self._door_n() >= self.cap_door:
            door_ids = np.flatnonzero(self.kind[:self.n_rows] == 1)
            if door_ids.size == 0:                      # cap_door == 0: the door may not store
                return -1
            j = self._victim(door_ids)
            self.replaced += 1
        elif self.n_rows < self.cap:
            j = self.n_rows
            self.n_rows += 1
        else:
            j = self._victim(None)
            self.replaced += 1
        self.rows[j] = gn
        self.xyz[j] = gn @ self.P_3d
        self._xyz_sq[j] = float((self.xyz[j] * self.xyz[j]).sum())
        self.logic_bits[j] = self._bits(gn) if bits is None else bits
        self._packed[j] = 0
        self._packed[j, :self._nbytes] = np.packbits(self.logic_bits[j])
        self.kind[j] = kind
        self.keys[j] = str(key)
        self.tids[j] = str(tid)
        self.ks[j] = int(k)
        self.act[j] = max(1.0, float(self.act[:self.n_rows].max())) if self.n_rows else 1.0
        self.strength[j] = 0.0
        self.born_obs[j] = self.retrievals
        self.stores += 1
        self._since_rebuild += 1
        if self._since_rebuild >= _REBUILD_EVERY or self.n_rows >= 2 * max(1, self._aff_n):
            self._nbr_idx = None                        # lazy: rebuilt at the next observe()
        return j

    def observe(self, g, kind: int = 0, key: str = "", tid: str = "", k: int = -1) -> dict:
        """ONE step of the memory. Returns {novelty, fam, stored, top_act, n_rows}.

        8.7, literally:
          sim_i   = cos(g, row_i)
          agree_i = fraction of logic bits equal between fire(g>0) and row i
          a_i     = sim_i * exp(-|xyz_i - xyz(g)|^2 / (2*sigma3^2)) + LOGIC_W*(2*agree_i - 1)
          act     = act*(1 - 1/TAU_ACT) + relu(a) + SPREAD_W * (Aff @ act)      <- ONE hop
          top_k rows by act get strength += 1 ; retrievals += 1
          novelty = 1 - max(sim) ; store if novelty > STORE_THR

        `Aff @ act` reads the act of the PREVIOUS step -- the right-hand side of 8.7's formula
        is the old act throughout, and that is what makes it a propagation hop rather than a
        second read of this step's own input. `Aff` is the k-NN (k=8) row-normalised affinity
        over stored rows, rebuilt lazily every 256 stores AND whenever the store has doubled
        since the last build, so a young memory is not spreading through a one-row graph.

        ONE DEPARTURE FROM 8.7, AND WHY (measured, not preferred): written literally, the hop
        is `act = act*(1-1/TAU_ACT) + relu(a) + SPREAD_W*(Aff@act)`. `Aff` is ROW-NORMALISED,
        so every row receives SPREAD_W times a weighted MEAN of its neighbours' activation --
        which in a roughly homogeneous store is SPREAD_W times its own. The per-step gain is
        then (1 - 1/200) + 0.25 = 1.245 and the activation diverges: measured here, `act_max`
        reached `inf` within ~600 observes at TAU_ACT=200, SPREAD_W=0.25, and `gauges()`
        refused. A hop that "moves activation to neighbours" must CONSERVE it, so the term
        implemented is the diffusion form
            `+ SPREAD_W * (Aff@act - rowsum*act)`
        (`rowsum` is 1 for a row with at least one positive-cosine neighbour, else 0, so a row
        with no edges neither gives nor gets). The matrix is then non-negative with every row
        summing to (1 - 1/TAU_ACT) < 1, so its infinity norm is below 1 and the activation is
        bounded for every SPREAD_W <= 1 - 1/TAU_ACT, whatever the graph looks like. With
        SPREAD_W = 0 the two forms are identical.

        This is a BOUNDED diffusion, not a conservative one, and the difference is real: the
        k-NN graph is DIRECTED and row-normalised, so a hub that is many rows' nearest
        neighbour is read by all of them while paying only once. MEASURED in the worst case the
        test could build (one hub row holding all 10.0 of the activation): the total rose by
        17% in one hop. Making it exactly conservative would mean subtracting the COLUMN sum,
        which is unbounded for a hub and can drive a row's own coefficient negative -- a worse
        failure than a 17% overshoot that cannot compound past the bound above.

        Cost note (8.7): the logic-agreement term is the expensive half. It is computed on
        packed bits with `np.bitwise_count` (numpy >= 2.0) -- 64 bytes per row instead of 512
        -- with a plain `!=` comparison as the fallback on older numpy.
        """
        gn = _unit(np.asarray(g, np.float32).reshape(-1))
        n = self.n_rows
        if n == 0:
            fam, novelty = 0.0, 1.0
            stored = 0
            if novelty > self.store_thr:
                stored = 1 if self.store(gn, kind, key, tid, k) >= 0 else 0
            self._ema(novelty, fam)
            return {"novelty": novelty, "fam": fam, "stored": stored,
                    "top_act": float(self.act[:self.n_rows].max()) if self.n_rows else 0.0,
                    "n_rows": self.n_rows}

        if self._nbr_idx is None and self.spread_w:
            self._rebuild_affinity_timed()

        sim = self.rows[:n] @ gn                                    # rows are unit norm
        q3 = gn @ self.P_3d
        d2 = self._xyz_sq[:n] - 2.0 * (self.xyz[:n] @ q3) + float(q3 @ q3)
        np.maximum(d2, 0.0, out=d2)                                 # float32 cancellation
        a = sim * np.exp(-d2 / (2.0 * self.sigma3 * self.sigma3))
        if self.logic_w:
            bq = self._bits(gn)
            if _POPCOUNT:
                self._qbuf[:] = 0
                self._qbuf[:self._nbytes] = np.packbits(bq)
                neq = np.bitwise_count(self._p64[:n] ^ self._qbuf.view(np.uint64))                     .sum(1, dtype=np.int32)
            else:                                                   # numpy < 2.0 fallback
                neq = np.count_nonzero(self.logic_bits[:n] != bq, axis=1)
            agree = 1.0 - neq.astype(np.float32) / float(self.n_logic)
            a += self.logic_w * (2.0 * agree - 1.0)
        np.maximum(a, 0.0, out=a)

        self._act_prev[:n] = self.act[:n]
        self.act[:n] *= (1.0 - 1.0 / self.tau_act)
        self.act[:n] += a
        if self.spread_w and self._nbr_idx is not None and self._aff_n > 0:
            m = min(self._aff_n, n)
            inflow = (self._nbr_w[:m] * self._act_prev[self._nbr_idx[:m]]).sum(1)
            self.act[:m] += self.spread_w * (inflow
                                             - self._nbr_rowsum[:m] * self._act_prev[:m])

        kk = int(min(self.top_k, n))
        top = np.argpartition(self.act[:n], -kk)[-kk:] if kk < n else np.arange(n)
        self.strength[top] += 1.0
        self.retrievals += 1

        fam = float(np.clip(sim.max(), 0.0, 1.0))
        novelty = 1.0 - fam
        stored = 0
        if novelty > self.store_thr:
            #  `bq` is this query's logic firing, already computed above: handing it to
            #  store() saves a second CodeLayer.fire (~0.2 ms at n_logic=512).
            stored = 1 if self.store(gn, kind, key, tid, k,
                                     bits=bq if self.logic_w else None) >= 0 else 0
        self._ema(novelty, fam)
        return {"novelty": novelty, "fam": fam, "stored": stored,
                "top_act": float(self.act[:self.n_rows].max()), "n_rows": self.n_rows}

    def _ema(self, novelty: float, fam: float) -> None:
        self.novelty_ema = novelty if not np.isfinite(self.novelty_ema) \
            else self.novelty_ema + _EMA_A * (novelty - self.novelty_ema)
        self.fam_ema = fam if not np.isfinite(self.fam_ema) \
            else self.fam_ema + _EMA_A * (fam - self.fam_ema)

    # ------------------------------------------------------------ forgetting
    def decay_strength(self, n_steps: float) -> None:
        """LTM decay: `strength *= exp(-n/TAU_STRENGTH)` over the stored rows."""
        if self.n_rows and n_steps > 0 and np.isfinite(self.tau_strength) \
                and self.tau_strength > 0:
            self.strength[:self.n_rows] *= math.exp(-float(n_steps) / self.tau_strength)

    def prune(self) -> int:
        """Drop rows with strength < prune_eps, but ONLY when the store is full (3.2).

        Returns how many rows went. Surviving rows are compacted down, so a row index is NOT
        stable across a prune -- nothing outside this class holds one.
        """
        n = self.n_rows
        if n < self.cap:
            return 0
        keep = np.flatnonzero(self.strength[:n] >= self.prune_eps)
        gone = n - keep.size
        if gone == 0:
            return 0
        m = int(keep.size)
        self.rows[:m] = self.rows[keep]
        self.xyz[:m] = self.xyz[keep]
        self._xyz_sq[:m] = self._xyz_sq[keep]
        self.act[:m] = self.act[keep]
        self.strength[:m] = self.strength[keep]
        self.kind[:m] = self.kind[keep]
        self.ks[:m] = self.ks[keep]
        self.born_obs[:m] = self.born_obs[keep]
        self.logic_bits[:m] = self.logic_bits[keep]
        self._packed[:m] = self._packed[keep]
        kl = [self.keys[i] for i in keep]
        tl = [self.tids[i] for i in keep]
        self.keys[:m], self.tids[:m] = kl, tl
        self.rows[m:] = 0.0
        self._xyz_sq[m:] = 0.0
        self.act[m:] = 0.0
        self.strength[m:] = 0.0
        self.kind[m:] = 0
        self.ks[m:] = -1
        self.born_obs[m:] = 0
        self.logic_bits[m:] = 0
        self._packed[m:] = 0
        for i in range(m, self.cap):
            self.keys[i] = ""
            self.tids[i] = ""
        self.n_rows = m
        self.prunes += 1
        self._nbr_idx = None
        return int(gone)

    # ------------------------------------------------------------ 3-D structure
    def _rebuild_affinity_timed(self) -> None:
        t0 = time.perf_counter()
        self.rebuild_affinity()
        self.last_rebuild_s = time.perf_counter() - t0

    def rebuild_affinity(self) -> None:
        """Rebuild the k-NN affinity over stored rows AND re-measure `sigma3`.

        O(n^2 * D), in blocks of 512 rows so the temporary never exceeds ~8 MB at cap 4096.
        MEASURED at cap 4096 on the PC, one thread: 0.36-0.67 s. That is a HALF-SECOND STALL on
        the single step that triggers it (~one step in 256 stores), not an amortised cost, and
        it will show in the step-rate trace as a hiccup. 8.7's own first cut if the proof runs
        under 60 steps/s is to build the affinity over a 512-row sample instead; `last_rebuild_s`
        is in `gauges()` so the integrator can see it happen rather than guess.
        Stored sparsely as (`_nbr_idx`, `_nbr_w`) of shape [n, k]: `Aff @ act` is then a gather
        and a weighted sum, not a 4096x4096 matmul. A negative cosine is not an edge (weight 0),
        and a row whose every neighbour is negative simply does not spread.
        """
        n = self.n_rows
        self._since_rebuild = 0
        if n < 2:
            self._nbr_idx, self._nbr_w, self._nbr_rowsum, self._aff_n = None, None, None, 0
            return
        k = int(min(_AFF_K, n - 1))
        idx = np.zeros((n, k), np.intp)          # intp: an int32 index array is converted to
        #                                          intp on every gather (476 us vs 826 us)
        w = np.zeros((n, k), np.float32)
        R = self.rows[:n]
        for s in range(0, n, 512):
            e = min(s + 512, n)
            sim = R[s:e] @ R.T
            sim[np.arange(e - s), np.arange(s, e)] = -np.inf     # never your own neighbour
            part = np.argpartition(sim, -k, axis=1)[:, -k:]
            vals = np.take_along_axis(sim, part, axis=1)
            order = np.argsort(-vals, axis=1)
            idx[s:e] = np.take_along_axis(part, order, axis=1)
            v = np.maximum(np.take_along_axis(vals, order, axis=1), 0.0)
            tot = v.sum(1, keepdims=True)
            w[s:e] = np.where(tot > 1e-12, v / np.maximum(tot, 1e-12), 0.0)
        self._nbr_idx, self._nbr_w, self._aff_n = idx, w.astype(np.float32), n
        self._nbr_rowsum = (self._nbr_w.sum(1) > 1e-6).astype(np.float32)
        ids = np.arange(n) if n <= _SAMPLE else np.linspace(0, n - 1, _SAMPLE).astype(int)
        d = _nn_dists(self.xyz[ids])
        if d.size and np.isfinite(d).all():
            self.sigma3 = float(max(float(np.median(d)), _SIGMA3_FLOOR))

    def cluster_ratio(self) -> float:
        """GAUGE ONLY -- nothing in the child reads this and it decides nothing.

        Mean nearest-neighbour 3-D distance of (up to 512 sampled) stored rows, divided by the
        same statistic for the same number of RANDOM unit gists pushed through the same P_3d
        (8.7's control, kept). The baseline draw is seeded (body-like), so the gauge does not
        flicker between two calls on the same store.

        ITS NEUTRAL POINT IS NOT 1. MEASURED on i.i.d. gaussian ear/glyph input, 512 stored
        rows, three seeds: 0.86, 0.89, 0.86 -- unstructured input reads ~0.87, not 1.00. The
        reason is that `P_ear`/`P_gly` are random, not orthonormal, so the real rows are drawn
        from an anisotropic cloud while the control's unit gists are isotropic, and anisotropy
        alone shortens nearest-neighbour distances. The same run with four loose input clusters
        reads 0.69, 0.69, 0.64. So the gauge SEPARATES structure from no structure (0.64-0.70
        vs 0.86-0.89) but the number itself must be read against ~0.87, never against 1.
        A covariance-matched control was tried instead and separates WORSE (0.86-0.96 clustered
        vs 0.96-1.01 random) because it absorbs the between-cluster spread it is meant to see;
        8.7's control is kept for that reason, with its neutral point stated here.

        GAUGE ONLY. Heartbeat key: `cluster_ratio_gauge_only`.
        """
        n = self.n_rows
        if n < 4:
            return float("nan")
        m = int(min(n, _SAMPLE))
        ids = np.arange(n) if n <= _SAMPLE else np.linspace(0, n - 1, m).astype(int)
        real = _nn_dists(self.xyz[ids])
        rng = np.random.default_rng((self.seed ^ 0xC10D5) & 0xFFFFFFFF)
        G = rng.standard_normal((m, self.D)).astype(np.float32)
        G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
        base = _nn_dists(G @ self.P_3d)
        if not real.size or not base.size:
            return float("nan")
        b = float(base.mean())
        if not np.isfinite(b) or b <= 0:
            return float("nan")
        return float(real.mean() / b)

    # ------------------------------------------------------------ the logic layer
    def logic_usefulness(self) -> np.ndarray:
        """Per logic neuron: the VARIANCE of its bit over the stored rows, [n_logic].

        A neuron whose bit is the same for every episode he has ever stored tells him nothing
        about which episode this is -- it scores 0 and is first to be rewritten. Use decides,
        measured on his own memory, not on an exam.
        """
        if self.n_rows == 0:
            return np.zeros(self.n_logic, np.float32)
        return self.logic_bits[:self.n_rows].astype(np.float32).var(axis=0)

    def rewrite_logic(self, frac: float, log_path, tick: int = 0, grace=None) -> np.ndarray:
        """Self-edit of the logic layer; returns the rewritten ids.

        8.7: the rewritten COLUMNS are recomputed for every stored row afterwards, so
        `logic_bits` never describes programs the layer no longer holds (the test asserts
        `logic_bits == logic.fire(rows>0)` after the call). Undo is
        `CodeLayer.undo(log, 1, who="yigal/gist")` followed by `refresh_logic_bits()` -- the
        caller does that, because only the caller knows the paired-counterfactual verdict (8.8).
        """
        ids = self.logic.rewrite(self.logic_usefulness(), frac, log_path, tick,
                                 who="yigal/gist", grace=grace)
        self.refresh_logic_bits(ids)
        self.logic_written += int(np.asarray(ids).size)
        return ids

    def refresh_logic_bits(self, ids=None) -> None:
        """Recompute stored logic bits (all columns, or only `ids`). Call after an undo too."""
        n = self.n_rows
        if n == 0:
            return
        ids_arr = None if ids is None else np.asarray(ids, np.int64).reshape(-1)
        if ids_arr is not None and ids_arr.size == 0:
            return
        fired = self.logic.fire(self.rows[:n] > 0).astype(np.uint8)
        if ids_arr is None:
            self.logic_bits[:n] = fired
        else:
            self.logic_bits[:n, ids_arr] = fired[:, ids_arr]
        self._packed[:n] = 0
        self._packed[:n, :self._nbytes] = np.packbits(self.logic_bits[:n], axis=1)

    # ------------------------------------------------------------ gauges
    def gauges(self) -> dict:
        n = self.n_rows
        g = {
            "n_rows": float(n),
            "door_rows": float(self._door_n()),
            "stores": float(self.stores),
            "replaced": float(self.replaced),
            "prunes": float(self.prunes),
            "retrievals": float(self.retrievals),
            "novelty_ema": float(self.novelty_ema) if np.isfinite(self.novelty_ema) else 0.0,
            "fam_ema": float(self.fam_ema) if np.isfinite(self.fam_ema) else 0.0,
            "act_max": float(self.act[:n].max()) if n else 0.0,
            "strength_median": float(np.median(self.strength[:n])) if n else 0.0,
            "sigma3": float(self.sigma3),
            "logic_written": float(self.logic_written),
        }
        #  cluster_ratio costs ~40 ms at 512 sampled rows (MEASURED). It is a slow gauge of a
        #  slow thing, so it is recomputed only when the store has moved by 256 stores.
        if self._cr_at < 0 or self.stores - self._cr_at >= _REBUILD_EVERY:
            self._cr_cache = self.cluster_ratio()
            self._cr_at = self.stores
        cr = self._cr_cache
        g["cluster_ratio_gauge_only"] = float(cr) if np.isfinite(cr) else 0.0
        g["aff_rebuild_s"] = float(self.last_rebuild_s)
        for k, v in g.items():
            if not np.isfinite(v):
                raise ValueError("gist gauge %s is not finite: %r" % (k, v))
        return g

    # ------------------------------------------------------------ persistence
    def state(self) -> dict:
        return dict(
            version=STATE_VERSION, seed=self.seed, ear_dim=self.ear_dim,
            glyph_dim=self.glyph_dim, D=self.D, cap=self.cap, n_logic=self.n_logic,
            rows=self.rows.copy(), n_rows=int(self.n_rows), kind=self.kind.copy(),
            keys=list(self.keys), tids=list(self.tids), ks=self.ks.copy(),
            born_obs=self.born_obs.copy(), xyz_sq=self._xyz_sq.copy(),
            act=self.act.copy(), strength=self.strength.copy(), xyz=self.xyz.copy(),
            logic_bits=self.logic_bits.copy(), logic=self.logic.state(),
            P_ear=self.P_ear.copy(), P_gly=self.P_gly.copy(), P_3d=self.P_3d.copy(),
            proj_sha=self.proj_sha, sigma3=float(self.sigma3),
            stores=int(self.stores), replaced=int(self.replaced), prunes=int(self.prunes),
            retrievals=int(self.retrievals), logic_written=int(self.logic_written),
            novelty_ema=float(self.novelty_ema), fam_ema=float(self.fam_ema),
            since_rebuild=int(self._since_rebuild), knobs=dict(self.knobs),
            last_rebuild_s=float(self.last_rebuild_s),
            #  The affinity is DERIVED but it is not free and it DECIDES: the spread term of
            #  the next observe() reads it, and it is only rebuilt every 256 stores, so a
            #  resume that rebuilt it from the current rows would hand the child a different
            #  (fresher) graph than the one he went to sleep with -- measured: `top_act`
            #  diverged by 0.4% on the first observe after a round trip before this was
            #  persisted. 262 KB at cap 4096.
            aff_n=int(self._aff_n),
            nbr_idx=None if self._nbr_idx is None else self._nbr_idx.copy(),
            nbr_w=None if self._nbr_w is None else self._nbr_w.copy(),
            nbr_rowsum=None if self._nbr_rowsum is None else self._nbr_rowsum.copy(),
        )

    def load(self, st: dict) -> None:
        """Restore. REFUSES (raises) on a projection or shape mismatch -- it never reshapes.

        A checkpoint from a differently-seeded body carries a different `proj_sha`, which means
        its rows live in a different gist space; silently accepting it would put his whole
        episodic memory in the wrong place with nothing said. Loud refusal, at start, before a
        save overwrites the good checkpoint (CodeLayer.load's rule, same reason).

        Every array is COPIED: mutating the checkpoint afterwards cannot reach this memory.
        """
        for k in ("rows", "n_rows", "act", "strength", "xyz", "logic_bits", "logic", "proj_sha"):
            if k not in st:
                raise KeyError("gist checkpoint has no %r -- refusing to resume as a newborn "
                               "and lose the episodes" % k)
        for k, mine in (("D", self.D), ("cap", self.cap), ("n_logic", self.n_logic),
                        ("ear_dim", self.ear_dim), ("glyph_dim", self.glyph_dim)):
            if k in st and int(st[k]) != int(mine):
                raise ValueError("gist checkpoint %s=%s, this memory was born %s -- refusing"
                                 % (k, st[k], mine))
        if str(st["proj_sha"]) != self.proj_sha:
            raise ValueError("gist checkpoint was written by a different body (proj_sha %s vs "
                             "%s: a different seed or a different projection rule) -- refusing"
                             % (str(st["proj_sha"])[:12], self.proj_sha[:12]))
        rows = np.asarray(st["rows"], np.float32)
        if rows.shape != (self.cap, self.D):
            raise ValueError("gist checkpoint rows %s, this memory is %s -- refusing"
                             % (rows.shape, (self.cap, self.D)))
        self.rows = rows.copy()
        self.n_rows = int(st["n_rows"])
        self.kind = np.asarray(st["kind"], np.uint8).copy()
        self.keys = [str(x) for x in st["keys"]]
        self.tids = [str(x) for x in st["tids"]]
        self.ks = np.asarray(st["ks"], np.int32).copy()
        self.born_obs = (np.asarray(st["born_obs"], np.int64).copy() if st.get("born_obs")
                         is not None else np.zeros(self.cap, np.int64))
        self.act = np.asarray(st["act"], np.float32).copy()
        self.strength = np.asarray(st["strength"], np.float32).copy()
        self.xyz = np.asarray(st["xyz"], np.float32).copy()
        #  PERSISTED, not recomputed: `(xyz*xyz).sum(1)` over the whole array and
        #  `(xyz[j]*xyz[j]).sum()` per row can differ in the last float32 ulp, and a 1-ulp
        #  difference in d2 propagated to a 1-ulp difference in `top_act` after 300 steps --
        #  measured, and it broke the bit-identical resume.
        self._xyz_sq = (np.asarray(st["xyz_sq"], np.float32).copy()
                        if st.get("xyz_sq") is not None
                        else (self.xyz * self.xyz).sum(1).astype(np.float32))
        self.logic_bits = np.asarray(st["logic_bits"], np.uint8).copy()
        self.logic.load(st["logic"])                  # restores its rng tolerantly (8.9)
        if "P_ear" in st:                             # copied, never shared with the checkpoint
            self.P_ear = np.asarray(st["P_ear"], np.float32).copy()
            self.P_gly = np.asarray(st["P_gly"], np.float32).copy()
            self.P_3d = np.asarray(st["P_3d"], np.float32).copy()
        self.sigma3 = float(st.get("sigma3", self.sigma3))
        self.stores = int(st.get("stores", 0))
        self.replaced = int(st.get("replaced", 0))
        self.prunes = int(st.get("prunes", 0))
        self.retrievals = int(st.get("retrievals", 0))
        self.logic_written = int(st.get("logic_written", 0))
        self.novelty_ema = float(st.get("novelty_ema", float("nan")))
        self.fam_ema = float(st.get("fam_ema", float("nan")))
        self._since_rebuild = int(st.get("since_rebuild", 0))
        self.last_rebuild_s = float(st.get("last_rebuild_s", 0.0))
        self._cr_cache, self._cr_at = float("nan"), -1
        self._alloc_packed()
        if self.n_rows:
            self._packed[:self.n_rows, :self._nbytes] =                 np.packbits(self.logic_bits[:self.n_rows], axis=1)
        self._act_prev = np.zeros(self.cap, np.float32)
        if st.get("nbr_idx") is None:                 # an older checkpoint: rebuild lazily
            self._nbr_idx, self._nbr_w, self._nbr_rowsum, self._aff_n = None, None, None, 0
        else:
            self._nbr_idx = np.asarray(st["nbr_idx"], np.intp).copy()
            self._nbr_w = np.asarray(st["nbr_w"], np.float32).copy()
            self._nbr_rowsum = np.asarray(st["nbr_rowsum"], np.float32).copy()
            self._aff_n = int(st.get("aff_n", self._nbr_idx.shape[0]))
        self._apply_knobs()                           # the launch line wins over the checkpoint


# ----------------------------------------------------------------------- selftest
def selftest() -> None:
    """The smallest honest check: novelty collapses on repetition, the cap holds, the door
    share holds, a round trip is bit-identical, every gauge is finite."""
    rng = np.random.default_rng(7)
    gm = GistMemory(ear_dim=32, glyph_dim=16, D=64, cap=32, seed=1, n_logic=64)
    e = rng.standard_normal(32).astype(np.float32)
    g = gm.gist(e, rng.standard_normal(16).astype(np.float32))
    r1 = gm.observe(g)
    r2 = gm.observe(g)
    assert r1["novelty"] > 0.9 and r2["novelty"] < 1e-3, (r1, r2)
    for _ in range(400):
        gm.observe(gm.gist(rng.standard_normal(32).astype(np.float32),
                           rng.standard_normal(16).astype(np.float32)))
    assert gm.n_rows == gm.cap
    for _ in range(200):
        gm.observe(gm.gist(rng.standard_normal(32).astype(np.float32)), kind=1)
    assert gm._door_n() <= gm.cap_door, (gm._door_n(), gm.cap_door)
    st = gm.state()
    gm2 = GistMemory(ear_dim=32, glyph_dim=16, D=64, cap=32, seed=1, n_logic=64)
    gm2.load(st)
    assert np.array_equal(gm2.rows, gm.rows) and np.array_equal(gm2.strength, gm.strength)
    q = gm.gist(rng.standard_normal(32).astype(np.float32))
    a, b = gm.observe(q), gm2.observe(q)
    assert a == b, (a, b)
    gs = gm.gauges()
    assert all(np.isfinite(v) for v in gs.values())
    print("gist_memory selftest OK:", {k: round(v, 4) for k, v in gs.items()})


if __name__ == "__main__":
    selftest()
