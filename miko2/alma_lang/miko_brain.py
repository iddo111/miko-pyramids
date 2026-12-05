#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""miko_brain.py -- MikoBrain: MIKO v2's ALMA core (lane K1, 2026-09-25).

לזכרה של עלמה ז״ל.

Spec: SPEC-MIKO-V2-20260925.md §7 row K1. The organism's core, built from the
LIVE eran4 alma_lang library (bit-exact copies, md5-verified 2026-09-25):

  synapse3.ELLAssoc    the associative synapses that learn from outcome only
                       (Friday law: no labels). The output neurons are an
                       ENSEMBLE of local value predictors: every neuron gets
                       the same reward target and regresses it from its own
                       64-input window; the link value is the channel MEAN.
                       (Per-neuron error gating means a neuron whose target
                       equals its prediction writes nothing -- so a single
                       "value channel" would see only its own neighborhood.
                       Measured 2026-09-25: with channel-0-only targets, link
                       bits in other neurons' windows were never learned.)
  codeneuron.CodeLayer the logic code layer: XOR-born boolean-program neurons
                       fired on the (context, link) bit vector; self-rewrites
                       its least reward-discriminating programs, every edit
                       logged+fsynced BEFORE it lands, undo-able.
  gist_memory.GistMemory  episodic gist store; supplies the novelty signal the
                       drives eat, and remembers decision contexts.
  drives.Drives        hunger/boredom/fatigue/tonics + the GROWTH drive.
  circadian.Circadian  awake/rest/asleep state machine.
  calendar.Calendar    Tel Aviv time, night, Shabbat (rest = listen-only).
  entropy.Entropy      ALMA_ENTROPY=seeded (default, bit-stable resume) or
                       hardware (real kernel entropy).
  trophic.Trophic      the GROWDRIVE set-point organ steering grow/prune.
  autosave             atomic checkpoints (tmp + fsync + os.replace).

The door contract (K2's door_search.py via brain_stub.load_brain):

  brain.one_step(sparks) -> {"rank": [candidate indices, best first],
                             "reformulate": bool, "new_query": str|None,
                             "stop": bool, "why": str, "mode": str}
  brain.learn(reward)    one scalar per page, outcome only
  brain.state()/load(st) full round-trip; an unknown door in the checkpoint
                         REFUSES resume (standing scar); an unknown brain kind
                         refuses too.

Sparks are presence-only dicts (absence = the key is missing, never a zero):
  {"page": {...}, "run": {...}, "links": [per-candidate feature dicts]}.
one_step also accepts a plain float32 ndarray of shape (FEAT_DIM,) -- a
pre-encoded context vector with no candidates (M1's size ladder feeds these
via demo_sparks()).

Growth: the board gate is a FRACTION (GROW_GATE_FRAC = 0.75 of the last 32
rewards below the running median = "the board is bored" -- NOT the same-named
ELLAssoc GROW_FRAC=0.005 constant in constants_v3). Size may grow toward
4x the birth size, capped by core RSS <= 40 GB, and only while awake and not
on Shabbat. Pruning happens in sleep (and Shabbat rest per the circadian).

No network. No torch. No fleet calls. numpy + stdlib only.
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent          # .../miko2/alma_lang
_ROOT = _HERE.parent                             # .../miko2
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from alma_lang import (autosave, calendar, circadian, codeneuron, drives,
                           entropy, gist_memory, synapse3, trophic)
except ImportError:                              # flat tree
    import autosave, calendar, circadian, codeneuron, drives, entropy
    import gist_memory, synapse3, trophic

KIND = "miko"
STATE_VERSION = 1
ALLOW_DOORS = ("search",)                        # the only door this brain knows

FEAT_DIM = 256          # hashed encoding width for context AND for one link
GLYPH_DIM = 8           # unused gist glyph channel (kept tiny, zeros)
DEFAULT_SIZES = {"slots": 2048, "code": 512, "gist_cap": 2048, "hidden": 128}

# growth (spec §3): ceiling 4x birth size, board gate as a FRACTION
GROW_GATE_FRAC = 0.75
CEIL_MULT = 4.0
RSS_CAP_GB = 40.0
GROW_EVERY = 256         # learns between synaptogenesis checks (miko scale)
COLS_GROW_EVERY = 1024   # learns between neurogenesis (grow_cols) checks
CODE_REWRITE_EVERY = 128  # learns between code-layer self-edits
SLEEP_PRUNE_EVERY = 64    # asleep ticks between prune checks
REWARD_WIN = 64           # stagnation window


class DoorError(ValueError):
    """A checkpoint named a door this brain does not know: resume refused."""


def _h64(*parts) -> int:
    h = hashlib.md5("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _encode_feats(feats: dict, salt: str, dim: int) -> np.ndarray:
    """Presence-only hashed encoding (the alma_guard rule: absence is silence).

    Numbers get a magnitude ladder (>=4, >=16, >=64) and a separate sign bit;
    strings are pure presence. Returns a {0,1} float32 vector of width dim."""
    out = np.zeros(dim, np.float32)
    for k, v in (feats or {}).items():
        if v is None:
            continue
        if isinstance(v, str):
            out[_h64(salt, k, v) % dim] = 1.0
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv) or fv == 0.0:
            continue
        out[_h64(salt, k) % dim] = 1.0
        if fv < 0:
            out[_h64(salt, k, "neg") % dim] = 1.0
        mag = abs(fv)
        for thr, tag in ((4.0, "m4"), (16.0, "m16"), (64.0, "m64")):
            if mag >= thr:
                out[_h64(salt, k, tag) % dim] = 1.0
    return out


def _rss_gb():
    """Core RSS in GB, Linux /proc. None where unknown (the gate then passes,
    noted -- Windows dev box has no /proc)."""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0 / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


class MikoBrain:
    """MIKO v2's core. See the module docstring for the wiring and the law."""

    KIND = KIND
    sparks_dim = FEAT_DIM

    def __init__(self, sizes: dict | None = None, birth_sizes: dict | None = None,
                 seed: int = 613, clock=None, ckpt_dir=None, ckpt_min_s: float = 300.0,
                 **size_kw):
        sz = dict(DEFAULT_SIZES)
        for src in (sizes, birth_sizes, size_kw):
            for k, v in (src or {}).items():
                if k in sz:
                    sz[k] = float(v) if k != "name" else v
        sz = {k: int(v) for k, v in sz.items()}
        self.sizes = sz
        self.seed = int(seed)
        self.doors = list(ALLOW_DOORS)
        self.adapter_version = "none"            # K4's sleep-LoRA fills this

        n_out = max(4, int(sz["hidden"]))
        n_logic = max(8, int(sz["code"]))
        gist_cap = max(64, int(sz["gist_cap"]))
        n_in = 2 * FEAT_DIM + n_logic
        fanin_cap = max(16, min(n_in, int(sz["slots"]) // n_out))

        self.ent = entropy.from_env()            # ALMA_ENTROPY, default seeded
        self.rng = self.ent.numpy(self.seed + 7)

        self.assoc = synapse3.ELLAssoc(n_in=n_in, n_out=n_out, F=fanin_cap,
                                       seed=self.seed, tag_in="miko sparks",
                                       tag_out="miko values")
        self.assoc.fill_by_proximity(fanin=max(16, min(fanin_cap,
                                                       (3 * fanin_cap) // 4)))
        self._birth_cover_inputs()
        self.code = codeneuron.CodeLayer(n_in=2 * FEAT_DIM, n=n_logic,
                                         seed=self.seed, innate_frac=0.25)
        self.gist = gist_memory.GistMemory(ear_dim=FEAT_DIM, glyph_dim=GLYPH_DIM,
                                           cap=gist_cap, seed=self.seed,
                                           n_logic=min(512, n_logic))
        self.drives = drives.Drives()
        self.circ = circadian.Circadian()
        self.cal = calendar.Calendar()
        self.trophic = trophic.Trophic()

        self.birth_size = self.size_slots()
        self.step = 0
        self._n_learn = 0
        self._sleep_ticks = 0
        self.reward_ema = 0.0
        self._last_reward = 0.0
        self._rewards: deque = deque(maxlen=REWARD_WIN)
        self._gap_ema = 0.0
        self._bit_on = np.zeros(n_logic, np.float64)   # reward EMA when bit fired
        self._bit_off = np.zeros(n_logic, np.float64)  # reward EMA when it did not
        self._bit_alpha = 0.05
        self._last_x = None
        self._last_pred = None
        self._last_cbits = None
        self.nan_skips = 0
        self.growth_events: list = []
        self._journal: deque = deque(maxlen=64)
        self.mode_hb = "awake"

        # Iddo 05.12.2026: "היא לא עמדה על סיני" -- no Shabbat or holiday rest in an AI brain. The calendar organ
        # still senses night and the time of day; from the real clock its rest flag is not passed on (measured
        # that day: all 17 steps of a run answered 'shabbat:listen-only', nothing ranked, nothing learned).
        # A clock handed in by a caller (the tests, a lab) is used as it is. MIKO_REST=1 = the old rule.
        if clock is not None or os.environ.get("MIKO_REST") == "1":
            self._clock = clock if clock is not None else self.cal.now
        else:
            self._clock = lambda: dict(self.cal.now(), shabbat=False, rest_kind=None)
        self._ckpt_path = None
        self._edit_log = None
        self._ckpt_min_s = float(ckpt_min_s)
        self._ckpt_t_last = 0.0
        self.ckpt_n = 0
        if ckpt_dir is not None:
            self.attach_autosave(ckpt_dir, ckpt_min_s)

    # ------------------------------------------------------------------ infra
    def _birth_cover_inputs(self) -> None:
        """A silent axon teaches nothing: an input bit in NO neuron's slots is
        invisible forever (measured 2026-09-25: proximity birth left 88/576
        inputs unconnected and the discriminating bits were among them -- two
        different links scored bit-identically). Connect every uncovered input
        once, round-robin over neurons with free slots. Deterministic."""
        idx = np.asarray(self.assoc.idx)
        used = set(idx[idx >= 0].tolist())
        missing = [i for i in range(self.assoc.n_in) if i not in used]
        if not missing:
            return
        occ_n = (idx >= 0).sum(axis=1)
        free = [j for j in range(self.assoc.n_out)
                if occ_n[j] < self.assoc.F]
        if not free:
            return
        cols = [free[k % len(free)] for k in range(len(missing))]
        self.assoc.connect(cols=cols, rows=missing)

    def _note(self, msg: str) -> None:
        self._journal.append("%s %s" % (time.strftime("%H:%M:%S"), msg))

    def attach_autosave(self, ckpt_dir, min_s: float = 300.0) -> None:
        """AUTOSAVE law: atomic ckpt every min_s of wall time (runner also saves
        on SIGTERM). The code layer's self-edit log lives next to the ckpt."""
        d = Path(ckpt_dir)
        d.mkdir(parents=True, exist_ok=True)
        self._ckpt_path = d / "brain.ckpt"
        self._edit_log = d / "selfedits.jsonl"
        self._ckpt_min_s = float(min_s)
        self._ckpt_t_last = time.time()

    def save(self) -> str | None:
        if self._ckpt_path is None:
            return None
        autosave.save_atomic(self._ckpt_path, self.state())
        self.ckpt_n += 1
        self._ckpt_t_last = time.time()
        return str(self._ckpt_path)

    def maybe_save(self) -> None:
        if self._ckpt_path is not None and \
                time.time() - self._ckpt_t_last >= self._ckpt_min_s:
            self.save()

    def size_slots(self) -> int:
        return int(self.assoc.n_out * self.assoc.F + self.code.n)

    # ------------------------------------------------------------------ modes
    def _mode(self):
        cal_now = self._clock()
        d = self.circ.decide(cal_now, self.drives.fatigue,
                             self.drives.sleep_thr, self.drives.wake_thr)
        mode = d.get("mode", self.circ.mode)
        hb = "shabbat-listen" if (mode == "rest" and cal_now.get("shabbat")) else mode
        self.mode_hb = hb
        return cal_now, d, mode

    # ------------------------------------------------------------------ encode
    def _encode(self, sparks):
        """-> (ctx[FEAT_DIM], links list of [FEAT_DIM], run dict, page dict)."""
        if isinstance(sparks, np.ndarray):
            ctx = np.zeros(FEAT_DIM, np.float32)
            flat = np.asarray(sparks, np.float32).reshape(-1)
            n = min(FEAT_DIM, flat.size)
            ctx[:n] = (flat[:n] != 0).astype(np.float32)
            return ctx, [], {}, {}
        page = sparks.get("page") or {}
        run = sparks.get("run") or {}
        ctx = (_encode_feats(page, "p", FEAT_DIM)
               + _encode_feats(run, "r", FEAT_DIM)).clip(0.0, 1.0)
        links = [_encode_feats(f, "l", FEAT_DIM) for f in (sparks.get("links") or [])]
        return ctx, links, run, page

    def _full_x(self, ctx: np.ndarray, link: np.ndarray | None):
        lv = np.zeros(FEAT_DIM, np.float32) if link is None else link
        bits = np.concatenate([ctx, lv]) > 0
        cbits = self.code.fire(bits)
        x = np.concatenate([ctx, lv, cbits]).astype(np.float32)
        return x, cbits

    # ------------------------------------------------------------------ step
    def one_step(self, sparks):
        """One decision. Ranks candidate links, may reformulate or stop."""
        cal_now, dec, mode = self._mode()
        ctx, links, run, page = self._encode(sparks)

        if mode == "asleep":
            self._sleep_tick(dec)
            self.step += 1
            self.maybe_save()
            return {"rank": [], "reformulate": False, "new_query": None,
                    "stop": True, "why": "circadian:asleep", "mode": self.mode_hb}
        if mode == "rest":
            # Shabbat: only listens. No action, no learning, no growth, no edit.
            obs = self.gist.observe(self.gist.gist(ctx), kind=1)
            self.drives.tick("door:search", 0.0, obs["novelty"], 0.0, 0.0,
                             self._gap_ema, False,
                             fatigue_mult=float(dec.get("fatigue_mult", 1.0)),
                             resting=True,
                             hold_sleep=bool(dec.get("hold_active", False)))
            if self._sleep_ticks % SLEEP_PRUNE_EVERY == SLEEP_PRUNE_EVERY - 1:
                self._prune_check(mode="rest")
            self._sleep_ticks += 1
            self.step += 1
            self.maybe_save()
            return {"rank": [], "reformulate": False, "new_query": None,
                    "stop": True, "why": "shabbat:listen-only",
                    "mode": self.mode_hb}

        # -------- awake
        obs = self.gist.observe(self.gist.gist(ctx), kind=1,
                                key=str(page.get("domain", "")))
        rank: list = []
        best = float("-inf")
        if links:
            B = np.stack([np.concatenate([ctx, lv]) > 0 for lv in links])
            cb = self.code.fire(B)                              # [B, n_logic]
            X = np.concatenate([B.astype(np.float32), cb], axis=1)
            scores = np.asarray(self.assoc.predict_batch(X), np.float32)
            val = scores.mean(axis=1)          # ensemble: mean over neurons
            bad = ~np.isfinite(val)
            if bad.any():
                self.nan_skips += int(bad.sum())
                val[bad] = 0.0
            # exploration: boredom opens the mind a little
            jitter = 0.02 * (0.5 + self.drives.boredom) \
                * self.rng.standard_normal(len(links))
            order = np.argsort(-(val + jitter), kind="stable")
            rank = order.tolist()
            best = float(val[rank[0]])
            self._last_x = X[rank[0]].copy()
            self._last_pred = np.asarray(scores[rank[0]]).copy()
            self._last_cbits = cb[rank[0]].copy()
        else:
            self._last_x, self._last_pred, self._last_cbits = None, None, None

        pages = int(run.get("pages_read", 0) or 0)
        y3 = float(run.get("yield_last3", 1.0) or 0.0)
        refs = int(run.get("reformulations", 0) or 0)
        claims_total = int(run.get("claims_total", 0) or 0)
        domains = int(run.get("domains", 0) or 0)

        reformulate = bool(pages >= 2 and y3 == 0.0
                           and (self.drives.boredom > 0.3 or best < 0.0))
        stop, why = False, "miko:keep-digging"
        if pages >= 3 and y3 == 0.0 and refs >= 1:
            stop, why = True, "miko:reformulated-and-still-dry"
        elif claims_total >= 12 and domains >= 3 and y3 < 0.5:
            stop, why = True, "miko:enough-material-diminishing-yield"
        elif links and best < -0.5 and pages >= 4:
            stop, why = True, "miko:learned-nothing-worth-following"

        r = self._last_reward
        self.drives.tick("door:search", 0.0, obs["novelty"],
                         max(0.0, -r) * 0.1, max(0.0, r) * 0.1,
                         self._gap_ema, False,
                         fatigue_mult=float(dec.get("fatigue_mult", 1.0)))
        self._sleep_ticks = 0
        self.step += 1
        self.maybe_save()
        return {"rank": rank, "reformulate": reformulate, "new_query": None,
                "stop": stop, "why": why, "mode": self.mode_hb}

    # ------------------------------------------------------------------ learn
    def learn(self, reward):
        """Friday law: one outcome scalar, no labels. Shabbat/asleep: no writes."""
        try:
            r = float(reward)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(r):
            self.nan_skips += 1
            return None
        self._last_reward = r
        self.reward_ema += 0.05 * (r - self.reward_ema)
        self._rewards.append(r)
        if self.circ.mode != "awake":
            return None
        if self._last_x is None:
            return None

        tgt = np.full(self.assoc.n_out, math.tanh(r), np.float32)
        e = self.assoc.learn(self._last_x, tgt)
        if math.isfinite(e):
            self._gap_ema += 0.05 * (min(1.0, e) - self._gap_ema)
        else:
            self.nan_skips += 1

        # reward-attribution per code bit: a bit that does not discriminate
        # reward carries no information for this life and is rewritten first
        cb = self._last_cbits
        if cb is not None:
            a = self._bit_alpha
            on = cb > 0
            self._bit_on[on] += a * (r - self._bit_on[on])
            self._bit_off[~on] += a * (r - self._bit_off[~on])

        self._n_learn += 1
        if self._n_learn % CODE_REWRITE_EVERY == 0:
            self._rewrite_code()
        if self._n_learn % GROW_EVERY == 0:
            self._maybe_grow()
        if self._n_learn % COLS_GROW_EVERY == 0:
            self._maybe_grow_cols()
        return None

    # ------------------------------------------------------------------ growth
    def _bored_fraction(self) -> float:
        """The board gate as a FRACTION (spec §3): share of the last 32 rewards
        below the running window median. NOT ELLAssoc's GROW_FRAC=0.005."""
        w = list(self._rewards)[-32:]
        if len(w) < 8:
            return 0.0
        med = float(np.median(w))
        # "not above the median": a fully stagnant window is fully bored
        return float(np.mean([1.0 if x <= med else 0.0 for x in w]))

    def _growth_ok(self) -> tuple:
        size_now = self.size_slots()
        ceiling = CEIL_MULT * self.birth_size
        if size_now >= ceiling:
            return False, "ceiling 4x birth reached (%d >= %d)" % (size_now, ceiling)
        rss = _rss_gb()
        if rss is not None and rss > RSS_CAP_GB:
            return False, "core RSS %.1f GB > %.1f GB cap" % (rss, RSS_CAP_GB)
        if self._bored_fraction() < GROW_GATE_FRAC:
            return False, "board not bored (frac %.2f < %.2f)" % (
                self._bored_fraction(), GROW_GATE_FRAC)
        return True, "gate open"

    def _maybe_grow(self) -> None:
        if self.circ.mode != "awake":
            return
        ok, why = self._growth_ok()
        if not ok:
            return
        r = self.assoc.grow()
        self.growth_events.append({"step": self.step, "kind": "synaptogenesis",
                                   "opened": int(r.get("opened", 0))})
        self._note("grow: opened %s synapses" % r.get("opened", 0))

    def _maybe_grow_cols(self) -> None:
        """Neurogenesis: new value neurons, born with no slots (they grow)."""
        if self.circ.mode != "awake":
            return
        hunger = (self.trophic.hunger if self.trophic.on
                  else self.drives.growth_hunger)
        ok, why = self._growth_ok()
        if not ok or hunger < 0.5:
            return
        k = max(4, self.sizes["hidden"] // 4)
        room = int(CEIL_MULT * self.birth_size) - self.size_slots()
        k = min(k, room // self.assoc.F)     # each new neuron costs F slots
        if k <= 0:
            return
        self.assoc.grow_cols(k)
        self.growth_events.append({"step": self.step, "kind": "neurogenesis",
                                   "new_cols": k, "hunger": round(hunger, 3)})
        self._note("neurogenesis: +%d value neurons (hunger %.2f)" % (k, hunger))

    def _prune_check(self, mode: str) -> None:
        r = self.assoc.prune()
        self.gist.prune()
        occ = {"assoc": (float(self.assoc.occupied),
                         float(self.assoc.n_out * self.assoc.F))}
        self.trophic.update(occ, self.drives, mode=mode)
        self.drives.growth_event(self.assoc.kept_last, self.assoc.freed_last,
                                 float(self.assoc.occupied))
        self._note("prune(%s): freed %s kept %s" % (mode, r.get("freed", "?"),
                                                    self.assoc.kept_last))

    def _sleep_tick(self, dec) -> None:
        """Asleep: consolidation jobs only. No action, no learning."""
        self.drives.tick(None, 0.0, 0.0, 0.0, 0.0, self._gap_ema, True,
                         hold_sleep=bool(dec.get("hold_active", False)))
        if self._sleep_ticks % SLEEP_PRUNE_EVERY == SLEEP_PRUNE_EVERY - 1:
            self._prune_check(mode="asleep")
        self._sleep_ticks += 1
        if dec.get("do_final_wake"):
            self.gist.decay_strength(max(1.0, float(self._sleep_ticks)))
            self._note("wake: gist strength decayed after %d sleep ticks"
                       % self._sleep_ticks)

    def _rewrite_code(self) -> None:
        """CodeLayer self-edit, usefulness = reward discrimination per bit.
        Every edit is fsynced to the log BEFORE it lands (codeneuron law)."""
        if self._edit_log is None or self.circ.mode != "awake":
            return
        usefulness = np.abs(self._bit_on - self._bit_off)
        ids = self.code.rewrite(usefulness, frac=0.05, log_path=self._edit_log,
                                tick=self.step, who="miko-brain")
        if len(ids):
            self._note("code rewrite: %d neurons %s" % (len(ids), ids[:8]))

    # ------------------------------------------------------------------ gauges
    def gauges(self) -> dict:
        return {"step": self.step, "mode": self.mode_hb, "kind": KIND,
                "size_slots": self.size_slots(), "birth_size": self.birth_size,
                "ceiling": CEIL_MULT * self.birth_size,
                "occupied": int(self.assoc.occupied),
                "reward_last": self._last_reward, "reward_ema": self.reward_ema,
                "boredom": self.drives.boredom, "fatigue": self.drives.fatigue,
                "hunger": self.drives.hunger,
                "growth_hunger": (self.trophic.hunger if self.trophic.on
                                  else self.drives.growth_hunger),
                "nan_skips": self.nan_skips, "n_learn": self._n_learn,
                "gist_rows": int(self.gist.n_rows),
                "adapter_version": self.adapter_version,
                "growth_events": len(self.growth_events),
                "ckpt_n": self.ckpt_n, "ckpt_t_last": self._ckpt_t_last,
                "journal": list(self._journal)[-8:]}

    def demo_sparks(self, rng):
        """M1's size ladder: a frozen synthetic context vector, no links."""
        return (rng.random(FEAT_DIM) < 0.05).astype(np.float32)

    def set_adapter(self, version: str) -> None:
        """K4's sleep-LoRA: record the adopted adapter version (AUTOSAVE law:
        the version is part of every checkpoint and every resume)."""
        self.adapter_version = str(version)
        self._note("adapter adopted: %s" % self.adapter_version)

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        return {"kind": KIND, "version": STATE_VERSION, "step": self.step,
                "seed": self.seed, "sizes": dict(self.sizes),
                "doors": list(self.doors), "adapter_version": self.adapter_version,
                "assoc": self.assoc.state(), "code": self.code.state(),
                "gist": self.gist.state(), "drives": self.drives.state(),
                "circ": self.circ.state(), "trophic": self.trophic.state(),
                "rng": entropy.save_bitgen_state(self.rng),
                "birth_size": self.birth_size,
                "n_learn": self._n_learn, "sleep_ticks": self._sleep_ticks,
                "reward_ema": self.reward_ema, "last_reward": self._last_reward,
                "rewards": list(self._rewards), "gap_ema": self._gap_ema,
                "bit_on": self._bit_on.copy(), "bit_off": self._bit_off.copy(),
                "last_x": self._last_x, "last_pred": self._last_pred,
                "last_cbits": self._last_cbits,
                "nan_skips": self.nan_skips,
                "growth_events": list(self.growth_events),
                "journal": list(self._journal),
                "ckpt_n": self.ckpt_n, "mode_hb": self.mode_hb}

    def load(self, st=None):
        """Resume. Strict on the two standing scars: an unknown brain kind and
        an unknown door both REFUSE, loudly. Callable on an instance (normal)
        or on the class as MikoBrain.load(state) (birth-then-resume)."""
        if isinstance(self, dict) and st is None:      # class-level call
            st, self = self, None
        if not isinstance(st, dict):
            raise ValueError("refusing resume: checkpoint state is not a dict")
        doors = st.get("doors")
        if not doors:
            raise DoorError("refusing resume: checkpoint names no doors (corrupt?)")
        unknown = [x for x in doors if x not in ALLOW_DOORS]
        if unknown:
            raise DoorError("refusing resume: unknown door(s) in checkpoint: %s "
                            "(allow-list: %s)" % (sorted(map(str, unknown)),
                                                  sorted(ALLOW_DOORS)))
        kind = st.get("kind")
        if kind is not None and kind != KIND:
            raise ValueError("unknown brain in checkpoint: %r (this is %r)"
                             % (kind, KIND))
        if self is None:
            self = MikoBrain(sizes=st.get("sizes"), seed=int(st.get("seed", 613)))

        self.doors = list(doors)
        self.adapter_version = str(st.get("adapter_version", "none"))
        self.assoc.load(st["assoc"])
        self.code.load(st["code"])
        self.gist.load(st["gist"])
        self.drives.load(st["drives"])
        self.circ.load(st["circ"])
        self.trophic.load(st["trophic"])
        if st.get("rng"):
            entropy.restore_bitgen_state(self.rng, st["rng"])
        self.step = int(st["step"])
        self.birth_size = int(st.get("birth_size", self.size_slots()))
        self._n_learn = int(st.get("n_learn", 0))
        self._sleep_ticks = int(st.get("sleep_ticks", 0))
        self.reward_ema = float(st.get("reward_ema", 0.0))
        self._last_reward = float(st.get("last_reward", 0.0))
        self._rewards = deque(st.get("rewards", []), maxlen=REWARD_WIN)
        self._gap_ema = float(st.get("gap_ema", 0.0))
        self._bit_on = np.asarray(st["bit_on"], np.float64)
        self._bit_off = np.asarray(st["bit_off"], np.float64)
        self._last_x = st.get("last_x")
        self._last_pred = st.get("last_pred")
        self._last_cbits = st.get("last_cbits")
        self.nan_skips = int(st.get("nan_skips", 0))
        self.growth_events = list(st.get("growth_events", []))
        self._journal = deque(st.get("journal", []), maxlen=64)
        self.ckpt_n = int(st.get("ckpt_n", 0))
        self.mode_hb = str(st.get("mode_hb", "awake"))
        return self

    @classmethod
    def from_ckpt(cls, path):
        """Load a checkpoint file written by save()/autosave. Refuses loudly."""
        st = autosave.load(path)
        return cls.load(st)


# ---------------------------------------------------------------------- smoke
def _demo(n=40):
    """Tiny synthetic life: two link kinds, one pays, one does not."""
    brain = MikoBrain()
    for i in range(n):
        good = i % 2 == 0
        sparks = {"page": {"depth": 1, "n_claims": 2 if good else 0},
                  "run": {"pages_read": i, "claims_total": i,
                          "yield_last3": 1.0 if good else 0.0, "domains": 2},
                  "links": [{"anchor_q_overlap": 2, "looks_primary": 1}
                            if good else {"depth": 3, "domain_seen": 2}]}
        act = brain.one_step(sparks)
        brain.learn(0.8 if good else -0.4)
    g = brain.gauges()
    print("demo: steps=%d mode=%s size=%d occupied=%d reward_ema=%.3f nan=%d"
          % (g["step"], g["mode"], g["size_slots"], g["occupied"],
             g["reward_ema"], g["nan_skips"]))
    return brain


if __name__ == "__main__":
    _demo()
