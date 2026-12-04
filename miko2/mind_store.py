# -*- coding: utf-8 -*-
"""mind_store.py -- MIKO's ONE persistent mind across runs (miko-v3-stage, 2026-11-15).

Before: run_door() called load_brain(None) on every question, so the brain was
reborn each run and its state went only to runs/<id>/state.brain.pkl (4.3 MB a
run, 10,392 runs, 43 GB) -- nothing carried over between answers.

Now: one mind folder (MIKO_STATE_DIR, default <stage>/state). It holds, through
the fleet's ONE checkpoint library (david-infra/almasave.py, Saver: atomic
tmp+fsync+rename, keep=3 rotations, sha256 MANIFEST):
    brain   -- brain.state() of the living brain (kind-checked on load)
    trust   -- the hybrid guide's earned trust t and its two ledgers
    p5      -- the per-domain source prior (SourcePrior.weights)
    runs    -- how many runs this mind has lived through (the counter)

CONCURRENCY (two runs at once): every commit takes an exclusive fcntl.flock on
<state>/mind.lock, re-reads the newest checkpoint INSIDE the lock, merges, and
saves while still holding it -- so almasave's rotation never races.
  * brain: LAST WRITER WINS. A plastic/spiking net's weights are not additive:
    averaging two copies that diverged from one parent is not a brain either of
    them learned. The overwritten run is never silent: the commit returns
    merge="brain-lww(overwrote round N)" and the door journals it.
  * p5 domain prior and trust ledgers: MERGED by delta. Each run remembers the
    values it STARTED from; at commit, disk + (ours - start) per domain /
    counter, so the other run's learning is kept. trust.t is recomputed by
    the door from the merged ledgers.
  * runs counter: disk + 1 (never lost).
Readers take a shared lock, so a load never sees a half-rotated folder.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import time

try:
    import fcntl  # Linux (eran4); the PC never runs the door
except ImportError:  # pragma: no cover
    fcntl = None

HERE = os.path.dirname(os.path.abspath(__file__))


def _import_saver():
    for cand in (os.environ.get("ALMASAVE_DIR"),
                 os.path.expanduser("~/david-infra"),
                 os.path.join(os.path.dirname(HERE), "david-infra")):
        if cand and os.path.isfile(os.path.join(cand, "almasave.py")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            break
    from almasave import Saver  # noqa: PLC0415
    return Saver


def default_state_dir():
    return os.path.expanduser(os.environ.get(
        "MIKO_STATE_DIR", os.path.join(os.path.dirname(HERE), "state")))


def _w(obj, fh):
    pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _r(fh):
    return pickle.load(fh)


class _Lock:
    def __init__(self, path, exclusive):
        self.path, self.exclusive, self.fd = path, exclusive, None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        if fcntl is not None:
            fcntl.flock(self.fd, fcntl.LOCK_EX if self.exclusive else fcntl.LOCK_SH)
        return self

    def __exit__(self, *a):
        try:
            if fcntl is not None:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)


class MindStore:
    def __init__(self, folder=None, log=None):
        self.folder = os.path.expanduser(folder or default_state_dir())
        os.makedirs(self.folder, exist_ok=True)
        self.lock_path = os.path.join(self.folder, "mind.lock")
        Saver = _import_saver()
        self.saver = Saver(self.folder, name="mind", every_s=1e12, keep=3,
                           writer=_w, reader=_r, log=(log or (lambda *a, **k: None)))
        self.base = None        # what this run started from
        self.base_round = 0

    # ------------------------------------------------------------- load
    def load(self):
        """The newest mind, or a newborn {} (round 0). Remembers it as the base."""
        with _Lock(self.lock_path, exclusive=False):
            got = self.saver.load()
        if got is None:
            st, rnd = {}, 0
        else:
            st, rnd = got
        self.base = {"trust": dict(st.get("trust") or {}),
                     "p5": dict(st.get("p5") or {}),
                     "adds": json.loads(json.dumps(st.get("adds") or {}))}
        self.base_round = rnd
        return st, rnd

    # ----------------------------------------------------------- commit
    @staticmethod
    def _merge_p5(disk, base, ours):
        out = dict(disk)
        for d, v in ours.items():
            if d in base:                  # move disk by what THIS run learned
                out[d] = min(1.0, max(0.05, disk.get(d, base[d]) + (v - base[d])))
            elif d in disk:                # both runs met it new: meet halfway
                out[d] = (disk[d] + v) / 2.0
            else:
                out[d] = v
        return out

    @staticmethod
    def _merge_trust(disk, base, ours):
        if not disk:
            return dict(ours)
        out = dict(disk)
        for k in ("n_brain", "n_prior"):
            out[k] = int(disk.get(k, 0)) + int(ours.get(k, 0)) - int(base.get(k, 0))
        for k in ("brain_ema", "prior_ema"):
            out[k] = float(disk.get(k, 0.0)) + float(ours.get(k, 0.0)) - float(base.get(k, 0.0))
        # t from the merged ledgers, the door's own rule (TRUST_BIRTH 0.1,
        # TRUST_MAX 0.95, TRUST_MIN_OBS 3 -- door_search._trust_update)
        import math
        if out.get("n_brain", 0) >= 3 and out.get("n_prior", 0) >= 3:
            edge = out["brain_ema"] - out["prior_ema"]
            out["t"] = 0.1 + (0.95 - 0.1) * max(0.0, math.tanh(edge))
        return out

    @staticmethod
    def _merge_adds(disk, base, ours):
        """v3-B additive tables (etzmind TrustTable evidence [a, b], measured gain sums [s, n]):
        disk + (ours - start), element by element, per table and key. Exact for counts."""
        out = json.loads(json.dumps(disk or {}))
        for tab, rows in (ours or {}).items():
            o = out.setdefault(tab, {})
            b = (base or {}).get(tab, {})
            for k, v in rows.items():
                bv = b.get(k, [0.0] * len(v))
                dv = o.get(k, [0.0] * len(v))
                o[k] = [float(dv[i]) + float(v[i]) - float(bv[i]) for i in range(len(v))]
        return out

    def commit(self, brain_state, brain_kind, trust, p5, run_id, extra=None, adds=None):
        """Lock, re-read, merge, save. Returns {round, merge, runs, bytes}."""
        t0 = time.time()
        with _Lock(self.lock_path, exclusive=True):
            got = self.saver.load()
            disk, drnd = (got if got is not None else ({}, 0))
            merge = "clean"
            base = self.base or {"trust": {}, "p5": {}, "adds": {}}
            adds_m = self._merge_adds(disk.get("adds") or {}, base.get("adds") or {}, adds or {})                 if adds is not None else (disk.get("adds") or {})
            if drnd != self.base_round:
                merge = "brain-lww(overwrote round %d by %s)" % (drnd, disk.get("last_run"))
                p5_m = self._merge_p5(disk.get("p5") or {}, base["p5"], p5 or {})
                tr_m = self._merge_trust(disk.get("trust") or {}, base["trust"], trust or {})
            else:
                p5_m, tr_m = dict(p5 or {}), dict(trust or {})
            st = {"brain": brain_state, "brain_kind": brain_kind,
                  "trust": tr_m, "p5": p5_m,
                  "runs": int(disk.get("runs", 0)) + 1, "adds": adds_m,
                  "last_run": run_id, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "extra": extra or {}}
            man = self.saver.save(st, drnd + 1, why="run %s" % run_id)
        # this process now stands on what it wrote
        self.base = {"trust": dict(tr_m), "p5": dict(p5_m), "adds": json.loads(json.dumps(adds_m))}
        self.base_round = drnd + 1
        return {"round": drnd + 1, "merge": merge, "runs": st["runs"],
                "bytes": man.get("bytes"), "trust": tr_m, "p5": p5_m,
                "lock_s": round(time.time() - t0, 3)}


def weights_norm(brain_state):
    """L2 norm over every numeric array/float leaf of a brain state (proof helper)."""
    import math
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None
    tot = 0.0
    stack = [brain_state]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            if len(x) < 100000:
                stack.extend(x)
        elif np is not None and isinstance(x, np.ndarray) and x.dtype.kind == "f":
            tot += float((x.astype("float64") ** 2).sum())
    return math.sqrt(tot)
