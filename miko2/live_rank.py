# -*- coding: utf-8 -*-
"""Non-neural live ranker. The score is written down before the weights move.

AUTOSAVE: state.json is replaced atomically. A good file says fingerprint
RESUME OK. Rollback: delete this file and miko2/live, and copy
door_search.py.bak-hybrid-20261027 back over door_search.py.
"""
from __future__ import annotations

import json
import math
import os
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
FINGERPRINT = "RESUME OK"
N_FEATS = 8
W0 = [0.80, -0.30, -0.25, 0.15, 0.40, 0.35, 0.0, 0.0]
B0 = -0.20
MIX0 = 0.05          # share of the non-neural score inside the brain slot
FOLD0 = 0.0          # share of score_links inside the neural side; grows only if it earns it
MIX_LO, MIX_HI = 0.05, 0.05  # 0.45 -> hit 0.35; 0.15 -> hit 0.55. The weight stays a light hand.
FOLD_HI = 0.50
LR = 0.08

_SINGLE = threading.Lock()
_LIVE = None


_OVERRIDE = [None]


def set_state_path(path):
    """v3 (15.11): the door points the ranker at the persistent mind folder,
    or at the run folder for a --fresh-brain run (born fresh, thrown away)."""
    _OVERRIDE[0] = path


def state_path() -> str:
    if _OVERRIDE[0]:
        return _OVERRIDE[0]
    env = os.environ.get("MIKO_LIVE_STATE")
    if env:
        return env
    return os.path.join(HERE, "live", "state.json")


def vectorize(feats) -> list:
    if not isinstance(feats, dict):
        feats = {}
    ov = float(feats.get("anchor_q_overlap") or 0.0)
    depth = float(feats.get("depth") or 0.0)
    seen = float(feats.get("domain_seen") or 0.0)
    alen = float(feats.get("anchor_len") or 0.0)
    script = feats.get("anchor_script") or ""
    return [
        min(max(ov, 0.0), 8.0) / 8.0,
        min(max(depth, 0.0), 6.0) / 6.0,
        min(max(seen, 0.0), 6.0) / 6.0,
        min(max(alen, 0.0), 140.0) / 140.0,
        1.0 if feats.get("looks_primary") else 0.0,
        1.0 if feats.get("wiki") else 0.0,
        1.0 if script == "he" else 0.0,
        1.0 if script == "latin" else 0.0,
    ]


def _sig(z: float) -> float:
    if z > 20.0:
        return 1.0
    if z < -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def unit_scale(xs) -> list:
    vals = []
    for x in xs or []:
        try:
            v = float(x)
        except (TypeError, ValueError):
            v = 0.0
        if v != v or v == float("inf") or v == float("-inf"):
            v = 0.0
        vals.append(v)
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [0.5] * len(vals)
    return [(v - lo) / (hi - lo) for v in vals]


def combine_slot(brain: float, links_unit: float, live: float,
                 mix_w: float, neural_fold: float) -> float:
    """Neural side (rank + score_links) mixed with the non-neural score."""
    fold = min(FOLD_HI, max(0.0, float(neural_fold)))
    mix = min(MIX_HI, max(0.0, float(mix_w)))
    neural_side = (1.0 - fold) * float(brain) + fold * float(links_unit)
    return (1.0 - mix) * neural_side + mix * float(live)


def blend_one(prior: float, slot: float, trust: float) -> float:
    """A prior of 0 is a hard veto. The brain cannot queue that link."""
    if prior <= 0.0:
        return 0.0
    t = min(0.95, max(0.0, float(trust)))
    return (1.0 - t) * float(prior) + t * float(slot)


class LiveRank:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.w = list(W0)
        self.b = B0
        self.mix_w = MIX0
        self.neural_fold = FOLD0
        self.n = 0
        self.curve = []
        self.pairs = []
        self.organs = []
        self.fingerprint = ""
        self._organ_fn = None
        self._organ_src = ""

    def _init_new(self):
        self.w = list(W0)
        self.b = B0
        self.mix_w = MIX0
        self.neural_fold = FOLD0
        self.n = 0
        self.curve = []
        self.pairs = []
        self.organs = []
        self.fingerprint = FINGERPRINT
        self._save_unlocked()

    @classmethod
    def fresh(cls, path: str) -> "LiveRank":
        rank = cls(path)
        rank._init_new()
        return rank

    @classmethod
    def load(cls, path: str) -> "LiveRank":
        rank = cls(path)
        rank._load()
        return rank

    def _load(self):
        if not os.path.isfile(self.path):
            self._init_new()
            self.fingerprint = ""  # first birth is not a resume
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            self._init_new()
            return
        if data.get("fingerprint") != FINGERPRINT:
            self._init_new()
            return
        w = data.get("w") or []
        if len(w) != N_FEATS:
            self._init_new()
            return
        self.w = [float(x) for x in w]
        self.b = float(data.get("b", B0))
        self.mix_w = min(MIX_HI, max(MIX_LO, float(data.get("mix_w", MIX0))))
        self.neural_fold = min(FOLD_HI, max(0.0, float(data.get("neural_fold", FOLD0))))
        self.n = int(data.get("n") or 0)
        self.curve = list(data.get("curve") or [])[-2000:]
        self.pairs = list(data.get("pairs") or [])[-40:]
        self.organs = list(data.get("organs") or [])
        self.fingerprint = FINGERPRINT
        self._bind_active_organ()

    def _bind_active_organ(self):
        self._organ_fn = None
        self._organ_src = ""
        active = [o for o in self.organs if o.get("active") and o.get("source")]
        if not active:
            return
        try:
            from organ_gate import compile_organ
            self._organ_fn = compile_organ(active[-1]["source"])
            self._organ_src = active[-1].get("id") or ""
        except Exception:
            self._organ_fn = None

    def _logit(self, feats) -> float:
        x = vectorize(feats)
        z = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
        if self._organ_fn is not None:
            try:
                extra = float(self._organ_fn(feats if isinstance(feats, dict) else {}))
                if extra == extra and extra != float("inf") and extra != float("-inf"):
                    z += 0.15 * max(-1.0, min(1.0, extra))
            except Exception:
                pass
        return z

    def score(self, feats) -> float:
        """Score with the weights as they are. Does not learn."""
        with self.lock:
            return _sig(self._logit(feats))

    def observe(self, feats, reward, neural=None, links_unit=None):
        """Record the score, then move the weights. The curve point is pre-update."""
        with self.lock:
            before = _sig(self._logit(feats))
            try:
                target = _sig(float(reward))
            except (TypeError, ValueError):
                target = 0.5
            self.curve.append({
                "n": self.n,
                "score_before": round(before, 4),
                "reward": round(float(reward), 4) if isinstance(reward, (int, float)) else None,
            })
            if len(self.curve) > 2000:
                self.curve = self.curve[-2000:]
            x = vectorize(feats)
            grad = (before - target) * max(before * (1.0 - before), 0.05)
            self.w = [max(-2.0, min(2.0, wi - LR * grad * xi))
                      for wi, xi in zip(self.w, x)]
            self.b = max(-2.0, min(2.0, self.b - LR * grad))
            if neural is not None:
                try:
                    nv = float(neural)
                    self.pairs.append({
                        "live": round(before, 4),
                        "neural": round(min(1.0, max(0.0, nv)), 4),
                        "target": round(target, 4),
                    })
                    self.pairs = self.pairs[-40:]
                    if len(self.pairs) >= 20:
                        live_mae = sum(abs(p["live"] - p["target"]) for p in self.pairs) / len(self.pairs)
                        neural_mae = sum(abs(p["neural"] - p["target"]) for p in self.pairs) / len(self.pairs)
                        if live_mae + 0.05 < neural_mae:
                            self.mix_w = min(MIX_HI, self.mix_w + 0.01)
                        elif neural_mae + 0.05 < live_mae:
                            self.mix_w = max(MIX_LO, self.mix_w - 0.01)
                except (TypeError, ValueError):
                    pass
            if neural is not None and links_unit is not None:
                try:
                    nb = float(neural)
                    nl = float(links_unit)
                    if abs(nl - target) + 1e-6 < abs(nb - target):
                        self.neural_fold = min(FOLD_HI, self.neural_fold + 0.01)
                    else:
                        self.neural_fold = max(0.0, self.neural_fold - 0.01)
                except (TypeError, ValueError):
                    pass
            self.n += 1
            self.fingerprint = FINGERPRINT
            self._save_unlocked()
            return before

    def add_organ(self, rec: dict):
        """Remember a proposal. active stays false until a locked eval raises the score."""
        with self.lock:
            rec = dict(rec)
            rec["active"] = bool(rec.get("active"))
            self.organs.append(rec)
            self.organs = self.organs[-20:]
            if rec["active"]:
                self._bind_active_organ()
            self.fingerprint = FINGERPRINT
            self._save_unlocked()

    def status(self) -> dict:
        with self.lock:
            return {
                "fingerprint": self.fingerprint or ("FRESH" if self.n == 0 else ""),
                "resume": self.fingerprint == FINGERPRINT and self.n > 0,
                "n": self.n,
                "mix_w": round(self.mix_w, 4),
                "neural_fold": round(self.neural_fold, 4),
                "curve": list(self.curve[-200:]),
                "organs": list(self.organs),
                "path": self.path,
            }

    def _save_unlocked(self):
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        payload = {
            "fingerprint": FINGERPRINT,
            "w": self.w,
            "b": self.b,
            "mix_w": self.mix_w,
            "neural_fold": self.neural_fold,
            "n": self.n,
            "curve": self.curve[-2000:],
            "pairs": self.pairs[-40:],
            "organs": self.organs,
        }
        tmp = "%s.tmp-%d" % (self.path, os.getpid())   # v3: two runs never share a tmp
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)


def get_live() -> LiveRank:
    global _LIVE
    with _SINGLE:
        if _LIVE is None or _LIVE.path != state_path():
            _LIVE = LiveRank.load(state_path())
        return _LIVE
