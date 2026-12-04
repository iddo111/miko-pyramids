#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""trophic.py -- Yigal's growth drive as a NEUROMODULATOR he makes himself (v4.x, GROWDRIVE).

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

claude-cli-GROWDRIVE, 2026-09-23, Iddo 14:55 "תתקן כל הנושא של דחף גדילה" -- HE decides how much
and where to grow, biologically. NOT deployed; Fable signs.

WHAT IS BROKEN / ASSUMED (first):
  * Every gain below is [IDDO]-provisional. TONE_BASE is calibrated so that his MEASURED state on
    2026-09-23 14:5x (pleasure_tonic 0.12, pain 0.01, boredom 0.80, fatigue 0.52) maps near the
    natural fill equilibrium v4.0 found by itself (A 86%) -- no shock at deploy. That is a
    calibration, not a law of biology.
  * Whether a smaller or bigger wire mass LEARNS better is not known. This organ makes the mass
    his choice; it does not prove his choice is good.

THE MECHANISM (biology it copies, bio-research/SYNTHESIS.md):
  * TONE (0..1) = a slow trophic tone (BDNF-like). He releases it when learning pays (pleasure
    tonic), withholds it under pain, boredom and fatigue:
        target = clip(TONE_BASE + K_PLEASURE*pleasure - K_PAIN*pain - K_BORED*boredom
                      - K_FATIGUE*fatigue, 0, 1);   tone += (target - tone)/TAU_TONE per check
  * SET-POINT phi* = PHI_LO + (PHI_HI - PHI_LO) * tone  -- the wire occupancy HE wants. The
    set-point is his (homeostatic, like a sliding BCM threshold), not a fixed knob.
  * ERROR per organ: u = clip((phi* - phi_organ)/BAND, -1, 1). Each organ has its own fullness,
    so WHERE he grows follows where there is room and where he wants it (plus the filo score).
  * EFFECTORS -- they change the real growth and prune rates:
        sprout  cap_mult    = clip(2**(G_GROW*u), M_MIN, M_MAX) * headroom
                headroom    = clip((PHI_MAX - phi)/(PHI_MAX - PHI_HI), 0, 1)   (soft ceiling:
                              sprouting fades to 0 as the organ nears PHI_MAX -- nothing refused,
                              nothing overwritten; prune frees room and growth resumes)
        bar     theta_g_mult= 2**(-G_THETA_G*u)   hungry -> a lower bar to capture a contact
        keep    theta_p_mult= clip(2**(-G_PRUNE*u), ...)  over-full -> a stricter keep-bar
                              (the sliding threshold), hungry -> lenient
        sleep   x SHY_SLEEP   (synaptic homeostasis: sleep prunes harder)
        Shabbat x SHY_REST    (12.17 weekly healing prune)
        hunger  = clip(u_total, 0, 1) -> drives' growth_hunger (effectors a/b, explore + Will)
  * ADOPT: on the first update of a child that never had this organ, the tone is set so that
    phi* equals his CURRENT occupancy (no step change at deploy); counted in `adopted`.

AUTOSAVE: state() is a plain dict inside the child's atomic checkpoint; load() restores it
exactly; a checkpoint without it adopts (old children).
"""
from __future__ import annotations

import math

TROPHIC = {
    "TROPHIC_ON": 1.0,       # 0 = v4.0 behaviour (effectors 1.0, no hunger override)
    "PHI_LO": 0.55,          # [IDDO] set-point at tone 0
    "PHI_HI": 0.92,          # [IDDO] set-point at tone 1
    "PHI_MAX": 0.97,         # [IDDO] soft ceiling: sprouting fades to 0 here
    "BAND": 0.05,            # [IDDO] occupancy error that saturates the effectors
    "TAU_TONE": 24.0,        # [IDDO] prune checks (~2 h awake at 8192 steps / 28 sps)
    "TONE_BASE": 1.0,        # [IDDO] calibrated (see docstring)
    "K_PLEASURE": 1.0,
    "K_PAIN": 1.0,
    "K_BORED": 0.25,
    "K_FATIGUE": 0.25,
    "G_GROW": 1.0,           # cap_mult in [2**-G, 2**G]
    "G_THETA_G": 0.5,
    "G_PRUNE": 1.0,
    "SHY_SLEEP": 1.5,        # theta_p x this in sleep prunes
    "SHY_REST": 2.0,         # theta_p x this in Shabbat (rest) prunes (12.17)
    "M_MIN": 0.25,
    "M_MAX": 4.0,
}
STATE_V = 1


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Trophic:
    STATE_KEYS = ("v", "tone", "target", "phi_star", "phi", "u", "adopted", "n_updates",
                  "hunger", "last_mode")

    def __init__(self, K: dict | None = None):
        self.K = dict(TROPHIC)
        if K:
            for k, v in K.items():
                if k in self.K:
                    self.K[k] = float(v)
        self._check()
        self.tone = None            # None = not adopted yet
        self.target = None
        self.phi_star = None
        self.phi: dict = {}         # organ -> occupancy fraction at the last update
        self.u: dict = {}
        self.adopted = 0
        self.n_updates = 0
        self.hunger = 0.0
        self.last_mode = "awake"
        self.grown_mark = None      # sum of the organs' grown_total at the last check

    def _check(self):
        K = self.K
        if not 0.0 <= K["PHI_LO"] < K["PHI_HI"] < K["PHI_MAX"] <= 1.0:
            raise ValueError("TROPHIC: need 0 <= PHI_LO < PHI_HI < PHI_MAX <= 1")
        if K["BAND"] <= 0 or K["TAU_TONE"] < 1.0 or K["M_MIN"] <= 0 or K["M_MAX"] < 1.0:
            raise ValueError("TROPHIC: BAND > 0, TAU_TONE >= 1, M_MIN > 0, M_MAX >= 1")

    @property
    def on(self) -> bool:
        return self.K["TROPHIC_ON"] > 0.0

    def set_knobs(self, K: dict) -> None:
        """B1: the launch line's knobs win over the checkpoint's."""
        for k, v in (K or {}).items():
            if k in self.K:
                self.K[k] = float(v)
        self._check()

    # ------------------------------------------------------------------ sensor + tone
    def tone_target(self, pleasure, pain, boredom, fatigue) -> float:
        K = self.K
        return _clip(K["TONE_BASE"] + K["K_PLEASURE"] * float(pleasure) - K["K_PAIN"] * float(pain)
                     - K["K_BORED"] * float(boredom) - K["K_FATIGUE"] * float(fatigue), 0.0, 1.0)

    def _phi_star_of(self, tone: float) -> float:
        K = self.K
        return K["PHI_LO"] + (K["PHI_HI"] - K["PHI_LO"]) * tone

    def update(self, occ: dict, drives, mode: str = "awake") -> dict:
        """Called at every prune check (awake, sleep, Shabbat) AFTER the organs pruned.
        occ = {organ: (occupied, slots)} (the total is computed here). Returns gauges."""
        tot_o = sum(float(o) for o, _ in occ.values())
        tot_s = sum(float(s) for _, s in occ.values())
        phi_tot = tot_o / tot_s if tot_s > 0 else 0.0
        self.phi = {k: (float(o) / float(s) if s else 0.0) for k, (o, s) in occ.items()}
        self.phi["total"] = phi_tot
        tgt = self.tone_target(drives.pleasure_tonic, drives.pain_tonic, drives.boredom,
                               drives.fatigue)
        if self.tone is None:                       # ADOPT: phi* = what he has now
            K = self.K
            self.tone = _clip((phi_tot - K["PHI_LO"]) / (K["PHI_HI"] - K["PHI_LO"]), 0.0, 1.0)
            self.adopted += 1
        else:
            self.tone += (tgt - self.tone) / self.K["TAU_TONE"]
            self.tone = _clip(self.tone, 0.0, 1.0)
        self.target = tgt
        self.phi_star = self._phi_star_of(self.tone)
        self.u = {k: _clip((self.phi_star - v) / self.K["BAND"], -1.0, 1.0) for k, v in self.phi.items()}
        self.hunger = _clip(self.u["total"], 0.0, 1.0)
        self.n_updates += 1
        self.last_mode = str(mode)
        return self.gauges()

    # ------------------------------------------------------------------ effectors
    def _u(self, organ: str) -> float:
        if not self.on or self.tone is None:
            return 0.0
        return float(self.u.get(organ, self.u.get("total", 0.0)))

    def cap_mult(self, organ: str) -> float:
        if not self.on or self.tone is None:
            return 1.0
        K = self.K
        u = self._u(organ)
        phi = float(self.phi.get(organ, self.phi.get("total", 0.0)))
        head = _clip((K["PHI_MAX"] - phi) / (K["PHI_MAX"] - K["PHI_HI"]), 0.0, 1.0)
        return _clip(2.0 ** (K["G_GROW"] * u), K["M_MIN"], K["M_MAX"]) * head

    def theta_g_mult(self, organ: str) -> float:
        if not self.on or self.tone is None:
            return 1.0
        return _clip(2.0 ** (-self.K["G_THETA_G"] * self._u(organ)), self.K["M_MIN"], self.K["M_MAX"])

    def theta_p_mult(self, organ: str, mode: str = "awake") -> float:
        if not self.on:
            return 1.0
        K = self.K
        m = 1.0 if self.tone is None else _clip(2.0 ** (-K["G_PRUNE"] * self._u(organ)),
                                                K["M_MIN"], K["M_MAX"])
        if mode == "sleep":
            m *= K["SHY_SLEEP"]
        elif mode == "rest":
            m *= K["SHY_REST"]
        return m

    # ------------------------------------------------------------------ heartbeat + autosave
    def gauges(self) -> dict:
        r = lambda v, n=5: None if v is None else round(float(v), n)  # noqa: E731
        return {"on": self.on, "tone": r(self.tone), "target": r(self.target),
                "phi_star": r(self.phi_star), "phi": {k: r(v) for k, v in self.phi.items()},
                "u": {k: r(v, 4) for k, v in self.u.items()}, "hunger": r(self.hunger, 4),
                "cap_mult": {k: r(self.cap_mult(k), 4) for k in self.phi if k != "total"},
                "theta_p_mult": {k: r(self.theta_p_mult(k), 4) for k in self.phi if k != "total"},
                "adopted": int(self.adopted), "n_updates": int(self.n_updates), "mode": self.last_mode}

    def state(self) -> dict:
        return {"v": STATE_V, "tone": self.tone, "target": self.target, "phi_star": self.phi_star,
                "phi": dict(self.phi), "u": dict(self.u), "adopted": int(self.adopted),
                "n_updates": int(self.n_updates), "hunger": float(self.hunger),
                "last_mode": self.last_mode, "grown_mark": self.grown_mark, "K": dict(self.K)}

    def load(self, st: dict | None) -> bool:
        """Exact restore. None/absent -> stays un-adopted (adopts at the next update). The knobs
        stored in the state are NOT applied (B1: this launch's knobs win)."""
        if not st:
            return False
        missing = [k for k in self.STATE_KEYS if k not in st]
        if missing:
            raise KeyError(f"Trophic.load: state is missing {missing}")
        self.tone = None if st["tone"] is None else float(st["tone"])
        self.target = None if st["target"] is None else float(st["target"])
        self.phi_star = None if st["phi_star"] is None else float(st["phi_star"])
        self.phi = {k: float(v) for k, v in st["phi"].items()}
        self.u = {k: float(v) for k, v in st["u"].items()}
        self.adopted, self.n_updates = int(st["adopted"]), int(st["n_updates"])
        self.hunger, self.last_mode = float(st["hunger"]), str(st["last_mode"])
        gm = st.get("grown_mark")
        self.grown_mark = None if gm is None else int(gm)
        return True


def selftest() -> None:
    class D:
        pleasure_tonic, pain_tonic, boredom, fatigue = 0.123, 0.009, 0.80, 0.52
    t = Trophic()
    g = t.update({"A": (70.95e6, 82.35e6), "Vf": (20351, 20480), "P:radio": (28314, 40960)}, D)
    assert t.adopted == 1 and abs(t.phi_star - t.phi["total"]) < 1e-9, g
    assert t.cap_mult("Vf") == 0.0                     # 99.4% > PHI_MAX: no sprouting, no refusal
    assert t.theta_p_mult("Vf") > 1.0 > t.theta_p_mult("P:radio")
    assert t.cap_mult("P:radio") > 1.0
    tgt = t.tone_target(D.pleasure_tonic, D.pain_tonic, D.boredom, D.fatigue)
    assert abs(t._phi_star_of(tgt) - 0.84) < 0.03, t._phi_star_of(tgt)   # calibration claim
    for _ in range(200):
        t.update({"A": (70.95e6, 82.35e6)}, D)
    assert abs(t.tone - tgt) < 1e-3
    u = Trophic()
    assert u.load(t.state()) and u.state() == t.state()
    D.pleasure_tonic = 0.6                             # learning pays -> he wants more wire
    for _ in range(200):
        t.update({"A": (70.95e6, 82.35e6)}, D)
    assert t.phi_star > 0.9 and t.cap_mult("A") > 1.0
    print("trophic selftest OK:", t.gauges())


if __name__ == "__main__":
    selftest()
