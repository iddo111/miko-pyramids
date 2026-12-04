#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Circadian: the pure state machine that turns the calendar organ + his own fatigue into a
MODE for each step -- awake, asleep or rest -- and says which v3 sleep jobs run this step.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md section 11.5 as ruled by section 12.8
(CAL-1..CAL-4, CAL-11). 12.8 WINS over 11.5: 11.5's "WAKE_THR x 0.5 at night" is replaced by
the circadian HOLD below. Stdlib only. It never touches a model: the integrator calls
decide() once per step, BEFORE the step, and does what the returned dict says.

RULES (12.8)
  * Night onset stays HIS: he falls asleep only when fatigue >= SLEEP_THR; at night his
    fatigue rises NIGHT_FATIGUE (3x) faster. A child who is not tired at 23:00 stays awake.
  * HOLD (CAL-2): once asleep while `night`, waking needs fatigue < WAKE_THR AND not night.
    A daytime nap is a plain v3 sleep (wake at fatigue < WAKE_THR) -- nothing changes by day.
  * Ultradian cycles: every SLEEP_CYCLE_S (5400) calendar seconds of one sleep a new cycle
    starts; each cycle is one v3 sleep -- consolidate at its onset, replay every REPLAY_EVERY
    (8th) tick of the cycle, prune ONCE (at the cycle's end = the next cycle's onset, or the
    final wake). fast := slow ONLY at the final wake (do_final_wake).
  * REST = Shabbat / listed chag (CAL-3). ALLOWED: relax, consolidate (once at rest onset),
    sleep-style replay every REST_REPLAY_EVERY (64) rest steps (counted learn_replay), door
    LISTEN (predict + error, no P.learn), gist observe with store=False, touch=False.
    FORBIDDEN: learn_live, hand, will, protos, lp_pay, gist_store, self_edit, grow, prune.
  * Sleep PRE-EMPTS rest (sleep is rest); a sleep inside rest skips synaptic AND gist prunes
    (CAL-4) -- judged at the prune moment.
  * fatigue_mult = night_mult x rest_mult (3 x 0.5 on a Shabbat night), in the heartbeat.
  * SHABBAT_HUNGER [IDDO] is passed through as hunger_relief_mult on rest steps (1.0 = a heard
    window relieves hunger as usual, 0 = no feeding relief on Shabbat); 1.0 on other steps.
  * PACING (CAL-1): an EMA of awake seconds/step (note_awake_dt); a rest step or a HELD sleep
    step (hold, or sleep inside rest) returns pace_sleep_s = that EMA so the integrator
    time.sleep()s the remainder (pace_remainder(elapsed)). A daytime nap is not paced (v3).

AUTOSAVE: state()/load() carry every field; load() RAISES on a missing key.
"""
from __future__ import annotations

import math

DEFAULTS = {
    # all BEHAVIOUR (re-applied after load; the launch line wins over the checkpoint)
    "SLEEP_CYCLE_S": 5400.0,      # [IDDO/12.8] calendar seconds per ultradian cycle (90 min)
    "NIGHT_FATIGUE": 3.0,         # [IDDO/11.5] fatigue_rise x this while night
    "REST_FATIGUE": 0.5,          # [11.5] fatigue_rise x this while Shabbat
    "REPLAY_EVERY": 8,            # [8.5] a replay on every 8th sleeping tick of a cycle (= kita_v3.REPLAY_EVERY)
    "REST_REPLAY_EVERY": 64,      # [11.5] one sleep-style replay every 64 rest steps
    "CYCLE_REPLAY_TICKS": 0,      # 0 = replay every 8th tick for the WHOLE cycle (12.8 literal).
                                  # >0 caps replay to the first N ticks of each cycle (a v3 sleep is
                                  # ~(SLEEP_THR-WAKE_THR)*SLEEP_STEPS = 3750 ticks) -- see HANDOVER
    "SHABBAT_HUNGER": 1.0,        # [IDDO/12.8] hunger relief multiplier on rest steps
    "REST_PRUNE_EVERY": 0,        # GROWDRIVE/12.17: >0 = Shabbat healing -- a prune every N rest
                                  # steps AND the sleep prunes run on Shabbat too (0 = v4.0 CAL-4)
    "PACE_ALPHA": 0.01,           # EMA weight of one awake step's wall seconds
    "PACE_INIT_S": 1.0 / 80.0,    # pace before the first awake step was ever measured (~v2's 80 steps/s)
    "PACE_MAX_S": 0.5,            # a paced step never sleeps more than this (a stalled awake step
                                  # must not freeze his nights)
}

ALLOW_KEYS = ("learn_live", "hand", "will", "protos", "lp_pay", "gist_store", "self_edit",
              "grow", "prune", "listen", "gist_observe", "relax", "replay")

MODES = ("awake", "asleep", "rest")


def _allow(mode: str, in_rest: bool, rest_prune: bool = False) -> dict:
    if mode == "awake":
        return {k: True for k in ALLOW_KEYS}
    if mode == "rest":
        a = {k: False for k in ALLOW_KEYS}
        a.update(listen=True, gist_observe=True, relax=True, replay=True, prune=bool(rest_prune))
        return a
    # asleep: v3's sleep step -- no input, no learning but replay; the once-per-cycle prune
    a = {k: False for k in ALLOW_KEYS}
    a.update(replay=True, prune=(not in_rest) or bool(rest_prune))
    return a


class Circadian:
    """decide(cal_now, fatigue, sleep_thr, wake_thr, mode_now=None) -> decision dict."""

    STATE_KEYS = ("v", "mode", "hold", "rest_since", "cycle_t", "cycle_idx", "tick",
                  "rest_ticks", "sleep_t0", "ema_awake_s", "sleeps", "wakes", "cycles_total",
                  "rests", "rest_steps_total", "held_steps_total", "adopted", "last_t")

    def __init__(self, K: dict | None = None):
        k = dict(DEFAULTS)
        if K:
            unknown = set(K) - set(DEFAULTS)
            if unknown:
                raise KeyError(f"Circadian: unknown knob(s) {sorted(unknown)}")
            k.update(K)
        self.K = k
        self._apply_knobs()
        self.mode = "awake"
        self.hold = False
        self.rest_since: float | None = None
        self.cycle_t = 0.0          # calendar t of the current cycle's onset
        self.cycle_idx = 0          # cycles begun inside the current sleep (0 = the first)
        self.tick = 0               # sleeping ticks inside the current cycle
        self.rest_ticks = 0         # rest steps inside the current rest
        self.sleep_t0 = 0.0         # calendar t this sleep began
        self.ema_awake_s: float | None = None
        self.sleeps = self.wakes = self.cycles_total = self.rests = 0
        self.rest_steps_total = self.held_steps_total = self.adopted = 0
        self.last_t = 0.0
        self.last: dict = {}

    def _apply_knobs(self) -> None:
        K = self.K
        self.cycle_s = float(K["SLEEP_CYCLE_S"])
        if not self.cycle_s > 0:
            raise ValueError("SLEEP_CYCLE_S must be > 0")
        self.replay_every = max(1, int(K["REPLAY_EVERY"]))
        self.rest_replay_every = max(1, int(K["REST_REPLAY_EVERY"]))
        self.cycle_replay_ticks = int(K["CYCLE_REPLAY_TICKS"])
        self.rest_prune_every = max(0, int(K.get("REST_PRUNE_EVERY", 0)))

    # ---------------------------------------------------------------- pacing (CAL-1)
    def note_awake_dt(self, dt_s: float) -> None:
        """Call after every AWAKE step with its wall seconds."""
        dt_s = float(dt_s)
        if not (math.isfinite(dt_s) and dt_s > 0.0):
            return
        if self.ema_awake_s is None:
            self.ema_awake_s = dt_s
        else:
            self.ema_awake_s += float(self.K["PACE_ALPHA"]) * (dt_s - self.ema_awake_s)

    def pace_target_s(self) -> float:
        e = self.ema_awake_s if self.ema_awake_s is not None else float(self.K["PACE_INIT_S"])
        return min(float(self.K["PACE_MAX_S"]), e)

    def pace_remainder(self, elapsed_s: float, pace_sleep_s: float | None = None) -> float:
        """Seconds to time.sleep() after a paced step that already took elapsed_s."""
        p = self.last.get("pace_sleep_s", 0.0) if pace_sleep_s is None else float(pace_sleep_s)
        return max(0.0, p - float(elapsed_s))

    # ---------------------------------------------------------------- the decision
    def decide(self, cal_now: dict, fatigue: float, sleep_thr: float, wake_thr: float,
               mode_now: str | None = None) -> dict:
        """One call per step, BEFORE the step. `fatigue` is drives.fatigue after the previous
        tick. `mode_now` (optional) is the mode the integrator's body is actually in -- when it
        disagrees with this machine (e.g. inheriting a v3 checkpoint saved mid-sleep) the
        machine ADOPTS it (counted in `adopted`; an adopted sleep does not re-consolidate)."""
        K = self.K
        t = float(cal_now["t"])
        night = bool(cal_now["night"])
        shab = bool(cal_now["shabbat"])
        fatigue = float(fatigue)
        prev = self.mode
        events: list[str] = []
        cons = replay = prune = final = False

        if mode_now is not None and mode_now != self.mode:
            if mode_now not in MODES:
                raise ValueError(f"mode_now {mode_now!r}")
            self.adopted += 1
            events.append(f"adopt:{self.mode}->{mode_now}")
            if mode_now == "asleep":
                self.mode = "asleep"
                self.sleep_t0 = self.cycle_t = t
                self.cycle_idx, self.tick = 0, 0
                self.hold = night
            else:
                self.mode = "awake"   # rest/awake is re-derived from the calendar below
                self.hold = False

        # ---- asleep: continue, cycle, or wake
        if self.mode == "asleep":
            if night and not self.hold:
                self.hold = True
                events.append("hold_on")
            can_wake = fatigue < wake_thr and not (self.hold and night)
            if can_wake:
                prune = (not shab) or self.rest_prune_every > 0   # CAL-4 unless 12.17 healing
                final = True              # fast := slow, gist decay_strength, wake event
                self.wakes += 1
                self.hold = False
                self.mode = "rest" if shab else "awake"
                events.append("wake")
                if self.mode == "rest":
                    # waking INTO Shabbat: no extra consolidation, he just slept. A nap inside the
                    # same Shabbat does not start a new rest (rest_since/rest_ticks continue).
                    if self.rest_since is None:
                        self.rest_since = t
                        self.rest_ticks = 0
                        self.rests += 1
                        events.append("rest_onset")
                    else:
                        events.append("rest_resume")
                elif self.rest_since is not None:
                    self.rest_since = None    # he slept through havdalah
                    events.append("rest_end")
            else:
                if t - self.cycle_t >= self.cycle_s:
                    n = int((t - self.cycle_t) // self.cycle_s)
                    self.cycle_t += n * self.cycle_s     # a long outage yields ONE boundary
                    self.cycle_idx += 1
                    self.cycles_total += 1
                    self.tick = 0
                    prune = (not shab) or self.rest_prune_every > 0
                    cons = True
                    events.append("cycle")
                self.tick += 1
                replay = (self.tick % self.replay_every == 0) and (
                    self.cycle_replay_ticks <= 0 or self.tick <= self.cycle_replay_ticks)

        # ---- awake or rest (also the step right after a wake)
        if self.mode != "asleep":
            if not final and fatigue >= sleep_thr:
                # onset: his own fatigue decides, by day, by night and on Shabbat (sleep pre-empts rest)
                if self.mode == "rest":
                    events.append("rest_interrupted_by_sleep")
                self.mode = "asleep"
                self.sleep_t0 = self.cycle_t = t
                self.cycle_idx, self.tick = 0, 1
                self.hold = night
                self.sleeps += 1
                self.cycles_total += 1
                cons = True
                replay = (self.tick % self.replay_every == 0)
                events.append("sleep_onset" + ("+hold" if night else ""))
            elif shab:
                if self.mode != "rest" and self.rest_since is None:
                    self.mode = "rest"
                    self.rest_since = t
                    self.rest_ticks = 0
                    self.rests += 1
                    cons = True               # consolidation at candle-lighting (allowed: it is rest)
                    events.append("rest_onset")
                self.mode = "rest"
                self.rest_ticks += 1
                self.rest_steps_total += 1
                replay = (self.rest_ticks % self.rest_replay_every == 0)
                prune = self.rest_prune_every > 0 and self.rest_ticks % self.rest_prune_every == 0
            else:
                if self.rest_since is not None:
                    events.append("rest_end")
                    self.rest_since = None
                self.mode = "awake"

        mode = self.mode
        in_rest = shab
        night_mult = float(K["NIGHT_FATIGUE"]) if night else 1.0
        rest_mult = float(K["REST_FATIGUE"]) if shab else 1.0
        paced = (mode == "rest") or (mode == "asleep" and (self.hold or in_rest))
        if mode == "asleep" and paced:
            self.held_steps_total += 1
        allow = _allow(mode, in_rest, self.rest_prune_every > 0)
        if mode in ("asleep", "rest"):
            prune = prune and allow["prune"]
        dec = {
            "mode": mode, "prev_mode": prev,
            "sleeping": mode == "asleep",           # the drives.tick(sleeping=...) argument
            "fatigue_mult": night_mult * rest_mult, "night_mult": night_mult, "rest_mult": rest_mult,
            "do_consolidate_now": bool(cons),
            "do_replay_now": bool(replay),
            "do_prune_now": bool(prune),             # synaptic prune + gist prune, once per cycle
            "do_final_wake": bool(final),            # fast := slow, gist decay, wake event -- ONLY here
            "allow": allow,
            "hold": bool(self.hold),
            "hold_active": bool(mode == "asleep" and self.hold and night),  # = drives.tick(hold_sleep=)
            "in_rest": bool(in_rest),
            "cycle_idx": int(self.cycle_idx),
            "tick": int(self.tick),
            "pace_sleep_s": self.pace_target_s() if paced else 0.0,
            "hunger_relief_mult": float(K["SHABBAT_HUNGER"]) if mode == "rest" else 1.0,
            "events": events,
        }
        self.last_t = t
        self.last = dec
        return dec

    # ---------------------------------------------------------------- heartbeat
    def gauges(self) -> dict:
        d = self.last or {}
        return {"mode": self.mode, "hold": bool(self.hold), "cycle_idx": int(self.cycle_idx),
                "cycles_total": int(self.cycles_total), "sleeps": int(self.sleeps),
                "wakes": int(self.wakes), "rests": int(self.rests),
                "rest_steps_total": int(self.rest_steps_total),
                "held_steps_total": int(self.held_steps_total), "adopted": int(self.adopted),
                "fatigue_mult": float(d.get("fatigue_mult", 1.0)),
                "pace_ema_ms": None if self.ema_awake_s is None else round(1000.0 * self.ema_awake_s, 3),
                "rest_since": self.rest_since}

    # ---------------------------------------------------------------- persistence (AUTOSAVE)
    def state(self) -> dict:
        return {"v": 1, "mode": self.mode, "hold": bool(self.hold), "rest_since": self.rest_since,
                "cycle_t": float(self.cycle_t), "cycle_idx": int(self.cycle_idx),
                "tick": int(self.tick), "rest_ticks": int(self.rest_ticks),
                "sleep_t0": float(self.sleep_t0), "ema_awake_s": self.ema_awake_s,
                "sleeps": int(self.sleeps), "wakes": int(self.wakes),
                "cycles_total": int(self.cycles_total), "rests": int(self.rests),
                "rest_steps_total": int(self.rest_steps_total),
                "held_steps_total": int(self.held_steps_total), "adopted": int(self.adopted),
                "last_t": float(self.last_t),
                "knobs_at_save": dict(self.K)}      # a record only; knobs are BEHAVIOUR, not loaded

    def load(self, st: dict) -> None:
        missing = [k for k in self.STATE_KEYS if k not in st]
        if missing:
            raise KeyError(f"Circadian.load: missing key(s) {missing}")
        if st["mode"] not in MODES:
            raise ValueError(f"Circadian.load: mode {st['mode']!r}")
        self.mode = str(st["mode"])
        self.hold = bool(st["hold"])
        self.rest_since = None if st["rest_since"] is None else float(st["rest_since"])
        self.cycle_t = float(st["cycle_t"])
        self.cycle_idx = int(st["cycle_idx"])
        self.tick = int(st["tick"])
        self.rest_ticks = int(st["rest_ticks"])
        self.sleep_t0 = float(st["sleep_t0"])
        self.ema_awake_s = None if st["ema_awake_s"] is None else float(st["ema_awake_s"])
        self.sleeps = int(st["sleeps"])
        self.wakes = int(st["wakes"])
        self.cycles_total = int(st["cycles_total"])
        self.rests = int(st["rests"])
        self.rest_steps_total = int(st["rest_steps_total"])
        self.held_steps_total = int(st["held_steps_total"])
        self.adopted = int(st["adopted"])
        self.last_t = float(st["last_t"])
        self.last = {}
        self._apply_knobs()
