#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YIGAL v4 -- DRIVES (the body chemistry, now with a DRIVE TO GROW) and WILL (the stream
ALLOCATOR over 1 + DOOR_SLOTS = 9 streams).

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md -- section 8.4 (drives dynamics), 9.5 (arousal),
9.6 (hunger), 10.9(2) (the Will as allocator), 11.3 (growth drive), 11.13 (neurogenesis, drive
side), and 12.5 (growth drive exactly + the 164-d fixed-width interoception + the 9-way Will),
which WINS over 11.3. Rest/night hooks per 12.8 are EXPOSED here; the calendar is decided
elsewhere (alma_lang/calendar.py, the calendar lane).

WHAT IS BROKEN / KNOWN LIMITS, said before what works:
  * THE v3 WILL IS REBORN. The 62-d interoception and the 2-way (board|door) Will are GONE.
    `Will.load()` REFUSES a v3 state (n_in 62 / k 2 / no "will_v": 4). kita/kita_v3.py at md5
    7630ed5d still calls `interoception(door_lag, door_open)`, `Will(n_in=62, k=2)`,
    `will.choose(x, boredom=)` and `will.learn(mode, probs, r)` -- ALL FOUR BREAK until the
    integrator wires the v4 hooks (HANDOVER-drives-v4.md). kita/test_kita_v3.py is therefore
    RED against this file until integration. That is the cost of "the old path is gone".
  * `Drives.load()` now RAISES on a missing key (autosave law). A v3 drives checkpoint does
    not load; `Drives.upgrade_v3_state(st)` is the ONE explicit, named path that fills the v4
    fields with their BIRTH values (nothing silent). v3 was never live, so no child is lost.
  * GROWTH_SET: the module fallback 0.002 is the old taste value. The child reads constants_v3,
    which ships 0.02 (12.16.2: P2-cont measured kept_new/occupied 0.259 / 0.143, EMA 0.020, a
    fill transient) with the three effectors OFF (GROWTH_EXPLORE = GROWTH_W = GROWTH_G = 0) until
    the set-point is ruled from 24 h of his own life. The sensor and every gauge stay ON.
  * The growth sensor LAGS: 12.4 calls a slot KEPT only after 3 eligible prune checks
    (~27.6k steps). Before the first kept cohort exists the sensor has nothing to say; the
    newborn's growth_rate starts at GROWTH_RATE_INIT_FRAC * GROWTH_SET (default 0.5 ->
    growth_hunger 0.5 at birth, below the 0.6 neurogenesis threshold). This init is MY
    choice (the RELIEF_EMA_INIT precedent: a newborn is neither starved nor sated) -- the
    spec does not rule it. Say so if it is wrong.
  * Refractory masking and bouts: the Will masks a door that is in refractory. At BOUT=32
    and DOOR_REFRACTORY=640 a door is ACTIVE at a decision point only in the bout where its
    refractory has ended, so the Will sees each door in ~1 of 20 decisions. Whether the
    integrator masks per decision or per read is not this module's call; flagged.
  * `lp_z` is still in `tick()`'s signature and still drives nothing (v3 note, unchanged).
  * Drives believes every number handed to it. A lying LPBook or a lying synapse census
    produces a confident, wrong body.

MEASURED: see alma_lang/test_drives.py (its last test prints the numbers) and the handover.

THE HUNGER FORM IS NOT 8.4'S LITERAL TEXT (v3, unchanged, ratified by 9.6):
`h += HUNGER_RISE*(1-h) - HUNGER_FEED*relief*h`, bounded in (0,1) by its own arithmetic.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- imports that
# must work both as `alma_lang.drives` and as a bare module next to kita_v3.py.
_HERE = Path(__file__).resolve().parent            # .../alma-lang/alma_lang
_ROOT = _HERE.parent                               # .../alma-lang
for _p in (str(_ROOT), str(_ROOT / "kita")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:                                               # THE one source of truth for [IDDO] knobs
    from kita.constants_v3 import BEHAVIOUR, BIRTH
except Exception:                                  # pragma: no cover - kita/ on sys.path
    from constants_v3 import BEHAVIOUR, BIRTH      # type: ignore


# --------------------------------------------------------------------------- v4 knobs
# The growth knobs are NOT in constants_v3.py yet (the integrator owns that file). Until they
# are, these .get() defaults ARE the values; the handover lists each one with its class so the
# integrator can move it there. The moment constants_v3 carries a key, it wins.
def _K(name: str, default: float) -> float:
    return float(BEHAVIOUR.get(name, default))


#: BIRTH (12.5): the width of the door bank. A new door claims a free slot without a new birth.
DOOR_SLOTS = int(BIRTH.get("DOOR_SLOTS", 8))
#: streams = board + one per door slot
N_STREAMS = 1 + DOOR_SLOTS
#: per-slot block in the interoception: 10 lag tiles + 1 present bit
SLOT_W = 11
#: the fixed-width interoception (12.5). 164 at DOOR_SLOTS = 8.
INTERO_DIM = 75 + SLOT_W * DOOR_SLOTS + 1
#: the calendar dims [70:75) are a FIXED encoding: never adapted by Will.normalise
CAL_SLICE = slice(70, 75)
LAG_NORM = math.log1p(1e5)

if DOOR_SLOTS == 8:
    assert INTERO_DIM == 164, INTERO_DIM


# --------------------------------------------------------------------------- tiles
def tiles(x: float, n: int = 10) -> np.ndarray:
    """eran_zero.hunger_tiles WITHOUT its trailing 1.0 (spec 8.4: ONE bias, at the end).

    n gaussian bumps with centres linspace(0,1,n) and width 1/n. Returns float64 [n]."""
    c = np.linspace(0.0, 1.0, n)
    u = np.exp(-0.5 * ((float(x) - c) / (1.0 / n)) ** 2)
    return u


def _f(x, default: float = 0.0) -> float:
    """A number handed in by another organ, or `default` if it is not one. Nothing in the
    body may be poisoned by a nan arriving from the outside."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _require(st: dict, keys, who: str) -> None:
    """Autosave law: load() RAISES on a missing key, naming ALL of them at once."""
    missing = [k for k in keys if k not in st]
    if missing:
        raise KeyError("%s.load: checkpoint is missing %d key(s): %s"
                       % (who, len(missing), ", ".join(missing)))


# --------------------------------------------------------------------------- Drives
class Drives:
    """The slow chemistry. Levels in [0,1]; effectors for the next step.

    Five v3 levels (hunger, boredom, fatigue, pleasure_tonic, pain_tonic), per-region
    satiety, and the v4 GROWTH drive. Every sensor has an EFFECTOR (Iddo's law 3):
        hunger        -> eta_gain, and through the Will, the allocation
        boredom       -> explore_p and eta_gain
        fatigue       -> sleep_now (a MODE, not a choice)
        tonics        -> eta_gain (pain lowers it; pleasure deliberately does NOT raise it)
        satiety       -> appetite[r] (the antagonist of hunger)
        growth_hunger -> (a) explore_p += GROWTH_EXPLORE*growth_hunger
                         (b) the Will's per-stream pay (stream_growth_bonus())
                         (c) PHASIC pleasure/pain every step on the net growth ruler (12.5)
                         (11.13, --neurogenesis children only) wants_neurons() + the event pulse
    """

    #: BEHAVIOUR knobs (spec 8.2): re-applied after EVERY load (B1). No BIRTH knob is here.
    BEHAVIOUR_KNOBS = (
        "hunger_rise", "hunger_feed", "sat_rise", "sat_tau", "sat_depth", "bored_a",
        "relief_alpha", "fatigue_rise", "gap_coupling", "sleep_thr", "sleep_steps",
        "wake_thr", "tonic_alpha", "explore_max", "bored_door_gain", "eta_min", "eta_max",
        "relief_ema_init",
        # v4
        "growth_set", "tau_growth", "growth_explore", "growth_g", "growth_w",
        "growth_rate_init_frac", "neuro_hunger_thr", "neuro_pleasure", "shabbat_hunger",
        "fatigue_mult_max",
    )

    DRIVE_NAMES = ("hunger", "boredom", "fatigue", "pleasure_tonic", "pain_tonic")

    #: every key state() writes and load() demands. "drives_v" guards against a v3 state.
    STATE_KEYS = (
        "drives_v", "hunger", "boredom", "fatigue", "pleasure_tonic", "pain_tonic",
        "hunger_floor", "relief_board_ema", "satiety", "sleep_now", "sleeps",
        "sleep_steps_taken", "last_sleep_len", "steps", "attends", "board_steps",
        "door_steps", "sleep_ticks", "last_relief", "z_ema", "gap_ema",
        "low_stability_epochs", "relief_ema_init",
        # v4 growth
        "growth_rate", "growth_net_ema", "growth_events", "stream_growth_ema",
        "last_kept_new", "last_freed", "last_occupied", "neuro_events",
        # v4 rest / night
        "rest_ticks", "held_ticks", "last_fatigue_mult", "last_resting",
        "last_growth_pleasure", "last_growth_pain",
    )
    STATE_VERSION = 4

    def __init__(self,
                 hunger_rise: float = BEHAVIOUR["HUNGER_RISE"],      # [IDDO] per step
                 hunger_feed: float = BEHAVIOUR["HUNGER_FEED"],      # [IDDO] per attended step x relief
                 sat_rise: float = BEHAVIOUR["SAT_RISE"],            # [IDDO] per attend
                 sat_tau: float = BEHAVIOUR["SAT_TAU"],              # [IDDO] steps
                 sat_depth: float = BEHAVIOUR["SAT_DEPTH"],          # [IDDO] appetite floor = 1-sat_depth
                 bored_a: float = BEHAVIOUR["BORED_A"],              # [IDDO] per step
                 relief_alpha: float = BEHAVIOUR["RELIEF_ALPHA"],    # [IDDO] per board step
                 fatigue_rise: float = BEHAVIOUR["FATIGUE_RISE"],    # [IDDO] per awake step
                 gap_coupling: float = BEHAVIOUR["GAP_COUPLING"],    # [IDDO] unconsolidated -> tired
                 sleep_thr: float = BEHAVIOUR["SLEEP_THR"],          # [IDDO]
                 sleep_steps: float = BEHAVIOUR["SLEEP_STEPS"],      # [IDDO] steps of a full sleep
                 wake_thr: float = BEHAVIOUR["WAKE_THR"],            # [IDDO]
                 tonic_alpha: float = BEHAVIOUR["TONIC_ALPHA"],      # [IDDO]
                 explore_max: float = BEHAVIOUR["EXPLORE_MAX"],      # [IDDO]
                 bored_door_gain: float = BEHAVIOUR["BORED_DOOR_GAIN"],  # [IDDO] 0 = the radio does not bore him
                 eta_min: float = BEHAVIOUR["ETA_MIN"],              # [IDDO]
                 eta_max: float = BEHAVIOUR["ETA_MAX"],              # [IDDO]
                 relief_ema_init: float = BEHAVIOUR["RELIEF_EMA_INIT"],  # [IDDO] birth relief_board_ema (10.5)
                 # ---- v4: the growth drive (11.3 / 12.5). PROVISIONAL until P2 measures them.
                 growth_set: float = _K("GROWTH_SET", 0.002),        # [IDDO] kept-new / occupied per prune check
                 tau_growth: float = _K("TAU_GROWTH", 20.0),         # [IDDO] prune checks (EMA time constant)
                 growth_explore: float = _K("GROWTH_EXPLORE", 0.10),  # [IDDO] effector (a)
                 growth_g: float = _K("GROWTH_G", 0.05),             # [IDDO] effector (c), phasic, per step
                 growth_w: float = _K("GROWTH_W", 0.3),              # [IDDO] effector (b), Will pay per stream
                 growth_rate_init_frac: float = _K("GROWTH_RATE_INIT_FRAC", 0.5),  # birth growth_rate / GROWTH_SET
                 neuro_hunger_thr: float = _K("NEURO_HUNGER_THR", 0.6),  # [IDDO] 11.13 / 12.5
                 neuro_pleasure: float = _K("NEURO_PLEASURE", 0.2),  # [IDDO] 11.13: GROWTH_PLEASURE x 4
                 # ---- v4: rest / night (12.8) -- the calendar lane decides WHEN; this decides HOW MUCH
                 shabbat_hunger: float = _K("SHABBAT_HUNGER", 1.0),  # [IDDO] a heard window relieves hunger in rest
                 fatigue_mult_max: float = _K("FATIGUE_MULT_MAX", 10.0)):  # guard on the handed-in multiplier
        self.knobs = dict(
            hunger_rise=float(hunger_rise), hunger_feed=float(hunger_feed),
            sat_rise=float(sat_rise), sat_tau=float(sat_tau), sat_depth=float(sat_depth),
            bored_a=float(bored_a), relief_alpha=float(relief_alpha),
            fatigue_rise=float(fatigue_rise), gap_coupling=float(gap_coupling),
            sleep_thr=float(sleep_thr), sleep_steps=float(sleep_steps),
            wake_thr=float(wake_thr), tonic_alpha=float(tonic_alpha),
            explore_max=float(explore_max), bored_door_gain=float(bored_door_gain),
            eta_min=float(eta_min), eta_max=float(eta_max),
            relief_ema_init=float(relief_ema_init),
            growth_set=float(growth_set), tau_growth=float(tau_growth),
            growth_explore=float(growth_explore), growth_g=float(growth_g),
            growth_w=float(growth_w), growth_rate_init_frac=float(growth_rate_init_frac),
            neuro_hunger_thr=float(neuro_hunger_thr), neuro_pleasure=float(neuro_pleasure),
            shabbat_hunger=float(shabbat_hunger), fatigue_mult_max=float(fatigue_mult_max))
        self._apply_knobs()

        # ---- levels (all persisted, all clipped to [0,1] every tick)
        self.hunger = 0.0
        self.boredom = 0.0
        self.fatigue = 0.0
        self.pleasure_tonic = 0.0
        self.pain_tonic = 0.0
        self.satiety: dict = {}
        self.hunger_floor = 0.0
        self.relief_board_ema = self.relief_ema_init

        # ---- sleep state machine
        self.sleep_now = False
        self.sleeps = 0
        self.sleep_steps_taken = 0      # ticks spent inside the CURRENT sleep
        self.last_sleep_len = 0

        # ---- bookkeeping / gauges
        self.steps = 0
        self.attends = 0
        self.board_steps = 0
        self.door_steps = 0
        self.sleep_ticks = 0
        self.last_relief = 0.0
        self.last_region = None
        self.z_ema = 0.0
        self.gap_ema = 0.0
        self._low_stability_epochs = 0

        # ---- v4 growth (birth values; load() never overwrites a level with an init knob)
        self.growth_rate = self.growth_rate_init_frac * self.growth_set
        self.growth_net_ema = 0.0                       # EMA of (kept_new - freed)/occupied
        self.growth_events = 0
        self.stream_growth_ema = np.zeros(N_STREAMS)    # EMA of grown_s/occupied_s, per stream
        self.last_kept_new = 0.0
        self.last_freed = 0.0
        self.last_occupied = 0.0
        self.neuro_events = 0
        # ---- v4 rest / night
        self.rest_ticks = 0
        self.held_ticks = 0
        self.last_fatigue_mult = 1.0
        self.last_resting = False
        self.last_growth_pleasure = 0.0
        self.last_growth_pain = 0.0

    def _apply_knobs(self) -> None:
        """B1 pattern. Called by __init__ AND by load(): a resume runs the LAUNCH LINE's
        chemistry, never the checkpoint's."""
        k = self.knobs
        self.hunger_rise = k["hunger_rise"]
        self.hunger_feed = k["hunger_feed"]
        self.sat_rise = k["sat_rise"]
        self.sat_tau = max(1.0, k["sat_tau"])
        self.sat_depth = k["sat_depth"]
        self.bored_a = k["bored_a"]
        self.relief_alpha = k["relief_alpha"]
        self.fatigue_rise = k["fatigue_rise"]
        self.gap_coupling = k["gap_coupling"]
        self.sleep_thr = k["sleep_thr"]
        self.sleep_steps = max(1.0, k["sleep_steps"])
        self.wake_thr = k["wake_thr"]
        self.tonic_alpha = k["tonic_alpha"]
        self.explore_max = k["explore_max"]
        self.bored_door_gain = k["bored_door_gain"]
        self.relief_ema_init = k["relief_ema_init"]     # INIT only (10.5)
        self.eta_min = k["eta_min"]
        self.eta_max = k["eta_max"]
        # v4
        assert k["growth_set"] > 0.0, "GROWTH_SET must be > 0 (it is a divisor)"
        self.growth_set = k["growth_set"]
        self.tau_growth = max(1.0, k["tau_growth"])
        self.growth_explore = k["growth_explore"]
        self.growth_g = k["growth_g"]
        self.growth_w = k["growth_w"]
        self.growth_rate_init_frac = k["growth_rate_init_frac"]   # INIT only, like relief_ema_init
        self.neuro_hunger_thr = k["neuro_hunger_thr"]
        self.neuro_pleasure = k["neuro_pleasure"]
        self.shabbat_hunger = k["shabbat_hunger"]
        self.fatigue_mult_max = max(0.0, k["fatigue_mult_max"])

    # ------------------------------------------------------------------ the growth sensor
    @property
    def growth_hunger(self) -> float:
        """clip((GROWTH_SET - growth_rate)/GROWTH_SET, 0, 1): a brain that has stopped growing
        is hungry to grow (11.3). GROWDRIVE: when the trophic organ is on, ITS hunger (his wire
        occupancy below the set-point he chose) is the growth hunger (ext_hunger, set by the
        integrator at every prune check and at resume; not persisted here -- trophic is)."""
        eh = getattr(self, "ext_hunger", None)
        if eh is not None:
            return _clip01(float(eh))
        return _clip01((self.growth_set - self.growth_rate) / self.growth_set)

    def growth_signal(self) -> float:
        """The 12.5 ruler for effector (c): clip(net_rate/GROWTH_SET, -1, 1) with net_rate the
        EMA of (kept_new - freed)/occupied. Positive = growing, negative = shrinking."""
        return _clip(self.growth_net_ema / self.growth_set, -1.0, 1.0)

    def growth_event(self, kept_new, freed, occupied, per_stream: dict | None = None,
                     grown=None) -> dict:
        """Called by the integrator at EACH PRUNE CHECK (12.4: every PRUNE_EVERY awake steps and
        once per sleep after consolidate). NEVER called in rest (12.8: no grow, no prune).

        kept_new    slots that just became KEPT (passed 3 eligible checks unfreed), all organs
        freed       slots freed at this check, all organs
        occupied    occupied slots after the check, all organs
        per_stream  {stream_index: {"grown": g, "occupied": o}} (or (g, o) tuples), stream 0 =
                    board (A / V_f), 1..DOOR_SLOTS = the door in that slot (its predictor). A
                    stream missing from the dict keeps its EMA (no news is not bad news).

        growth_rate    = EMA(kept_new/max(1,occupied), TAU_GROWTH events)
        growth_net_ema = EMA((kept_new - freed)/max(1,occupied), TAU_GROWTH events)
        Returns the growth gauges."""
        kn = max(0.0, _f(kept_new))
        fr = max(0.0, _f(freed))
        oc = max(0.0, _f(occupied))
        a = 1.0 / self.tau_growth
        denom = max(1.0, oc)
        self.growth_rate += a * (kn / denom - self.growth_rate)
        # GROWDRIVE (v401-TURNOVER item 4): with `grown` the ruler is (grown - freed)/occ, which is
        # 0 at a steady state; (kept_new - freed) reads -freed_cohort/occ there (steady pain).
        gn = kn if grown is None else max(0.0, _f(grown))
        self.growth_net_ema += a * ((gn - fr) / denom - self.growth_net_ema)
        for s, v in (per_stream or {}).items():
            s = int(s)
            if not 0 <= s < N_STREAMS:
                raise IndexError("growth_event: stream %d outside [0, %d)" % (s, N_STREAMS))
            if isinstance(v, dict):
                g = _f(v.get("grown", v.get("kept_new", 0.0)))
                o = _f(v.get("occupied", 0.0))
            else:
                g, o = _f(v[0]), _f(v[1])
            self.stream_growth_ema[s] += a * (max(0.0, g) / max(1.0, o) - self.stream_growth_ema[s])
        self.growth_events += 1
        self.last_kept_new, self.last_freed, self.last_occupied = kn, fr, oc
        return {"growth_rate": self.growth_rate, "growth_hunger": self.growth_hunger,
                "growth_signal": self.growth_signal(), "growth_events": float(self.growth_events)}

    def stream_growth_bonus(self) -> np.ndarray:
        """Effector (b): per stream GROWTH_W * clip(EMA(grown_s/occupied_s)/GROWTH_SET, 0, 1),
        bounded in [0, GROWTH_W]. Handed to Will.learn() every bout."""
        return self.growth_w * np.clip(self.stream_growth_ema / self.growth_set, 0.0, 1.0)

    # ------------------------------------------------------------------ neurogenesis (11.13)
    def wants_neurons(self) -> bool:
        """The DRIVE half of 12.5's neurogenesis trigger: growth_hunger > NEURO_HUNGER_THR.
        The integrator ANDs it with the LP plateau (NEURO_PLATEAU epochs), the refractory and
        the box fence -- none of which live here. Only a --neurogenesis child asks."""
        return self.growth_hunger > self.neuro_hunger_thr

    def neurogenesis_event(self) -> float:
        """11.13: growing IS pleasure for him -- pleasure_tonic += NEURO_PLEASURE (= the spec's
        GROWTH_PLEASURE x 4 = 0.2), clipped. Applied to the TONIC, as 11.13 wrote it: a one-step
        PHASIC pulse of 0.2 would move the tonic by 1e-4 at TONIC_ALPHA 1/2000, i.e. nothing.
        Returns the new pleasure_tonic."""
        self.neuro_events += 1
        self.pleasure_tonic = _clip01(self.pleasure_tonic + self.neuro_pleasure)
        return self.pleasure_tonic

    # ------------------------------------------------------------------ the one step
    def tick(self, region, lp_z, novelty, pain_phasic, pleasure_phasic, gap, sleeping,
             learnable=None, fatigue_mult: float = 1.0, resting: bool = False,
             hold_sleep: bool = False) -> dict:
        """One life step of chemistry. Returns the EFFECTORS for the next step.

        region      the region attended this step (a tile id, or a door id) or None.
        lp_z        NOT USED (gauged as z_ema).
        novelty     GistMemory's novelty in [0,1].
        pain_phasic / pleasure_phasic   this step's LPBook pain and pleasure (0 in rest).
        gap         TwoBeadAssoc.gap() in [0,1].
        sleeping    True on a sleeping step.
        learnable   LPBook.learnable[region] in [0,1]; None -> 0.5.
        --- v4 hooks for the calendar lane (12.8). This module does NOT decide the calendar.
        fatigue_mult  multiplies the AWAKE fatigue rise (night x3, rest x0.5, night x rest).
                      Clipped to [0, FATIGUE_MULT_MAX]; the fall during sleep is untouched.
        resting       a REST step (Shabbat): nothing is attended -- no satiety, no boredom
                      relief -- but a heard window (region given) relieves hunger scaled by
                      SHABBAT_HUNGER. Sleep PRE-EMPTS rest: if sleeping, resting is ignored.
        hold_sleep    the circadian HOLD: while asleep, wake additionally needs NOT hold_sleep
                      (fatigue can sit at 0 inside the hold). The calendar sets it at night.
        """
        sleeping = bool(sleeping)
        resting = bool(resting) and not sleeping          # sleep IS rest (12.8)
        self.steps += 1
        nov = _clip01(_f(novelty))
        lrn = 0.5 if learnable is None else _clip01(_f(learnable, 0.5))
        gapv = _clip01(_f(gap))
        fm = _clip(_f(fatigue_mult, 1.0), 0.0, self.fatigue_mult_max)
        self.last_fatigue_mult = fm
        self.last_resting = resting
        self.gap_ema += 0.001 * (gapv - self.gap_ema)
        self.z_ema += 0.001 * (_f(lp_z) - self.z_ema)

        heard = (region is not None) and (not sleeping)
        attended = heard and not resting
        is_board = attended and (region != "door") and not str(region).startswith("door")
        relief = _clip01(0.5 * lrn + 0.5 * nov) if heard else 0.0
        self.last_relief = relief if attended else 0.0
        self.last_region = region if attended else None
        if attended:
            self.attends += 1
            if is_board:
                self.board_steps += 1
            else:
                self.door_steps += 1
        if sleeping:
            self.sleep_ticks += 1
        if resting:
            self.rest_ticks += 1

        # ---- hunger (bounded chemistry). In rest only a heard window feeds, x SHABBAT_HUNGER.
        h = self.hunger
        h += self.hunger_rise * (1.0 - h)
        if attended:
            h -= self.hunger_feed * relief * h
        elif resting and heard:
            h -= self.hunger_feed * self.shabbat_hunger * relief * h
        self.hunger = _clip01(h)

        # ---- boredom: set-point on how relieving the board has been lately.
        if is_board or (attended and self.bored_door_gain > 0.0):
            self.relief_board_ema += self.relief_alpha * (relief - self.relief_board_ema)
        self.relief_board_ema = _clip01(self.relief_board_ema)
        self.boredom = _clip01(
            self.boredom + self.bored_a * ((1.0 - self.relief_board_ema) - self.boredom))

        # ---- satiety
        if self.satiety:
            decay = 1.0 - 1.0 / self.sat_tau
            for r in self.satiety:
                self.satiety[r] *= decay
        if attended:
            self.satiety[region] = _clip01(self.satiety.get(region, 0.0) + self.sat_rise)

        # ---- fatigue and the sleep state machine (with the circadian hold)
        if sleeping:
            self.fatigue = _clip01(self.fatigue - 1.0 / self.sleep_steps)
            self.sleep_steps_taken += 1
        else:
            self.fatigue = _clip01(
                self.fatigue + fm * self.fatigue_rise * (1.0 + self.gap_coupling * gapv))
        if not self.sleep_now:
            if self.fatigue >= self.sleep_thr:
                self.sleep_now = True
                self.sleeps += 1
                self.sleep_steps_taken = 0
        else:
            if self.fatigue < self.wake_thr and not hold_sleep:
                self.sleep_now = False
                self.last_sleep_len = self.sleep_steps_taken
                self.sleep_steps_taken = 0
            elif self.fatigue < self.wake_thr:
                self.held_ticks += 1

        # ---- effector (c), 12.5: PHASIC growth pleasure / pain on the GROWTH_SET ruler,
        # every step (asleep and in rest too: the body's sense of its own growth persists
        # between prune checks; the EMA only moves at growth_event()).
        s = self.growth_signal()
        gp = self.growth_g * max(0.0, s)
        gn = self.growth_g * max(0.0, -s)
        self.last_growth_pleasure, self.last_growth_pain = gp, gn

        # ---- tonics
        self.pleasure_tonic = _clip01(
            self.pleasure_tonic + self.tonic_alpha * (_f(pleasure_phasic) + gp - self.pleasure_tonic))
        self.pain_tonic = _clip01(
            self.pain_tonic + self.tonic_alpha * (_f(pain_phasic) + gn - self.pain_tonic))

        return self.effectors(relief=self.last_relief, fed=bool(heard and relief > 0.0))

    # ------------------------------------------------------------------ effectors
    @property
    def h_eff(self) -> float:
        return max(self.hunger, self.hunger_floor)

    def appetite_of(self, region) -> float:
        s = self.satiety.get(region, 0.0) if region is not None else 0.0
        return 1.0 - self.sat_depth * s

    def appetite(self) -> dict:
        return {r: 1.0 - self.sat_depth * s for r, s in self.satiety.items()}

    def eta_gain(self) -> float:
        """clip(1 + 0.25*h_eff + 0.25*boredom - pain_tonic, ETA_MIN, ETA_MAX) (spec 9.5).
        Pleasure (incl. growth pleasure) deliberately absent; growth PAIN lowers it via the
        pain tonic."""
        g = 1.0 + 0.25 * self.h_eff + 0.25 * self.boredom - self.pain_tonic
        return min(self.eta_max, max(self.eta_min, g))

    def explore_p(self) -> float:
        """v3's EXPLORE_MAX*boredom, then effector (a): + GROWTH_EXPLORE*growth_hunger (11.3,
        after v3's clip). Bounded in [0, EXPLORE_MAX + GROWTH_EXPLORE] (0.3 shipped)."""
        v3 = _clip01(self.explore_max * self.boredom)
        return _clip01(v3 + self.growth_explore * self.growth_hunger)

    def dominant(self) -> str:
        vals = (self.h_eff, self.boredom, self.fatigue, self.pleasure_tonic, self.pain_tonic)
        return self.DRIVE_NAMES[int(np.argmax(vals))]

    def effectors(self, relief=None, fed=None) -> dict:
        return {
            "eta_gain": self.eta_gain(),
            "explore_p": self.explore_p(),
            "appetite": self.appetite(),
            "sleep_now": bool(self.sleep_now),
            "fed": bool(self.last_relief > 0.0 if fed is None else fed),
            "dominant": self.dominant(),
            "relief": float(self.last_relief if relief is None else relief),
            "growth_hunger": self.growth_hunger,
            "growth_pleasure": self.last_growth_pleasure,
            "growth_pain": self.last_growth_pain,
        }

    # ------------------------------------------------------------------ the dry-world door
    def note_stability(self, pay_stability, world_dry) -> dict:
        """v3, unchanged: hunger floored at 0.5 after 5 dry epochs in a dry world."""
        ps = _f(pay_stability, float("nan")) if pay_stability is not None else float("nan")
        if math.isfinite(ps):
            if ps < 0.1:
                self._low_stability_epochs += 1
            else:
                self._low_stability_epochs = 0
        self.hunger_floor = 0.5 if (self._low_stability_epochs >= 5 and bool(world_dry)) else 0.0
        return {"hunger_floor": self.hunger_floor, "h_eff": self.h_eff,
                "low_epochs": float(self._low_stability_epochs)}

    # ------------------------------------------------------------------ interoception
    def interoception(self, calendar: dict, doors: list) -> np.ndarray:
        """WILL's input. EXACTLY INTERO_DIM = 164 dims (DOOR_SLOTS = 8), FIXED WIDTH (12.5):

            index       width  content
            [  0: 10)   10     tiles(h_eff)                       -- 8.4
            [ 10: 20)   10     tiles(boredom)                     -- 8.4
            [ 20: 30)   10     tiles(fatigue)                     -- 8.4
            [ 30: 40)   10     tiles(pleasure_tonic)              -- 8.4
            [ 40: 50)   10     tiles(pain_tonic)                  -- 8.4
            [ 50: 60)   10     tiles(growth_hunger)
            [ 60: 70)   10     tiles(clip(growth_rate/GROWTH_SET, 0, 1))
            [ 70]        1     sin(2 pi tod_frac)                 -- FIXED (Will: adapt=False)
            [ 71]        1     cos(2 pi tod_frac)                 -- FIXED
            [ 72]        1     sin(2 pi tow_frac)                 -- FIXED
            [ 73]        1     cos(2 pi tow_frac)                 -- FIXED
            [ 74]        1     clip(hours_since_shabbat/168,0,1)  -- FIXED
            [ 75 + 11*i : 85 + 11*i)  10   slot i (i = 0..7 = stream i+1):
                               tiles(clip(log1p(lag_steps)/log1p(1e5), 0, 1)); zeros if absent
            [ 85 + 11*i]           1   slot i present bit
                        (slot 0 = [75:86), slot 7 = [152:163))
            [163]        1     bias 1.0

        calendar: dict with tod_frac, tow_frac in [0,1), hours_since_shabbat >= 0 (night and
                  shabbat may be present; they are NOT encoded separately -- 12.5's layout
                  carries them through tod/tow/hours_since_shabbat).
        doors:    list of <= DOOR_SLOTS dicts, list index = slot, each {present, lag_steps,
                  open, in_refractory} (open / in_refractory feed Will's MASK, not this vector).
                  None or a missing slot = absent.
        No label of any kind enters here (Iddo's label law): no door id, name or title.
        The v3 signature interoception(door_lag, door_open) is GONE and raises TypeError."""
        if calendar is not None and not isinstance(calendar, dict):
            raise TypeError("interoception(calendar: dict, doors: list) -- the v3 "
                            "(door_lag, door_open) signature is gone (v4 Will is reborn)")
        if doors is not None and not isinstance(doors, (list, tuple)):
            raise TypeError("interoception: doors must be a list of slot dicts")
        if doors is None:
            doors = []
        if len(doors) > DOOR_SLOTS:
            raise ValueError("interoception: %d doors > DOOR_SLOTS %d" % (len(doors), DOOR_SLOTS))
        cal = calendar or {}
        tod = _f(cal.get("tod_frac", 0.0))
        tow = _f(cal.get("tow_frac", 0.0))
        hss = _clip01(max(0.0, _f(cal.get("hours_since_shabbat", 0.0))) / 168.0)
        parts = [
            tiles(self.h_eff, 10), tiles(self.boredom, 10), tiles(self.fatigue, 10),
            tiles(self.pleasure_tonic, 10), tiles(self.pain_tonic, 10),
            tiles(self.growth_hunger, 10),
            tiles(_clip01(self.growth_rate / self.growth_set), 10),
            np.array([math.sin(2 * math.pi * tod), math.cos(2 * math.pi * tod),
                      math.sin(2 * math.pi * tow), math.cos(2 * math.pi * tow), hss]),
        ]
        for i in range(DOOR_SLOTS):
            d = doors[i] if i < len(doors) else None
            if d and d.get("present", False):
                lag = max(0.0, _f(d.get("lag_steps", 0.0)))
                parts.append(tiles(_clip01(math.log1p(lag) / LAG_NORM), 10))
                parts.append(np.array([1.0]))
            else:
                parts.append(np.zeros(SLOT_W))
        parts.append(np.array([1.0]))
        x = np.concatenate(parts)
        assert x.shape == (INTERO_DIM,), "interoception must be %d dims, got %r" % (INTERO_DIM, x.shape)
        return x

    @staticmethod
    def stream_mask(doors: list, board_active: bool = True) -> np.ndarray:
        """The Will's ACTIVE mask over N_STREAMS: stream 0 = board (board_active), stream i+1 =
        door slot i, active iff present AND open AND NOT in_refractory (12.5)."""
        m = np.zeros(N_STREAMS, dtype=bool)
        m[0] = bool(board_active)
        for i, d in enumerate((doors or [])[:DOOR_SLOTS]):
            if d and d.get("present", False) and d.get("open", False) \
                    and not d.get("in_refractory", False):
                m[i + 1] = True
        return m

    # ------------------------------------------------------------------ gauges
    def gauges(self) -> dict:
        sat = list(self.satiety.values())
        app = [1.0 - self.sat_depth * s for s in sat]
        g = {
            "hunger": self.hunger, "h_eff": self.h_eff, "hunger_floor": self.hunger_floor,
            "boredom": self.boredom, "fatigue": self.fatigue,
            "pleasure_tonic": self.pleasure_tonic, "pain_tonic": self.pain_tonic,
            "relief_board_ema": self.relief_board_ema, "relief": self.last_relief,
            "eta_gain": self.eta_gain(), "explore_p": self.explore_p(),
            "sleep_now": 1.0 if self.sleep_now else 0.0, "sleeps": float(self.sleeps),
            "last_sleep_len": float(self.last_sleep_len),
            "satiety_mean": float(np.mean(sat)) if sat else 0.0,
            "satiety_max": float(np.max(sat)) if sat else 0.0,
            "appetite_mean": float(np.mean(app)) if app else 1.0,
            "appetite_min": float(np.min(app)) if app else 1.0,
            "n_regions": float(len(self.satiety)),
            "steps": float(self.steps), "attends": float(self.attends),
            "board_steps": float(self.board_steps), "door_steps": float(self.door_steps),
            "sleep_ticks": float(self.sleep_ticks),
            "z_ema": self.z_ema, "gap_ema": self.gap_ema,
            "low_stability_epochs": float(self._low_stability_epochs),
            # v4
            "growth_rate": float(self.growth_rate), "growth_hunger": self.growth_hunger,
            "growth_signal": self.growth_signal(), "growth_net_ema": float(self.growth_net_ema),
            "growth_events": float(self.growth_events),
            "growth_pleasure": float(self.last_growth_pleasure),
            "growth_pain": float(self.last_growth_pain),
            "growth_set": float(self.growth_set),
            "neuro_events": float(self.neuro_events),
            "rest_ticks": float(self.rest_ticks), "held_ticks": float(self.held_ticks),
            "fatigue_mult": float(self.last_fatigue_mult),
            "resting": 1.0 if self.last_resting else 0.0,
        }
        for s in range(N_STREAMS):
            g["stream_growth_%d" % s] = float(self.stream_growth_ema[s])
        for k, v in g.items():
            assert math.isfinite(v), "Drives.gauges: %s is not finite (%r)" % (k, v)
        for name in ("hunger", "boredom", "fatigue", "pleasure_tonic", "pain_tonic", "growth_hunger"):
            assert 0.0 <= g[name] <= 1.0, "%s left [0,1]: %r" % (name, g[name])
        return g

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {
            "drives_v": int(self.STATE_VERSION),
            "hunger": float(self.hunger), "boredom": float(self.boredom),
            "fatigue": float(self.fatigue), "pleasure_tonic": float(self.pleasure_tonic),
            "pain_tonic": float(self.pain_tonic), "hunger_floor": float(self.hunger_floor),
            "relief_board_ema": float(self.relief_board_ema),
            "satiety": dict(self.satiety),                      # COPIED
            "sleep_now": bool(self.sleep_now), "sleeps": int(self.sleeps),
            "sleep_steps_taken": int(self.sleep_steps_taken),
            "last_sleep_len": int(self.last_sleep_len),
            "steps": int(self.steps), "attends": int(self.attends),
            "board_steps": int(self.board_steps), "door_steps": int(self.door_steps),
            "sleep_ticks": int(self.sleep_ticks),
            "last_relief": float(self.last_relief),
            "z_ema": float(self.z_ema), "gap_ema": float(self.gap_ema),
            "low_stability_epochs": int(self._low_stability_epochs),
            "relief_ema_init": float(self.relief_ema_init),
            # v4
            "growth_rate": float(self.growth_rate),
            "growth_net_ema": float(self.growth_net_ema),
            "growth_events": int(self.growth_events),
            "stream_growth_ema": [float(v) for v in self.stream_growth_ema],   # COPIED, json-safe
            "last_kept_new": float(self.last_kept_new), "last_freed": float(self.last_freed),
            "last_occupied": float(self.last_occupied),
            "neuro_events": int(self.neuro_events),
            "rest_ticks": int(self.rest_ticks), "held_ticks": int(self.held_ticks),
            "last_fatigue_mult": float(self.last_fatigue_mult),
            "last_resting": bool(self.last_resting),
            "last_growth_pleasure": float(self.last_growth_pleasure),
            "last_growth_pain": float(self.last_growth_pain),
        }

    def load(self, st: dict) -> None:
        """RAISES on any missing key (autosave law) and on a non-v4 state."""
        _require(st, self.STATE_KEYS, "Drives")
        if int(st["drives_v"]) != self.STATE_VERSION:
            raise ValueError("Drives.load: state version %r, this is v%d (use upgrade_v3_state "
                             "explicitly if a v3 state must be carried)" % (st["drives_v"], self.STATE_VERSION))
        sg = np.array(st["stream_growth_ema"], dtype=float, copy=True).reshape(-1)
        if sg.shape != (N_STREAMS,):
            raise ValueError("Drives.load: stream_growth_ema has %d streams, this body has %d"
                             % (sg.size, N_STREAMS))
        self.hunger = float(st["hunger"])
        self.boredom = float(st["boredom"])
        self.fatigue = float(st["fatigue"])
        self.pleasure_tonic = float(st["pleasure_tonic"])
        self.pain_tonic = float(st["pain_tonic"])
        self.hunger_floor = float(st["hunger_floor"])
        self.relief_board_ema = float(st["relief_board_ema"])
        self.satiety = {str(k): float(v) for k, v in dict(st["satiety"]).items()}  # COPIED
        self.sleep_now = bool(st["sleep_now"])
        self.sleeps = int(st["sleeps"])
        self.sleep_steps_taken = int(st["sleep_steps_taken"])
        self.last_sleep_len = int(st["last_sleep_len"])
        self.steps = int(st["steps"])
        self.attends = int(st["attends"])
        self.board_steps = int(st["board_steps"])
        self.door_steps = int(st["door_steps"])
        self.sleep_ticks = int(st["sleep_ticks"])
        self.last_relief = float(st["last_relief"])
        self.z_ema = float(st["z_ema"])
        self.gap_ema = float(st["gap_ema"])
        self._low_stability_epochs = int(st["low_stability_epochs"])
        # relief_ema_init is NOT read back (10.5): a launch-line INIT knob, not a level.
        self.growth_rate = float(st["growth_rate"])
        self.growth_net_ema = float(st["growth_net_ema"])
        self.growth_events = int(st["growth_events"])
        self.stream_growth_ema = sg
        self.last_kept_new = float(st["last_kept_new"])
        self.last_freed = float(st["last_freed"])
        self.last_occupied = float(st["last_occupied"])
        self.neuro_events = int(st["neuro_events"])
        self.rest_ticks = int(st["rest_ticks"])
        self.held_ticks = int(st["held_ticks"])
        self.last_fatigue_mult = float(st["last_fatigue_mult"])
        self.last_resting = bool(st["last_resting"])
        self.last_growth_pleasure = float(st["last_growth_pleasure"])
        self.last_growth_pain = float(st["last_growth_pain"])
        self.last_region = None
        self._apply_knobs()          # the launch line wins, every run (B1)

    def upgrade_v3_state(self, st: dict) -> dict:
        """The ONE explicit path from a v3 drives state: returns a COPY with every v4 field at
        THIS body's birth value and drives_v = 4. Never called by load(). v3 was never live."""
        out = Drives(**self.knobs).state()
        for k, v in st.items():
            if k in out and k != "drives_v":
                out[k] = dict(v) if isinstance(v, dict) else v
        out["drives_v"] = self.STATE_VERSION
        return out


# --------------------------------------------------------------------------- Will
class Will:
    """The ALLOCATOR over N_STREAMS = 1 + DOOR_SLOTS = 9 streams (10.9(2) generalised by 11.3 /
    12.5). REBORN at v4: nothing of the v3 Will is inherited (it was never live).

    Built from eran_zero.Pool (softmax units, three-factor ADVANTAGE rule, his own running
    normalisation), with these v4 changes:
      1. `allocate(x, active)` -> (p, g). Softmax over the ACTIVE streams only (absent / closed
         / in-refractory slots are MASKED to p = 0). P_FLOOR is spread over the active streams
         as a mixture: p_s = P_FLOOR + (1 - M*P_FLOOR)*q_s for the M active streams, exact.
      2. EMPHASIS (the effector): g_s = clip(0.5 + 0.5*(1+N_active)*p_s, 0.55, 1.45) with
         N_active = active DOORS (so 1+N_active = M active streams when the board is active):
         uniform p -> g = 1.0 for any N. An INACTIVE stream gets g = 1.0 (neutral), never 0:
         emphasis, never exclusion (10.9). When the board itself is inactive the formula uses
         M directly (0.5 + 0.5*M*p_s), which is the same thing.
      3. `learn(probs, v, growth_bonus)` once per BOUT with the realised pay of every stream
         (NaN / None = that stream did not pay this bout: it is left out, 10.9(2) "learn from
         the board alone"). The rule is Pool's per-sample update taken IN EXPECTATION over the
         streams that paid: elig = sum_{s paid} q_s * d_s * (e_s - q), d_s = v_s + bonus_s - rbar.
         When every active stream paid this is exactly the softmax policy gradient of E_q[v]
         (rbar cancels); when only one paid it is Pool's rule weighted by q_s.
      4. Calendar dims [70:75) are NEVER adapted by normalise (mu 0, var 1 frozen: z = raw).
         The dims of an ABSENT door slot are not adapted either (read from x's present bit):
         a slot that never varied would otherwise decay var -> 0 and blow the first real lag
         up to the +-6 clip when a door claims it.
    No rng: the allocator draws nothing (v3's sampled choose() is retired with the 2-way Will).
    """

    BEHAVIOUR_KNOBS = ("eta", "wd", "beta", "temp", "p_floor", "bored_door_gain",
                       "g_min", "g_max")
    STATE_KEYS = ("will_v", "W", "b", "mu", "var", "nseen", "rbar", "p_stream_ema",
                  "p_last", "active_last", "decisions", "learns", "n_in", "k", "seed", "z", "q")
    STATE_VERSION = 4

    def __init__(self, n_in: int = INTERO_DIM, k: int = N_STREAMS, eta: float = 0.05,
                 wd: float = 2e-5, beta: float = 0.01, temp: float = 1.0, seed: int = 0,
                 p_floor: float = BEHAVIOUR["P_FLOOR"],                  # [IDDO]
                 bored_door_gain: float = BEHAVIOUR["BORED_DOOR_GAIN"],  # [IDDO]
                 g_min: float = _K("EMPH_MIN", 0.55), g_max: float = _K("EMPH_MAX", 1.45),
                 p_alpha: float = 0.01):
        # ---- BIRTH / structural
        self.n_in, self.k = int(n_in), int(k)
        assert self.n_in == INTERO_DIM, "v4 Will is born with n_in=%d, got %d" % (INTERO_DIM, self.n_in)
        assert self.k == N_STREAMS, "v4 Will is born with k=%d streams, got %d" % (N_STREAMS, self.k)
        self.seed = int(seed)
        self.p_alpha = float(p_alpha)
        self.fixed = np.zeros(self.n_in, dtype=bool)
        self.fixed[CAL_SLICE] = True

        self.W = np.zeros((self.k, self.n_in))
        self.b = np.zeros(self.k)
        self.mu = np.zeros(self.n_in)
        self.var = np.ones(self.n_in)
        self.nseen = 0.0
        self.rbar = 0.0
        self.heat = 0.0
        self.p_stream_ema = np.zeros(self.k)
        self.p_stream_ema[0] = 1.0
        self.p_last = np.zeros(self.k)
        self.active_last = np.zeros(self.k, dtype=bool)
        self.decisions = 0
        self.learns = 0
        self._z = None
        self._q = None

        self.knobs = dict(eta=float(eta), wd=float(wd), beta=float(beta), temp=float(temp),
                          p_floor=float(p_floor), bored_door_gain=float(bored_door_gain),
                          g_min=float(g_min), g_max=float(g_max))
        self._apply_knobs()

    def _apply_knobs(self) -> None:
        k = self.knobs
        self.eta, self.wd, self.beta, self.temp = k["eta"], k["wd"], k["beta"], k["temp"]
        self.p_floor = k["p_floor"]
        self.bored_door_gain = k["bored_door_gain"]
        self.g_min, self.g_max = k["g_min"], k["g_max"]
        assert 0.0 <= self.p_floor and self.k * self.p_floor < 1.0, \
            "P_FLOOR %r cannot be met by %d streams" % (self.p_floor, self.k)
        assert self.g_min <= 1.0 <= self.g_max

    # ------------------------------------------------------------------ normalisation
    def adapt_mask(self, phi: np.ndarray) -> np.ndarray:
        """dims that normalise() may adapt: not the calendar, not an absent door slot."""
        m = ~self.fixed
        for i in range(DOOR_SLOTS):
            lo = 75 + SLOT_W * i
            if phi[lo + SLOT_W - 1] < 0.5:           # present bit off
                m[lo:lo + SLOT_W] = False
        return m

    def normalise(self, phi: np.ndarray, adapt: bool = True) -> np.ndarray:
        """Pool.normalise, except the fixed dims (calendar) and absent-slot dims never adapt."""
        phi = np.asarray(phi, dtype=float).reshape(-1)
        if adapt:
            self.nseen += 1.0
            a = max(0.002, 1.0 / self.nseen)
            m = self.adapt_mask(phi)
            d = phi - self.mu
            self.mu[m] += a * d[m]
            self.var[m] += a * (d[m] * d[m] - self.var[m])
        z = (phi - self.mu) / np.sqrt(self.var + 1e-6)
        return np.clip(z, -6.0, 6.0)

    # ------------------------------------------------------------------ the allocation
    def _bias(self, boredom: float) -> np.ndarray:
        """BORED_DOOR_GAIN*boredom on every DOOR unit; exactly zeros at the shipped 0.0."""
        bias = np.zeros(self.k)
        if self.bored_door_gain != 0.0:
            bias[1:] = self.bored_door_gain * _clip01(_f(boredom))
        return bias

    def probs(self, z: np.ndarray, active, boredom: float = 0.0):
        """-> (p, q): p floored mixture over active streams, q the plain masked softmax.
        Inactive streams: p = q = 0 exactly. Sum of p over active = 1."""
        act = np.asarray(active, dtype=bool).reshape(-1)
        assert act.shape == (self.k,), "active mask must have %d entries" % self.k
        q = np.zeros(self.k)
        p = np.zeros(self.k)
        M = int(act.sum())
        if M == 0:
            return p, q
        g = (self.W @ z + self.b + self._bias(boredom)) / (self.temp + self.heat)
        ga = g[act]
        ga = ga - ga.max()
        e = np.exp(ga)
        q[act] = e / e.sum()
        p[act] = self.p_floor + (1.0 - M * self.p_floor) * q[act]
        return p, q

    def emphasis(self, p, active) -> np.ndarray:
        """g_s = clip(0.5 + 0.5*M*p_s, G_MIN, G_MAX) for active streams (M = number of active
        streams = 1 + N_active doors), 1.0 for inactive. Uniform p -> 1.0 exactly."""
        act = np.asarray(active, dtype=bool).reshape(-1)
        M = int(act.sum())
        g = np.ones(self.k)
        if M:
            g[act] = np.clip(0.5 + 0.5 * M * np.asarray(p, dtype=float)[act], self.g_min, self.g_max)
        return g

    def allocate(self, x, active, boredom: float = 0.0, adapt: bool = True):
        """-> (p[k], g[k]). Stores z and q for learn(). Call once per bout (decision point)."""
        phi = np.asarray(x, dtype=float).reshape(-1)
        assert phi.size == self.n_in, \
            "Will was born with n_in=%d, interoception handed it %d" % (self.n_in, phi.size)
        act = np.asarray(active, dtype=bool).reshape(-1)
        z = self.normalise(phi, adapt=adapt)
        p, q = self.probs(z, act, boredom=boredom)
        self._z, self._q = z, q
        self.p_last = p.copy()
        self.active_last = act.copy()
        self.decisions += 1
        self.p_stream_ema += self.p_alpha * (p - self.p_stream_ema)
        return p, self.emphasis(p, act)

    def learn(self, probs, v, growth_bonus=None) -> np.ndarray:
        """Once per bout. v[k]: realised pay per stream (NaN/None = did not pay this bout).
        growth_bonus[k]: Drives.stream_growth_bonus() (effector b), added to PAID streams only.
        Uses the z / q / active mask stored by the last allocate(). Returns d[k] (0 unpaid)."""
        d_out = np.zeros(self.k)
        if self._z is None or self._q is None:
            return d_out
        vv = np.array([_f(t, float("nan")) if t is not None else float("nan") for t in
                       np.asarray(v, dtype=object).reshape(-1)], dtype=float)
        assert vv.shape == (self.k,), "v must have %d entries" % self.k
        act = self.active_last
        paid = act & np.isfinite(vv)
        if not paid.any():
            return d_out
        bonus = np.zeros(self.k) if growth_bonus is None else \
            np.nan_to_num(np.asarray(growth_bonus, dtype=float).reshape(-1), nan=0.0)
        assert bonus.shape == (self.k,)
        r = np.where(paid, vv + bonus, 0.0)
        # q from the probs the caller used (the floored mixture inverted on the active set)
        p = np.asarray(probs, dtype=float).reshape(-1)
        M = int(act.sum())
        c = 1.0 - M * self.p_floor
        q = np.zeros(self.k)
        q[act] = (p[act] - self.p_floor) / c
        wq = q * paid
        wsum = float(wq.sum())
        r_mean = float((wq * r).sum() / wsum) if wsum > 0 else float(r[paid].mean())
        d = np.where(paid, r - self.rbar, 0.0)
        self.rbar += self.beta * (r_mean - self.rbar)
        # elig = sum_{s paid} q_s d_s (e_s - q) = (q*d) - q * sum(q*d)
        qd = wq * d
        elig = qd - q * float(qd.sum())
        self.W += self.eta * np.outer(elig, self._z) - self.eta * self.wd * self.W
        self.b += self.eta * elig
        self.learns += 1
        d_out[:] = d
        return d_out

    # ------------------------------------------------------------------ gauges
    @property
    def p_door_ema(self) -> float:
        """Total probability on the doors (1 - p_board), EMA -- the v3 heartbeat key's meaning."""
        return float(self.p_stream_ema[1:].sum())

    def will_context_ratio(self) -> float:
        """9.2: absb/absW (>> 2 means the bias, not the interoception, steers)."""
        absW = float(np.mean(np.abs(self.W)))
        absb = float(np.mean(np.abs(self.b)))
        return absb / absW if absW > 1e-12 else (0.0 if absb <= 1e-12 else 1e6)

    def gauges(self) -> dict:
        g = {
            "p_door_ema": self.p_door_ema, "rbar": float(self.rbar),
            "absW": float(np.mean(np.abs(self.W))), "absb": float(np.mean(np.abs(self.b))),
            "will_context_ratio": float(self.will_context_ratio()),
            "N_active": float(max(0, int(self.active_last[1:].sum()))),
            "M_active": float(int(self.active_last.sum())),
            "nseen": float(self.nseen), "decisions": float(self.decisions),
            "learns": float(self.learns), "n_in": float(self.n_in), "k": float(self.k),
            "p_floor": float(self.p_floor),
        }
        for s in range(self.k):
            g["p_stream_%d" % s] = float(self.p_last[s])
            g["p_stream_ema_%d" % s] = float(self.p_stream_ema[s])
        for k, v in g.items():
            assert math.isfinite(v), "Will.gauges: %s is not finite (%r)" % (k, v)
        return g

    def p_stream(self) -> list:
        """the heartbeat's p_stream[9]: the last allocation."""
        return [float(v) for v in self.p_last]

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {
            "will_v": int(self.STATE_VERSION),
            "W": np.array(self.W, copy=True), "b": np.array(self.b, copy=True),
            "mu": np.array(self.mu, copy=True), "var": np.array(self.var, copy=True),
            "nseen": float(self.nseen), "rbar": float(self.rbar),
            "p_stream_ema": np.array(self.p_stream_ema, copy=True),
            "p_last": np.array(self.p_last, copy=True),
            "active_last": np.array(self.active_last, copy=True),
            "decisions": int(self.decisions), "learns": int(self.learns),
            "n_in": int(self.n_in), "k": int(self.k), "seed": int(self.seed),
            "z": None if self._z is None else np.array(self._z, copy=True),
            "q": None if self._q is None else np.array(self._q, copy=True),
        }

    def load(self, st: dict) -> bool:
        """RAISES on a missing key, on a v3 state, and on a shape mismatch. Every array is
        COPIED. Returns True (no rng to restore: the allocator draws nothing)."""
        _require(st, self.STATE_KEYS, "Will")
        if int(st["will_v"]) != self.STATE_VERSION:
            raise ValueError("Will.load: state version %r -- the v3 Will is NOT inherited (11.3)"
                             % (st["will_v"],))
        W = np.asarray(st["W"])
        if W.shape != (self.k, self.n_in) or int(st["n_in"]) != self.n_in or int(st["k"]) != self.k:
            raise ValueError("Will checkpoint is %r, this Will is (%d,%d)" % (W.shape, self.k, self.n_in))
        self.W = np.array(W, dtype=float, copy=True)
        self.b = np.array(np.asarray(st["b"]), dtype=float, copy=True)
        self.mu = np.array(np.asarray(st["mu"]), dtype=float, copy=True)
        self.var = np.array(np.asarray(st["var"]), dtype=float, copy=True)
        self.nseen = float(st["nseen"])
        self.rbar = float(st["rbar"])
        self.p_stream_ema = np.array(np.asarray(st["p_stream_ema"]), dtype=float, copy=True)
        self.p_last = np.array(np.asarray(st["p_last"]), dtype=float, copy=True)
        self.active_last = np.array(np.asarray(st["active_last"]), dtype=bool, copy=True)
        self.decisions = int(st["decisions"])
        self.learns = int(st["learns"])
        z, q = st["z"], st["q"]
        self._z = None if z is None else np.array(np.asarray(z), dtype=float, copy=True)
        self._q = None if q is None else np.array(np.asarray(q), dtype=float, copy=True)
        self._apply_knobs()                                      # the launch line wins (B1)
        return True


# --------------------------------------------------------------------------- selftest
def selftest() -> None:
    """Fast (< 1 s) smoke of the contract. The real evidence is alma_lang/test_drives.py."""
    assert tiles(0.0, 10).shape == (10,)
    d = Drives()
    assert abs(d.eta_gain() - 1.0) < 1e-12, "eta_gain must be exactly 1.0 at birth"
    e = d.tick("a", 0.0, 0.3, 0.0, 0.0, 0.0, False, learnable=0.5)
    assert set(e) == {"eta_gain", "explore_p", "appetite", "sleep_now", "fed", "dominant",
                      "relief", "growth_hunger", "growth_pleasure", "growth_pain"}
    cal = {"tod_frac": 0.3, "tow_frac": 0.5, "hours_since_shabbat": 30.0}
    doors = [{"present": True, "lag_steps": 700, "open": True, "in_refractory": False}]
    x = d.interoception(cal, doors)
    assert x.shape == (INTERO_DIM,) == (164,)
    d.growth_event(3, 1, 1000, {0: {"grown": 2, "occupied": 800}})
    d.gauges()
    st = d.state()
    d2 = Drives()
    d2.load(st)
    assert d2.state() == st
    w = Will(seed=7)
    act = Drives.stream_mask(doors)
    p, g = w.allocate(x, act)
    assert abs(p[act].sum() - 1.0) < 1e-12 and p[~act].sum() == 0.0
    w.learn(p, [0.1, 0.5] + [None] * (N_STREAMS - 2), d.stream_growth_bonus())
    w.gauges()
    w2 = Will(seed=7)
    w2.load(w.state())
    assert np.array_equal(w2.W, w.W)
    print("drives selftest OK  (v4: intero=%d, streams=%d, p_floor=%.3f)"
          % (INTERO_DIM, N_STREAMS, w.p_floor))


if __name__ == "__main__":
    selftest()
