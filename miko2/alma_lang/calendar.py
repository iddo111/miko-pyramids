#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The calendar organ: a SENSE of time for Yigal and Eran -- night, Shabbat, time of day and
of week. Not a timer that pushes: it only answers "what time is it for him".

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md section 11.5 as ruled by section 12.8
(CAL-1..CAL-15; 12.8 WINS over 11.5). Stdlib only (zoneinfo + math + json + hashlib).

WHAT IT COMPUTES
  * Sunset for Tel Aviv (32.08 N, 34.78 E) with the NOAA solar-calculator equations (Julian
    century, equation of time, declination, zenith 90.833 deg = refraction + solar radius),
    solved as a fixed point in UTC minutes (the time of sunset is fed back into the Julian day
    until it stops moving). Pinned against Hebcal (CAL-6): 2026-01-16 16:59:44 (Hebcal 17:00),
    2026-06-19 19:49:49 (19:50), 2026-09-25 18:33:52 (18:34) -- all within 0.3 min.
  * Night = 23:00 <= local wall time < 06:30 (Asia/Jerusalem, DST-aware).
  * Shabbat (REST) = Friday sunset - 20 min -> Saturday's OWN sunset + 40 min. Every boundary
    is computed in EPOCH SECONDS (CAL-7), so a DST jump inside the interval never shifts it.
    Dates listed in launch/holidays.json (ISO "YYYY-MM-DD") are treated exactly like a
    Saturday: eve's sunset - 20 min -> the day's own sunset + 40 min; touching intervals merge.
  * The ONLY fake clock (CAL-8): Calendar(offset_s, rate). Calendar time =
        anchor + offset_s + rate * (t_real - anchor)
    offset_s = 0 and rate = 1 is the live clock. Anything else is PROOF-ONLY
    (proof_clock_refusal() refuses it under a live runs dir). The offset and rate are ECHOED in
    every now() dict, so a heartbeat can never hide a fake clock. Nothing else in the child may
    read a fake clock.
  * sha (CAL-10): the sha256 of THIS file is in every now() dict. Doors import this file BY PATH
    and write the sha into door.json; the watchdog calls a mismatch BROKEN.

USAGE
    cal = Calendar()                 # live
    c = cal.now()                    # dict, see Calendar.now
    cal = Calendar(offset_s=-3600*5) # proof only

Do NOT run this file as a script (`python alma_lang/calendar.py`): its directory would shadow
the stdlib `calendar` that zoneinfo imports. The guard below strips it; the supported way is
`python -m alma_lang.calendar` from the repo root.
"""
from __future__ import annotations

import sys as _sys
import os as _os

if __name__ == "__main__":  # pragma: no cover - see the module docstring
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import datetime as _dt
import hashlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path
from datetime import timedelta, timezone
from zoneinfo import ZoneInfo

try:  # V2-B1: Windows has no system tz database; tzdata is the pip one
    import tzdata  # noqa: F401
except Exception:
    pass

# ------------------------------------------------------------------------------ constants
TZ_NAME = "Asia/Jerusalem"
try:
    TZ = ZoneInfo(TZ_NAME)
except Exception:  # V2-B1: no tz data at all -> fixed UTC+3 (summer time; DST error <=1h)
    TZ = timezone(timedelta(hours=3), "IDT-fixed")
LAT_DEG = 32.08               # Tel Aviv (spec 11.5)
LON_DEG = 34.78               # east positive
ZENITH_DEG = 90.833           # NOAA: 90 deg + 34' refraction + 16' solar semi-diameter
CANDLES_BEFORE_S = 20 * 60    # Shabbat begins at Friday sunset - 20 min
HAVDALAH_AFTER_S = 40 * 60    # ... and ends at Saturday's own sunset + 40 min
NIGHT_START_S = 23 * 3600     # night = 23:00 <= local wall time < 06:30
NIGHT_END_S = 6 * 3600 + 30 * 60
WEEK_S = 7 * 86400

HERE = Path(__file__).resolve().parent
DEFAULT_HOLIDAYS = HERE.parent / "launch" / "holidays.json"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


CALENDAR_PY = Path(__file__).resolve()
CALENDAR_SHA = file_sha256(CALENDAR_PY)   # CAL-10: door.json carries this; mismatch = BROKEN


# ------------------------------------------------------------------------------ the sun
def _sun_dec_eqtime(jd: float) -> tuple[float, float]:
    """NOAA solar-calculator equations. Returns (declination deg, equation of time minutes)."""
    T = (jd - 2451545.0) / 36525.0
    r = math.radians
    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (math.sin(r(M)) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + math.sin(r(2 * M)) * (0.019993 - 0.000101 * T)
         + math.sin(r(3 * M)) * 0.000289)
    true_long = L0 + C
    omega = 125.04 - 1934.136 * T
    app_long = true_long - 0.00569 - 0.00478 * math.sin(r(omega))
    mean_obliq = 23.0 + (26.0 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0) / 60.0
    obliq = mean_obliq + 0.00256 * math.cos(r(omega))
    dec = math.degrees(math.asin(math.sin(r(obliq)) * math.sin(r(app_long))))
    y = math.tan(r(obliq / 2.0)) ** 2
    eqt = 4.0 * math.degrees(
        y * math.sin(2 * r(L0)) - 2 * e * math.sin(r(M))
        + 4 * e * y * math.sin(r(M)) * math.cos(2 * r(L0))
        - 0.5 * y * y * math.sin(4 * r(L0)) - 1.25 * e * e * math.sin(2 * r(M)))
    return dec, eqt


_J2000_ORD = _dt.date(2000, 1, 1).toordinal()
_EPOCH_ORD = _dt.date(1970, 1, 1).toordinal()


@lru_cache(maxsize=4096)
def sunset_utc(date_ordinal: int) -> float:
    """Epoch seconds of sunset in Tel Aviv on the (UTC == local) calendar date `date_ordinal`
    (a date.toordinal()). Fixed point in UTC minutes, seeded at 18:00 UTC."""
    lat = math.radians(LAT_DEG)
    cz = math.cos(math.radians(ZENITH_DEG))
    m = 1080.0
    for _ in range(20):
        jd = 2451544.5 + (date_ordinal - _J2000_ORD) + m / 1440.0
        dec, eqt = _sun_dec_eqtime(jd)
        d = math.radians(dec)
        cos_ha = cz / (math.cos(lat) * math.cos(d)) - math.tan(lat) * math.tan(d)
        ha = math.degrees(math.acos(max(-1.0, min(1.0, cos_ha))))
        m_new = 720.0 - 4.0 * LON_DEG - eqt + 4.0 * ha
        if abs(m_new - m) < 1e-6:
            m = m_new
            break
        m = m_new
    return (date_ordinal - _EPOCH_ORD) * 86400.0 + m * 60.0


def sunset_local(date: _dt.date) -> _dt.datetime:
    return _dt.datetime.fromtimestamp(sunset_utc(date.toordinal()), TZ)


# ------------------------------------------------------------------------------ holidays
def load_holidays(path=None) -> tuple[frozenset, str, str | None]:
    """launch/holidays.json -> (frozenset of date ordinals, sha256 of the file or "none", path).
    Accepts a list of ISO dates or {"holidays": [...], "_comment": ...}. A missing file = no
    holidays (echoed as sha "none"); a malformed entry RAISES -- a silently dropped chag is a
    broken window."""
    p = Path(path) if path is not None else DEFAULT_HOLIDAYS
    if not p.exists():
        if path is not None:
            raise FileNotFoundError(f"holidays file not found: {p}")
        return frozenset(), "none", None
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("holidays") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"{p}: expected a list or {{'holidays': [...]}}")
    out = set()
    for it in items:
        if not isinstance(it, str):
            raise ValueError(f"{p}: holiday entry must be an ISO date string, got {it!r}")
        out.add(_dt.date.fromisoformat(it).toordinal())
    return frozenset(out), file_sha256(p), str(p)


# ------------------------------------------------------------------------------ the organ
class Calendar:
    """Calendar(offset_s=0.0, rate=1.0).now(t=None) -> dict. Deterministic given t."""

    def __init__(self, offset_s: float = 0.0, rate: float = 1.0, anchor: float | None = None,
                 holidays_path=None):
        self.offset_s = float(offset_s)
        self.rate = float(rate)
        if not (math.isfinite(self.offset_s) and math.isfinite(self.rate) and self.rate > 0.0):
            raise ValueError(f"bad proof clock offset_s={offset_s} rate={rate}")
        # the anchor only matters when rate != 1 (it is the real instant the fast clock pivots on)
        self.anchor = float(anchor) if anchor is not None else float(time.time())
        self.holidays, self.holidays_sha, self.holidays_path = load_holidays(holidays_path)
        self._rest_cache: dict[int, list[tuple[float, float, str]]] = {}

    # ---------------------------------------------------------------- clock
    @property
    def is_proof_clock(self) -> bool:
        return self.offset_s != 0.0 or self.rate != 1.0

    def cal_time(self, t_real: float) -> float:
        if self.rate == 1.0:
            return t_real + self.offset_s
        return self.anchor + self.offset_s + self.rate * (t_real - self.anchor)

    # ---------------------------------------------------------------- rest intervals
    def _is_rest_day(self, ordinal: int) -> str | None:
        if _dt.date.fromordinal(ordinal).weekday() == 5:
            return "shabbat"
        if ordinal in self.holidays:
            return "holiday"
        return None

    def rest_intervals(self, local_ordinal: int) -> list[tuple[float, float, str]]:
        """Merged REST intervals [start, end) in epoch seconds covering local days
        local_ordinal-8 .. local_ordinal+9 (always one before and one after)."""
        got = self._rest_cache.get(local_ordinal)
        if got is not None:
            return got
        raw = []
        for d in range(local_ordinal - 8, local_ordinal + 10):
            kind = self._is_rest_day(d)
            if kind is None:
                continue
            raw.append((sunset_utc(d - 1) - CANDLES_BEFORE_S, sunset_utc(d) + HAVDALAH_AFTER_S, kind))
        raw.sort()
        merged: list[list] = []
        for s, e, k in raw:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
                if k not in merged[-1][2]:
                    merged[-1][2] = merged[-1][2] + "+" + k
            else:
                merged.append([s, e, k])
        out = [(float(s), float(e), str(k)) for s, e, k in merged]
        if len(self._rest_cache) > 64:
            self._rest_cache.clear()
        self._rest_cache[local_ordinal] = out
        return out

    # ---------------------------------------------------------------- now
    def now(self, t: float | None = None) -> dict:
        """t = the REAL wall clock (default time.time()); the proof clock transforms it.
        Keys:
          t, t_real          calendar epoch s, the real epoch s it came from
          offset_s, rate     the proof clock, ECHOED (CAL-8); proof_clock: bool
          local              ISO local wall time
          night              23:00 <= local < 06:30
          shabbat            inside a REST interval (Shabbat or a listed holiday); rest_kind
          shabbat_start_t / shabbat_end_t   the current interval, or the NEXT one when outside
          hours_to_shabbat   (next start - t)/3600, 0.0 inside
          hours_since_shabbat (t - last end)/3600, 0.0 inside
          tod_frac           local wall seconds since midnight / 86400, in [0,1)
          tow_frac           (local weekday from Sunday * 86400 + tod s) / 604800, in [0,1)
          sunset_today_local "HH:MM:SS" of today's local sunset; sunset_today_t its epoch
          sha                sha256 of this file (CAL-10); holidays_sha
        """
        t_real = float(time.time() if t is None else t)
        tc = self.cal_time(t_real)
        loc = _dt.datetime.fromtimestamp(tc, TZ)
        tod_s = loc.hour * 3600 + loc.minute * 60 + loc.second + loc.microsecond * 1e-6
        night = (tod_s >= NIGHT_START_S) or (tod_s < NIGHT_END_S)
        lo = loc.date().toordinal()
        ivs = self.rest_intervals(lo)
        cur = nxt = last = None
        for iv in ivs:
            if iv[0] <= tc < iv[1]:
                cur = iv
            elif iv[0] > tc and nxt is None:
                nxt = iv
            if iv[1] <= tc:
                last = iv
        if cur is not None:
            shabbat, h_to, h_since, kind = True, 0.0, 0.0, cur[2]
            s_start, s_end = cur[0], cur[1]
        else:
            if nxt is None or last is None:   # cannot happen with the 18-day window
                raise RuntimeError("calendar: no rest interval in the window")
            shabbat, kind = False, None
            h_to = (nxt[0] - tc) / 3600.0
            h_since = (tc - last[1]) / 3600.0
            s_start, s_end = nxt[0], nxt[1]
        dow_from_sunday = (loc.weekday() + 1) % 7      # Sunday 0 ... Saturday 6
        sun_t = sunset_utc(lo)
        return {
            "t": tc, "t_real": t_real,
            "offset_s": self.offset_s, "rate": self.rate, "proof_clock": self.is_proof_clock,
            "local": loc.isoformat(timespec="seconds"),
            "night": bool(night),
            "shabbat": bool(shabbat), "rest_kind": kind,
            "shabbat_start_t": s_start, "shabbat_end_t": s_end,
            "hours_to_shabbat": h_to, "hours_since_shabbat": h_since,
            "tod_frac": tod_s / 86400.0,
            "tow_frac": (dow_from_sunday * 86400.0 + tod_s) / WEEK_S,
            "sunset_today_local": _dt.datetime.fromtimestamp(sun_t, TZ).strftime("%H:%M:%S"),
            "sunset_today_t": sun_t,
            "sha": CALENDAR_SHA, "holidays_sha": self.holidays_sha,
        }

    # ---------------------------------------------------------------- persistence (AUTOSAVE)
    def state(self) -> dict:
        return {"v": 1, "offset_s": self.offset_s, "rate": self.rate, "anchor": self.anchor,
                "sha": CALENDAR_SHA, "holidays_sha": self.holidays_sha}

    def load(self, st: dict) -> None:
        """Restores the proof-clock anchor (so a resumed proof continues the same fake time).
        RAISES on a missing key. offset_s/rate are BEHAVIOUR (the launch line wins) and are
        NOT taken from the checkpoint; the checkpoint values are compared by the caller."""
        for k in ("v", "offset_s", "rate", "anchor", "sha", "holidays_sha"):
            if k not in st:
                raise KeyError(f"Calendar.load: missing key {k!r}")
        self.anchor = float(st["anchor"])
        self._rest_cache.clear()


# ------------------------------------------------------------------------------ helpers
def proof_clock_refusal(offset_s: float, rate: float, run_dir) -> str | None:
    """CAL-8: a fake clock is proof-only. Returns a refusal reason, or None if allowed.
    Refused when the run dir is (under) a live run: any path component starting 'yigal-life'
    or 'eran-life', or YIGAL_PROOF != '1'."""
    if float(offset_s) == 0.0 and float(rate) == 1.0:
        return None
    parts = [p.lower() for p in Path(run_dir).resolve().parts] if run_dir is not None else []
    if any(p.startswith(("yigal-life", "eran-life")) for p in parts):
        return f"proof clock (offset_s={offset_s}, rate={rate}) refused under a live run dir {run_dir}"
    if _os.environ.get("YIGAL_PROOF") != "1":
        return f"proof clock (offset_s={offset_s}, rate={rate}) needs YIGAL_PROOF=1"
    return None


def door_stamp(cal: Calendar | None = None) -> dict:
    """What a door writes into door.json (CAL-10)."""
    return {"calendar_py": str(CALENDAR_PY), "calendar_sha": CALENDAR_SHA,
            "holidays_sha": (cal.holidays_sha if cal is not None else load_holidays()[1])}


def door_nap_s(c: dict) -> float:
    """Seconds a FETCHING door (youtube / kolhalashon) should nap before its next fetch: the
    rest of the current Shabbat (until havdalah), else 0. The radio keeps streaming -- it does
    not call this. A fetch that began before candle-lighting is allowed to finish (the caller
    checks only before starting a fetch). Measured on the calendar clock; with a proof clock
    rate != 1 the caller divides by the rate to get wall seconds."""
    if not c.get("shabbat"):
        return 0.0
    return max(0.0, float(c["shabbat_end_t"]) - float(c["t"]))


def selftest() -> None:
    cal = Calendar(holidays_path=None)
    for d, want in (("2026-01-16", "16:59:44"), ("2026-06-19", "19:49:49"), ("2026-09-25", "18:33:52")):
        got = sunset_local(_dt.date.fromisoformat(d)).strftime("%H:%M:%S")
        assert got == want, (d, got, want)
    c = cal.now(_dt.datetime(2026, 9, 26, 12, 0, tzinfo=TZ).timestamp())
    assert c["shabbat"] and c["hours_to_shabbat"] == 0.0
    print("calendar selftest OK sha", CALENDAR_SHA[:12], "holidays", cal.holidays_sha[:12])


if __name__ == "__main__":  # pragma: no cover
    selftest()
