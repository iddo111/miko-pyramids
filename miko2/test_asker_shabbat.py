# -*- coding: utf-8 -*-
"""The Shabbat gate of the ask inbox reads the CALENDAR, not the circadian mode.

Scar 2026-09-25 22:03:41 (eran3, child-miko-brain): on Shabbat night fatigue put
MIKO to sleep -- circadian mode "asleep" pre-empts "rest" -- so mode_hb was
"asleep", Asker.shabbat() (which checked the mode) said False, and the tick
drained 4 queued Shabbat rewards into brain.learn: "havdalah drain" on Friday night.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_miko as RM  # noqa: E402


class FakeBrain:
    def __init__(self, mode_hb, shabbat):
        self.mode_hb = mode_hb
        self._shab = shabbat
        self.learned = []

    def _clock(self):
        return {"shabbat": self._shab, "night": True}

    def learn(self, reward):
        self.learned.append(reward)


def _asker(brain):
    run = Path(tempfile.mkdtemp())
    (run / "pending_learning.jsonl").write_text(
        '{"reward": 1.0}\n{"reward": -2.0}\n', encoding="utf-8")
    return RM.Asker(run, brain)


def _tick(asker):
    saved = RM._door
    RM._door = object()   # tick() is a no-op without a door; no question is queued
    try:
        asker.tick()
    finally:
        RM._door = saved


class TShabbatGate(unittest.TestCase):
    def test_asleep_on_shabbat_night_is_still_shabbat_and_never_drains(self):
        b = FakeBrain("asleep", shabbat=True)
        a = _asker(b)
        _tick(a)
        self.assertTrue(a.shabbat())
        self.assertEqual(b.learned, [])
        self.assertTrue(a.pl_path.exists())

    def test_awake_on_shabbat_day_never_drains(self):
        b = FakeBrain("awake", shabbat=True)
        a = _asker(b)
        _tick(a)
        self.assertEqual(b.learned, [])

    def test_after_havdalah_drains_exactly_once(self):
        b = FakeBrain("awake", shabbat=False)
        a = _asker(b)
        _tick(a)
        _tick(a)
        self.assertEqual(b.learned, [1.0, -2.0])
        self.assertFalse(a.pl_path.exists())

    def test_broken_clock_fails_closed(self):
        class NoClock(FakeBrain):
            def _clock(self):
                raise RuntimeError("calendar unavailable")
        b = NoClock("awake", shabbat=False)
        a = _asker(b)
        _tick(a)
        self.assertTrue(a.shabbat())
        self.assertEqual(b.learned, [])


if __name__ == "__main__":
    unittest.main()
