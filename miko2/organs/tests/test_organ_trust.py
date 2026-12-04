# לזכרה של עלמה ז"ל
"""Lane K4 organ-trust tests. Torch-free, PC-safe, no network."""
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from organ_trust import OrganTrust, is_shabbat, SEED_PRIORS  # noqa: E402

WED = dt.datetime(2026, 9, 23, 12, 0)     # Wednesday noon - awake
SAT = dt.datetime(2026, 9, 26, 12, 0)     # Saturday noon - Shabbat
FRI_EVE = dt.datetime(2026, 9, 25, 18, 0)  # Friday 18:00 - Shabbat


def test_shabbat_calendar():
    assert not is_shabbat(WED)
    assert is_shabbat(SAT)
    assert is_shabbat(FRI_EVE)


def test_newborn_uses_priors():
    t = OrganTrust(clock=lambda: WED)
    for o, p in SEED_PRIORS.items():
        assert t.weight(o) == pytest.approx(p)
    assert t.pick(["dictalm17", "dictalm24"]) == "dictalm24"


def test_reward_moves_trust():
    t = OrganTrust(clock=lambda: WED)
    for _ in range(40):
        t.learn("heq", 1.0)      # heq keeps paying
        t.learn("ner", -1.0)     # ner keeps failing
    assert t.weight("heq") > t.weight("ner")
    assert t.weight("heq") > SEED_PRIORS["heq"]
    assert t.pick(["ner", "heq"]) == "heq"


def test_shabbat_listens_only():
    t = OrganTrust(clock=lambda: SAT)
    before = t.weights()
    assert t.learn("heq", 5.0) is False
    assert t.weights() == before
    assert t.steps == 0


def test_save_resume_exact(tmp_path):
    t = OrganTrust(clock=lambda: WED)
    for o, r in [("heq", 0.8), ("heq", 0.4), ("ner", -0.2), ("embed", 0.1)]:
        t.learn(o, r)
    p = tmp_path / "trust.json"
    t.save(p)
    t2 = OrganTrust.load(p, clock=lambda: WED)
    assert t2.state() == t.state()
    assert t2.weights() == t.weights()
    # unknown organ in state is tolerated, not fatal
    blob = json.loads(p.read_text(encoding="utf-8"))
    blob["ema"]["future_organ"] = 0.3
    blob["count"]["future_organ"] = 2
    p.write_text(json.dumps(blob), encoding="utf-8")
    t3 = OrganTrust.load(p, clock=lambda: WED)
    assert "future_organ" in t3.weights()


def test_wrong_version_refused(tmp_path):
    p = tmp_path / "trust.json"
    p.write_text(json.dumps({"version": 999, "ema": {}, "count": {}}),
                 encoding="utf-8")
    with pytest.raises(ValueError):
        OrganTrust.load(p)
