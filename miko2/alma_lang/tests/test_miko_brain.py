"""K1 tests for MikoBrain (miko2/alma_lang). PC-runnable: numpy only, no torch,
no network, no fleet. Run from D:/CLAUDE/miko/v2:

    PYTHONIOENCODING=utf-8 python -m pytest miko2/alma_lang/tests -v \
        -p no:cacheprovider --basetemp=miko2/alma_lang/.pytest-tmp
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ALMA = Path(__file__).resolve().parent.parent          # miko2/alma_lang
MIKO2 = ALMA.parent                                    # miko2
for p in (str(MIKO2), str(ALMA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from alma_lang import autosave                         # noqa: E402
from alma_lang.miko_brain import (                     # noqa: E402
    ALLOW_DOORS, CEIL_MULT, FEAT_DIM, DoorError, MikoBrain, _h64,
)

T0 = 1_800_000_000.0    # 2027-01-15-ish, arbitrary fixed calendar instant


def fake_cal(t=T0, night=False, shabbat=False):
    """A frozen calendar dict: the proof clock for deterministic tests."""
    return {"t": float(t), "t_real": float(t), "night": bool(night),
            "shabbat": bool(shabbat), "rest_kind": "shabbat" if shabbat else None,
            "hours_to_shabbat": 0.0, "tod_frac": 0.5, "tow_frac": 0.5}


def door_sparks(i: int, good: bool):
    """The exact spark shape K2's door_search.py sends."""
    return {"page": {"depth": 1, "n_claims": 2 if good else 0,
                     "domain": "example.org"},
            "run": {"pages_read": i % 5, "claims_total": i,
                    "yield_last3": 1.0 if good else 0.0,
                    "domains": 2, "reformulations": 0},
            "links": [{"anchor_q_overlap": 2, "looks_primary": 1,
                       "anchor_len": 40},
                      {"depth": 2, "domain_seen": 2, "anchor_len": 8}]}


def digest(actions) -> str:
    blob = json.dumps(actions, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def small(**over):
    sizes = {"slots": 1024, "code": 64, "gist_cap": 256, "hidden": 16}
    sizes.update(over)
    return sizes


# --------------------------------------------------------------------- contract
def test_contract_on_the_doors_real_spark_shape():
    b = MikoBrain(sizes=small(), clock=fake_cal)
    act = b.one_step(door_sparks(0, True))
    for k in ("rank", "reformulate", "new_query", "stop", "why"):
        assert k in act, k
    assert sorted(act["rank"]) == [0, 1]
    assert act["why"].startswith("miko:")
    assert act["mode"] == "awake"
    b.learn(0.7)                    # must not raise
    st = b.state()
    assert st["kind"] == "miko" and st["step"] == 1
    assert st["adapter_version"] == "none"


def test_ndarray_sparks_and_demo_sparks_ladder_path():
    b = MikoBrain(sizes=small(), clock=fake_cal)
    rng = np.random.default_rng(1)
    probe = b.demo_sparks(rng)
    assert probe.shape == (FEAT_DIM,)
    act = b.one_step((rng.random(probe.shape) < 0.05).astype(np.float32))
    assert act["rank"] == [] and act["stop"] is False
    assert MikoBrain(sizes=dict(small())).sizes == small()
    assert MikoBrain(birth_sizes=dict(small())).sizes == small()
    assert MikoBrain(**small()).sizes == small()


def test_learn_moves_the_value_of_the_taken_link():
    """Contextual-bandit attribution: the reward follows the brain's OWN top
    pick (link 0 pays, link 1 costs). The assoc must learn to rank the paying
    link first regardless of exploration jitter."""
    b = MikoBrain(sizes=small(), clock=fake_cal)
    for i in range(200):
        act = b.one_step(door_sparks(i, True))
        b.learn(0.8 if act["rank"] and act["rank"][0] == 0 else -0.4)
    wins = 0
    for i in range(50):
        act = b.one_step(door_sparks(999, True))
        if act["rank"] and act["rank"][0] == 0:
            wins += 1
    assert wins >= 45, "learned value does not prefer the paying link (%d/50)" % wins
    assert b.nan_skips == 0


# ------------------------------------------------------------ autosave / resume
def test_state_load_roundtrip_identical_next_action(tmp_path):
    b = MikoBrain(sizes=small(), clock=fake_cal, ckpt_dir=tmp_path, ckpt_min_s=0)
    for i in range(30):
        b.one_step(door_sparks(i, i % 2 == 0))
        b.learn(0.5 if i % 3 else -0.2)
    b.save()
    twin = MikoBrain(sizes=small(), clock=fake_cal)
    twin.load(autosave.load(tmp_path / "brain.ckpt"))
    a = b.one_step(door_sparks(31, True))
    t = twin.one_step(door_sparks(31, True))
    assert digest([a]) == digest([t])
    assert twin.adapter_version == b.adapter_version


def test_two_restarts_resume_bit_stable(tmp_path):
    """AUTOSAVE law proof: 60 steps, restart, 30 steps, restart, 30 steps ==
    one uninterrupted 120-step life, action for action."""
    def life(brain, n, i0):
        out = []
        for i in range(i0, i0 + n):
            act = brain.one_step(door_sparks(i, i % 2 == 0))
            brain.learn(0.8 if i % 2 == 0 else -0.4)
            out.append({"r": act["rank"], "s": act["stop"], "w": act["why"]})
        return out

    ck1, ck2 = tmp_path / "a", tmp_path / "b"
    ref = MikoBrain(sizes=small(), clock=fake_cal)
    log_ref = life(ref, 120, 0)

    a = MikoBrain(sizes=small(), clock=fake_cal, ckpt_dir=ck1, ckpt_min_s=1e9)
    log_a = life(a, 60, 0)
    a.save()
    b = MikoBrain(sizes=small(), clock=fake_cal, ckpt_dir=ck2, ckpt_min_s=1e9)
    b.load(autosave.load(ck1 / "brain.ckpt"))
    assert b.step == 60 and b.ckpt_n == a.ckpt_n - 1  # save() bumps after write
    log_b = life(b, 30, 60)
    b.save()
    c = MikoBrain(sizes=small(), clock=fake_cal)
    c.load(autosave.load(ck2 / "brain.ckpt"))
    log_c = life(c, 30, 90)

    stitched = log_a + log_b + log_c
    assert digest(stitched) == digest(log_ref), "resume is not bit-stable"
    assert c.state()["rng"] is not None


def test_unknown_door_and_unknown_brain_refuse_resume():
    b = MikoBrain(sizes=small(), clock=fake_cal)
    st = b.state()
    st["doors"] = ["search", "evil-door"]
    with pytest.raises(DoorError, match="unknown door"):
        b.load(st)
    with pytest.raises(DoorError, match="unknown door"):
        MikoBrain.load({"doors": ["definitely-not-a-real-door"]})  # class probe
    with pytest.raises(DoorError, match="no doors"):
        MikoBrain.load({"doors": []})
    st2 = b.state()
    st2["kind"] = "stub"
    with pytest.raises(ValueError, match="unknown brain"):
        b.load(st2)


# ------------------------------------------------------------- calendar / modes
def test_shabbat_listen_only_no_learning_no_growth(tmp_path):
    b = MikoBrain(sizes=small(), clock=lambda: fake_cal(shabbat=True),
                  ckpt_dir=tmp_path, ckpt_min_s=0)
    act = b.one_step(door_sparks(0, True))
    assert act["stop"] is True and "shabbat" in act["why"]
    assert act["mode"] == "shabbat-listen"
    w0 = np.asarray(b.assoc.W).copy()
    n_growth = len(b.growth_events)
    b.learn(1.0)
    assert np.array_equal(np.asarray(b.assoc.W), w0), "learned on Shabbat"
    assert len(b.growth_events) == n_growth


def test_asleep_stops_and_prunes():
    b = MikoBrain(sizes=small(), clock=lambda: fake_cal(night=True))
    for i in range(10):
        b.one_step(door_sparks(i, True))
        b.learn(0.5)
    b.drives.fatigue = 0.99
    act = b.one_step(door_sparks(10, True))
    assert act["stop"] is True and "asleep" in act["why"]
    assert act["mode"] == "asleep"
    w0 = np.asarray(b.assoc.W).copy()
    b.learn(1.0)
    assert np.array_equal(np.asarray(b.assoc.W), w0), "learned while asleep"
    pruned = False
    for _ in range(70):                      # crosses SLEEP_PRUNE_EVERY
        b.one_step(door_sparks(11, True))
        pruned = pruned or b.assoc.n_prune_checks > 0
    assert pruned, "no prune check ran in sleep"


# ---------------------------------------------------------------------- growth
def test_growth_gate_fraction_and_4x_ceiling():
    b = MikoBrain(sizes=small(), clock=fake_cal)
    birth = b.birth_size
    b._rewards.extend([0.0] * 40)            # a fully bored board (frac 1.0)
    assert b._bored_fraction() >= 0.75
    b.trophic.K["TROPHIC_ON"] = 1.0          # force the trophic organ on
    b.trophic.hunger = 0.9
    for _ in range(200):
        b._maybe_grow_cols()
    assert b.size_slots() <= int(CEIL_MULT * birth), "grew past the 4x ceiling"
    assert b.size_slots() > birth, "never grew despite open gate + hunger"
    assert any(e["kind"] == "neurogenesis" for e in b.growth_events)
    n = len(b.growth_events)
    b._maybe_grow_cols()                     # at the ceiling: refused
    assert len(b.growth_events) == n


def test_growth_refused_when_rss_over_cap(monkeypatch):
    import alma_lang.miko_brain as mb
    b = MikoBrain(sizes=small(), clock=fake_cal)
    b._rewards.extend([0.0] * 40)
    monkeypatch.setattr(mb, "_rss_gb", lambda: 999.0)
    b._maybe_grow()
    assert not b.growth_events


# ------------------------------------------------------------------ code layer
def test_code_layer_self_rewrite_is_logged_and_reward_driven(tmp_path):
    b = MikoBrain(sizes=small(), clock=fake_cal, ckpt_dir=tmp_path,
                  ckpt_min_s=0)
    progs0 = [str(p) for p in b.code.prog] if hasattr(b.code, "prog") else None
    for i in range(140):                     # crosses CODE_REWRITE_EVERY=128
        b.one_step(door_sparks(i, i % 2 == 0))
        b.learn(0.8 if i % 2 == 0 else -0.4)
    log = tmp_path / "selfedits.jsonl"
    assert log.exists() and log.read_text(encoding="utf-8").strip(), \
        "no self-edit landed or the log was not written"
    line = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert line.get("who") == "miko-brain"


# ---------------------------------------------------------------------- NaN
def test_nan_reward_is_counted_not_learned():
    b = MikoBrain(sizes=small(), clock=fake_cal)
    b.one_step(door_sparks(0, True))
    b.learn(float("nan"))
    b.learn(float("inf"))
    assert b.nan_skips == 2
    assert np.isfinite(np.asarray(b.assoc.W)).all()


def test_feature_encoding_is_stable_and_presence_only():
    b = MikoBrain(sizes=small(), clock=fake_cal)
    ctx1, links1, _, _ = b._encode(door_sparks(0, True))
    ctx2, links2, _, _ = b._encode(door_sparks(0, True))
    assert np.array_equal(ctx1, ctx2) and np.array_equal(links1[0], links2[0])
    assert set(np.unique(ctx1)).issubset({0.0, 1.0})
    assert ctx1.sum() > 0
    assert _h64("l", "depth") != _h64("p", "depth")     # salts separate spaces
    assert ALLOW_DOORS == ("search",)
