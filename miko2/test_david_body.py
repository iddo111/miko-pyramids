# -*- coding: utf-8 -*-
"""Tests of david/body.py (MIKO's David body): the lived moments are the memory and the weight files a cache,
no Shabbat rest, Hod turns back from a road that gave nothing, Daat's evidence output, papers as moments.
No network, no model. Every body lives in its own temp folder."""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from david import body as B  # noqa: E402
from david import cells as C  # noqa: E402


def _home():
    h = tempfile.mkdtemp(prefix="david-body-test-")
    os.makedirs(os.path.join(h, "ctl"))
    return h


def _moment(url, title="", claims="", ok=True, n_claims=0, n_verified=0, anchor="", src_title="", src_url="",
            depth=1, **kw):
    m = {"t": "2026-12-05 10:00:00", "run": "r", "q": "pyramid power experiments", "url": url, "final_url": url,
         "depth": depth, "anchor": anchor, "src_title": src_title, "src_url": src_url, "ov": 0, "pp": None,
         "dp": None, "ok": ok, "error": None if ok else "HTTP 403", "title": title, "claims": claims,
         "n_claims": n_claims, "n_verified": n_verified, "new_domain": False}
    m.update(kw)
    return m


def _life():
    """a small mixed life: a good page that returns, a dead domain, an empty domain."""
    out = []
    for i in range(12):
        out.append(_moment("https://good.example/wiki/Pyramid_power", "Pyramid power", "blades stayed sharp",
                           n_claims=3, n_verified=2, anchor="pyramid power", src_title="Pyramid"))
        out.append(_moment("https://dead.example/a/%d" % i, ok=False, anchor="archive", src_title="Pyramid"))
        out.append(_moment("https://empty.example/wiki/Page_%d" % i, "Media page", "", anchor="commons",
                           src_title="Pyramid"))
    return out


def test_no_shabbat_rest_unless_asked(monkeypatch):
    monkeypatch.delenv("MIKO_REST", raising=False)
    assert B._shabbat_now() is False
    home = _home()
    try:
        assert B.Body(home).listen_only is False
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_the_moments_are_the_memory_and_the_weights_come_back_the_same():
    home = _home()
    try:
        a = B.Body(home)
        for m in _life():
            a.sense(m["q"], {"url": m["url"], "depth": m["depth"],
                             "dv": {"anchor": m["anchor"], "src_title": m["src_title"], "src_url": ""}},
                    m["ok"], url=m["url"], title=m["title"], claims=[m["claims"]] if m["claims"] else (),
                    n_verified=m["n_verified"], error=m["error"], n_measured=1 if m["n_verified"] else 0)
        a.close()
        assert os.path.exists(os.path.join(home, "daat.npz")) and os.path.exists(os.path.join(home, "moments.jsonl"))
        wb, wr, hod, alpha, n_pages = a.daat.Wb.copy(), a.daat.Wr.copy(), a.hod.Wb.copy(), a.S["alpha"], a.S["n_pages"]
        yesod_life = a.S["brains"]["yesod"]["life"]
        for f in ("daat.npz", "hod.npz", "netzach.npz"):          # a fresh checkout: the cache is gone
            os.remove(os.path.join(home, f))
        b = B.Body(home)
        assert b.relived == 36 and b.daat.life == 36
        # the file keeps half precision, so the comparison is with what a save would have kept
        assert np.allclose(b.daat.Wb, wb, atol=1e-3) and np.allclose(b.daat.Wr, wr, atol=1e-3)
        assert np.allclose(b.hod.Wb, hod, atol=1e-3)
        assert abs(b.S["alpha"] - alpha) < 1e-6 and b.S["n_pages"] == n_pages
        assert b.S["brains"]["yesod"]["life"] == yesod_life        # living again is not counted as new life
        b.close()
        c = B.Body(home)                                           # the cache is back: nothing is lived again
        assert c.relived == 0 and c.daat.life == 36
        c.close()
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_the_ledger_kept_in_the_repo_is_trimmed_to_what_a_rebuild_lives_again(monkeypatch):
    home = _home()
    try:
        monkeypatch.setattr(B, "LEDGER_BYTES", 4000)
        monkeypatch.setattr(B, "RELIVE_CAP", 10)
        b = B.Body(home)
        life = _life()
        for m in life:
            b.sense(m["q"], {"url": m["url"], "depth": m["depth"],
                             "dv": {"anchor": m["anchor"], "src_title": m["src_title"], "src_url": ""}},
                    m["ok"], url=m["url"], title=m["title"], claims=[m["claims"]] if m["claims"] else (),
                    n_verified=m["n_verified"], error=m["error"])
        b.close()
        with open(os.path.join(home, "moments.jsonl"), encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        assert len(lines) == 10 and json.loads(lines[-1])["url"] == life[-1]["url"]
        assert not [f for f in os.listdir(home) if f.endswith(".tmp")]
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_what_waited_under_the_old_rest_rule_is_learned_and_moves_to_the_ledger():
    home = _home()
    try:
        with open(os.path.join(home, "moments-pending.jsonl"), "w", encoding="utf-8") as fh:
            for m in _life():
                fh.write(json.dumps(dict(m, surprise=1.0)) + "\n")
        b = B.Body(home)
        assert b.daat.life == 36 and len(b.moments) == 36
        good = [m["surprise"] for m in b.moments if m["url"].startswith("https://good")]
        assert good[0] == 1.0 and good[-1] < 0.2                   # the same page again: she has learned it
        assert os.path.exists(os.path.join(home, "moments-pending.jsonl"))      # kept until the ledger has them
        b.close()
        assert not os.path.exists(os.path.join(home, "moments-pending.jsonl"))
        assert sum(1 for _ in open(os.path.join(home, "moments.jsonl"), encoding="utf-8")) == 36
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_hod_turns_back_from_a_dead_road_and_from_an_empty_one_but_not_from_a_good_one():
    home = _home()
    try:
        b = B.Body(home)
        for m in _life():
            b.learn_moment(m)
        dead = [b.turn_back("https://dead.example/a/new%d" % i, 1) for i in range(40)]
        empty = [b.turn_back("https://empty.example/wiki/New_%d" % i, 1) for i in range(40)]
        assert sum(1 for w in dead if w and "failed" in w) >= 30
        assert sum(1 for w in empty if w and "gave nothing" in w) >= 30
        assert any(w is None for w in empty)                       # one road in ten is walked anyway
        assert b.S["brains"]["hod"].get("walked_anyway", 0) >= 1
        assert b.turn_back("https://good.example/wiki/Pyramid_power", 1) is None
        assert b.turn_back("https://never-seen.example/x", 1) is None           # too little met: no verdict
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_daat_learns_which_page_will_carry_a_measurement_and_old_moments_teach_nothing_there():
    home = _home()
    try:
        b = B.Body(home)
        lab = _moment("https://lab.example/p/1", "Controlled test of blades", "p = 0.03", n_claims=2, n_verified=1,
                      anchor="controlled test of blades", n_measured=1)
        blog = _moment("https://blog.example/p/1", "My pyramid diary", "I felt better", n_claims=2, n_verified=1,
                       anchor="my pyramid diary", n_measured=0)
        for _ in range(10):
            for m in (lab, blog):
                b.learn_moment(m)
        x = lambda m: C.code(b.link_feats(m["url"], m["anchor"], m["src_title"], 0), B.DAAT_IN)
        p_lab = float(b.daat.fire(x(lab))[B.Y_EVID])
        assert p_lab > 0.6 > 0.2 > b.daat.fire(x(blog))[B.Y_EVID]
        old = {k: v for k, v in lab.items() if k != "n_measured"}  # the same page, lived before this sense existed
        for _ in range(10):
            b.learn_moment(old)
        assert abs(float(b.daat.fire(x(lab))[B.Y_EVID]) - p_lab) < 1e-6      # never sensed there: neither yes nor no
        for _ in range(10):
            b.learn_moment(dict(lab, n_measured=0))
        assert float(b.daat.fire(x(lab))[B.Y_EVID]) < p_lab - 0.2           # sensed and absent: that is a lesson
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_a_paper_is_a_moment_of_daat_only_and_daat_orders_the_papers_that_wait():
    home = _home()
    try:
        b = B.Body(home)
        q = "pyramid power experiments"
        new = [("https://doi.org/10.2/new1", "Pyramid neurons in the rat hippocampus", "crossref"),
               ("https://doi.org/10.1/new2", "Potential power of a pyramidal structure IX", "crossref")]
        assert b.rank_papers(q, new) is None
        on = [("https://doi.org/10.1/on%d" % i, "Potential power of the pyramidal structure %d" % i) for i in range(6)]
        off = [("https://doi.org/10.2/off%d" % i, "Pyramid neurons of the hippocampus %d" % i) for i in range(6)]
        for rnd in range(4):
            for (u, t) in on:
                b.sense(q, {"url": u, "dv": b.paper_note(q, t, "crossref")}, True, url=u, title=t,
                        claims=["The pyramid effect was significant (p = 0.006)."], n_verified=1, n_measured=1,
                        kind="paper", page_text="pyramidal structure biosensors significant effect")
            for (u, t) in off:
                b.sense(q, {"url": u, "dv": b.paper_note(q, t, "crossref")}, True, url=u, title=t, claims=(),
                        n_verified=0, n_measured=0, kind="paper", page_text="hippocampus neurons firing in rats")
            if rnd == 0:                                           # twelve papers: too few to judge her
                assert b.paper_exam() == (None, None, 12, 6) and b.rank_papers(q, new) is None
        assert b.hod.life == 0 and b.netzach.life == 0             # no road was walked: the legs learned nothing
        assert b.S["brains"]["daat"]["papers_lived"] == 48
        mine, twin, n, pos = b.paper_exam()                        # every title shares one word with the question:
        assert (n, pos) == (48, 24) and twin == 0.5 and mine > 0.7  # the vanilla twin is blind here, she is not
        sc = b.rank_papers(q, new)
        assert sc[1] > sc[0]
        m = b.moments[-1]
        assert m["kind"] == "paper" and m["n_claims"] == 0 and m["claims"].startswith("hippocampus")
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_daat_does_not_order_the_papers_while_the_vanilla_twin_separates_them_better():
    home = _home()
    try:
        b = B.Body(home)
        q = "pyramid power experiments"
        for i in range(30):                    # never the same paper twice: the title words tell it all
            for (u, t, good) in (("https://doi.org/10.1/a%d" % i, "Pyramid power experiments, series %d" % i, 1),
                                 ("https://doi.org/10.2/b%d" % i, "Hippocampus neurons of rat %d" % i, 0)):
                b.sense(q, {"url": u, "dv": b.paper_note(q, t, "epmc")}, True, url=u, title=t,
                        claims=["The effect was significant (p = 0.01)."] if good else (), n_verified=good,
                        n_measured=good, kind="paper", page_text="abstract of paper %d" % i)
        mine, twin, n, pos = b.paper_exam()
        assert (n, pos) == (60, 30) and twin == 1.0 and mine <= twin
        assert b.rank_papers(q, [("u1", "Pyramid power experiments, series 99", "epmc"),
                                 ("u2", "Hippocampus neurons of rat 99", "epmc")]) is None
        assert len(b.S["paper_exam"]) == 60
        b.S["paper_exam"] = b.S["paper_exam"] * 10                 # the exam keeps the newest papers only
        b.sense(q, {"url": "u3", "dv": b.paper_note(q, "One more paper", "epmc")}, True, url="u3",
                title="One more paper", claims=(), n_verified=0, n_measured=0, kind="paper", page_text="x")
        assert len(b.S["paper_exam"]) == B.PAPER_EXAM_KEEP
    finally:
        shutil.rmtree(home, ignore_errors=True)
