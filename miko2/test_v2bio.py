# -*- coding: utf-8 -*-
"""MIKO V2-BIO unit tests: one test per P0 bug fix and per upgrade.
CPU-only, tiny, no network. Run: python -m pytest -q miko2/test_v2bio.py"""
import importlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import door_search as D  # noqa: E402
from alma_lang.bio_v2 import MikoBrainV2, target_for  # noqa: E402
from alma_lang.miko_brain import MikoBrain  # noqa: E402

SMALL = {"slots": 2048, "code": 64, "gist_cap": 128, "hidden": 16}


def awake(brain):
    """Pin the circadian clock to a Tuesday noon so tests never hit night/Shabbat."""
    brain.circ.mode = "awake"
    brain._mode = lambda: ({}, {"mode": "awake"}, "awake")
    return brain


def mk_links(rng, n, good_frac=0.5, hard=False):
    """Synthetic candidates. Easy: 'good' links carry kind=good. Hard: good
    = (topic is on) XOR (domain is a farm), 8 topics x 12 domains, so no
    single token decides it (needs the CodeLayer's XOR bits or pairs)."""
    out, y = [], []
    for i in range(n):
        if hard:
            a, b = int(rng.integers(0, 2)), int(rng.integers(0, 2))
            g = bool(a ^ b)
            out.append({"topic": "t%d%d" % (a, rng.integers(0, 4)),
                        "dom": "f%d%d" % (b, rng.integers(0, 6)),
                        "depth": int(rng.integers(1, 3))})
        else:
            g = rng.random() < good_frac
            out.append({"kind": "good" if g else "bad",
                        "dom": "d%d" % rng.integers(0, 40),
                        "depth": int(rng.integers(1, 3))})
        y.append(1.0 if g else -1.0)
    return out, np.array(y, np.float32)


class TP0Bugs(unittest.TestCase):
    def test_B1_calendar_falls_back_without_tzdata(self):
        import alma_lang.calendar as cal
        with mock.patch("zoneinfo.ZoneInfo", side_effect=Exception("no tz")):
            m = importlib.reload(cal)
            self.assertEqual(m.TZ.utcoffset(None).total_seconds(), 3 * 3600)
        importlib.reload(cal)

    def test_B2_blank_lemmas_masked(self):
        resp = {"result": [{"tokens": [{"lex": "[BLANK]", "seg": ["[BLANK]"],
                                        "token": "Safari"},
                                       {"lex": "בינה", "seg": [], "token": "בינה"}]}]}
        toks = D.Lemmatizer._parse(resp)[0]
        self.assertNotIn("[blank]", toks)
        self.assertIn("בינה", toks)
        # junk-outranks-Hebrew on a fixture: a Latin link no longer overlaps
        latin = D.Lemmatizer._parse({"result": [{"tokens": [
            {"lex": "[BLANK]", "seg": [], "token": "[BLANK]"}]}]})[0]
        self.assertEqual(len(latin & toks), 0)

    def test_B3_fetch_fail_teaches_p5_and_domain_count(self):
        lm = D._load_logic()
        self.assertIsNotNone(lm, "logic layer must load")
        p5 = lm.SourcePrior(seed={"discogs.com": 1.0})
        state = {}
        url = "https://www.discogs.com/artist/1"
        for _ in range(10):
            D._note_fetch_fail(state, p5, url)
        self.assertLess(p5.prior(url), 0.3)
        self.assertEqual(state["domain_count"][D.dom_key(url)], 10)

    def test_B4_heq_low_score_is_no_claim(self):
        body = json.dumps({"answer": "Marvin Minsky built SNARC", "score": 0.0}).encode()
        fake = mock.MagicMock()
        fake.__enter__.return_value.read.return_value = body
        with mock.patch("urllib.request.urlopen", return_value=fake):
            self.assertIsNone(D.heq_span("who built the first AI?", "x"))
        body2 = json.dumps({"answer": "Marvin Minsky built SNARC", "score": 0.6}).encode()
        fake.__enter__.return_value.read.return_value = body2
        with mock.patch("urllib.request.urlopen", return_value=fake):
            self.assertEqual(D.heq_span("who built the first AI?", "x"),
                             "Marvin Minsky built SNARC")

    def test_B4_host_sentence_span_is_no_claim(self):
        cands = ["Similar artists List", "In 1951 Marvin Minsky built SNARC in Princeton."]
        self.assertIsNone(D._heq_host("Similar artists List", cands))
        self.assertEqual(D._heq_host("Marvin Minsky built SNARC", cands), cands[1])
        self.assertIsNone(D._heq_host(None, cands))

    def test_B5_seed_drift_zero_and_brain_rank(self):
        seeds = [{"url": "https://www.sigmatraffic.com/?ref=1", "source": "ddg-search",
                  "title": "Buy Cheap Website Traffic"},
                 {"url": "https://he.wikipedia.org/wiki/בינה_מלאכותית",
                  "source": "wiki-search", "title": "בינה מלאכותית"},
                 {"url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
                  "source": "wiki-search", "title": "Artificial intelligence"}]
        q = "מי בנה את הבינה המלאכותית הראשונה?"
        ordered = D.order_seeds(q, seeds)
        self.assertEqual(sum(1 for s in ordered if s["tier"] == 2), 0)
        b = MikoBrainV2(sizes=SMALL, seed=3)
        r = D.brain_rank_seeds(b, q, ordered)
        self.assertEqual(sorted(s["url"] for s in r), sorted(s["url"] for s in ordered))

    def test_B6_journal_t_is_monotonic_timestamp(self):
        with tempfile.TemporaryDirectory() as d:
            D.log_event(d, "trust", t=0.77)
            D.log_event(d, "x", **{"t": "clash"})
            recs = [json.loads(l) for l in open(os.path.join(d, "journal.jsonl"),
                                                encoding="utf-8")]
        self.assertTrue(all(re.match(r"\d{4}-\d\d-\d\d \d\d:", r["t"]) for r in recs))
        self.assertEqual(recs[0]["t_field"], 0.77)
        self.assertEqual(recs[1]["t_field"], "clash")
        self.assertLessEqual(recs[0]["t"], recs[1]["t"])

    def test_B7_shabbat_real_brain_lr_zero(self):
        import brain_stub
        with mock.patch.dict(os.environ, {"MIKO_FROZEN": "1"}):
            b = brain_stub.load_brain(None)
        self.assertEqual(b.KIND, "miko")
        self.assertTrue(getattr(b, "frozen", False))
        W0 = b.assoc.W.copy()
        rng = np.random.default_rng(0)
        links, _ = mk_links(rng, 6)
        out = b.one_step({"page": {}, "run": {"pages_read": 1}, "links": links})
        b.learn(1.0)
        b.credit(out["step_id"], 0, {"n_verified": 1, "n_claims": 1})
        self.assertTrue(np.array_equal(W0, b.assoc.W))
        src = (HERE / "run_miko.py").read_text(encoding="utf-8")
        self.assertNotIn("brain_stub.StubBrain()", src)

    def test_B8_no_question_ids_in_code(self):
        src = (HERE / "door_search.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"\bq00\d\d\b|\bq_(?:eniac|first_ai|nitzhonot|snarc)\b",
                                    src), [])


class TV2Upgrades(unittest.TestCase):
    def test_targets(self):
        self.assertEqual(target_for({"n_verified": 2, "n_claims": 3}), 1.0)
        self.assertEqual(target_for({"n_rejected": 1, "n_claims": 1}), -1.0)
        self.assertEqual(target_for({"n_claims": 0}), -1.0)
        self.assertEqual(target_for({"fetch_fail": True}), -0.3)
        self.assertEqual(target_for({"n_claims": 2}), -0.5)
        self.assertIsNone(target_for({"unread": True}))

    def _curve(self, dense, seed=1, n_ep=60, K=8, hard=False):
        """Held-out accuracy (top-1 is good) of dense credit vs scalar reward."""
        rng = np.random.default_rng(seed)
        cls = MikoBrainV2 if dense else MikoBrain
        b = awake(cls(sizes=SMALL, seed=seed))
        held = [mk_links(np.random.default_rng(1000 + i), K, hard=hard) for i in range(40)]

        def acc():
            hits = 0
            for links, y in held:
                if y.max() < 1:
                    continue
                X = b._features({"page": {}, "run": {}, "links": links}) \
                    if dense else None
                if dense:
                    sc = np.asarray(b.assoc.predict_batch(X)).mean(axis=1)
                else:
                    ctx, ls, _, _ = b._encode({"page": {}, "run": {}, "links": links})
                    Bm = np.stack([np.concatenate([ctx, lv]) > 0 for lv in ls])
                    Xb = np.concatenate([Bm.astype(np.float32), b.code.fire(Bm)], axis=1)
                    sc = np.asarray(b.assoc.predict_batch(Xb)).mean(axis=1)
                hits += y[int(np.argmax(sc))] > 0
            return hits / sum(1 for _, y in held if y.max() >= 1)

        for ep in range(n_ep):
            links, y = mk_links(rng, K, hard=hard)
            out = b.one_step({"page": {}, "run": {"pages_read": 1, "yield_last3": 1},
                              "links": links})
            top = out["rank"][0]
            if dense:
                # the picked candidates (top 3) were read; the rest masked
                for i in out["rank"][:3]:
                    b.credit(out["step_id"], i,
                             {"n_verified": 1, "n_claims": 1} if y[i] > 0
                             else {"n_claims": 0})
                b.learn(float(y[top]))
            else:
                b.learn(float(y[top]))
        return acc()

    def test_P2_dense_credit_beats_scalar_on_same_seed(self):
        seeds = (1, 2, 3, 4, 5)
        for hard, n_ep in ((False, 20), (True, 60)):
            d = np.mean([self._curve(True, s, n_ep=n_ep, hard=hard) for s in seeds])
            c = np.mean([self._curve(False, s, n_ep=n_ep, hard=hard) for s in seeds])
            print("\nP2 held-out top1 (%s, %d ep, 5 seeds): dense=%.3f scalar=%.3f"
                  % ("XOR" if hard else "easy", n_ep, d, c))
            self.assertGreaterEqual(d, c - 0.05)

    def test_P3_ne_surprise_fires_on_regime_flip(self):
        b = awake(MikoBrainV2(sizes=SMALL, seed=5))
        rng = np.random.default_rng(5)
        for ep in range(80):
            links, y = mk_links(rng, 6)
            if ep >= 50:
                y = -y          # the world flips
            X = b._features({"page": {}, "run": {}, "links": links})
            b.learn_vec(X, y)
        self.assertGreater(b.surprises, 0)
        self.assertGreater(b.temp, 1.0 - 1e-9)

    def test_P5_inhibition_holds_near_20pct(self):
        b = awake(MikoBrainV2(sizes=SMALL, seed=7))
        rng = np.random.default_rng(7)
        b.assoc.W += (0.05 + 0.05 * rng.standard_normal(b.assoc.W.shape)).astype(
            np.float32) * (np.asarray(b.assoc.idx) >= 0)   # most above zero
        fr = []
        for ep in range(600):
            links, _ = mk_links(rng, 10)
            b.one_step({"page": {}, "run": {"pages_read": 1, "yield_last3": 1},
                        "links": links})
            fr.append(b.last_frac)
        print("\nP5.1 inhibition: share above zero first50=%.3f last100=%.3f"
              % (np.mean(fr[:50]), np.mean(fr[-100:])))
        self.assertLess(abs(np.mean(fr[-100:]) - 0.20), 0.10)

    def test_P5_replay_lowers_error(self):
        b = awake(MikoBrainV2(sizes=SMALL, seed=9))
        rng = np.random.default_rng(9)
        for ep in range(30):
            links, y = mk_links(rng, 6)
            X = b._features({"page": {}, "run": {}, "links": links})
            b.learn_vec(X, y)
        e0 = b.buffer_error()
        for _ in range(10):
            self.assertIsNotNone(b.sleep_replay(64))
        e1 = b.buffer_error()
        print("\nP5.2 replay buffer |err|: before=%.4f after=%.4f" % (e0, e1))
        self.assertLess(e1, e0)

    def test_metaplasticity_counts_and_state_roundtrip(self):
        b = awake(MikoBrainV2(sizes=SMALL, seed=11, flags={"meta": True}))
        rng = np.random.default_rng(11)
        links, y = mk_links(rng, 4)
        X = b._features({"page": {}, "run": {}, "links": links})
        b.learn_vec(X, y)
        self.assertGreater(float(b.meta_n.sum()), 0)
        st = b.state()
        b2 = MikoBrainV2(sizes=SMALL, seed=11).load(st)
        self.assertEqual(b2.n_vec, b.n_vec)
        self.assertTrue(np.array_equal(b2.assoc.W, b.assoc.W))
        # a v1 checkpoint still loads into v2
        v1 = MikoBrain(sizes=SMALL, seed=11).state()
        MikoBrainV2(sizes=SMALL, seed=11).load(v1)


if __name__ == "__main__":
    unittest.main()


class TB11LivingBrain(unittest.TestCase):
    def test_door_takes_the_living_brain(self):
        import inspect
        self.assertIn("brain", inspect.signature(D.run_door).parameters)
        src = (HERE / "run_miko.py").read_text(encoding="utf-8")
        self.assertIn("brain=self.brain", src)
        self.assertIn("MikoBrainV2(ckpt_dir=run_dir", src)

    def test_door_never_calls_load_brain_when_given_one(self):
        sentinel = MikoBrainV2(sizes=SMALL, seed=1)
        with mock.patch.object(D, "load_brain", side_effect=AssertionError("fresh brain")), \
                mock.patch.object(D, "gather_seeds", return_value=[]), \
                mock.patch.object(D, "fleet_endpoints", return_value=[]), \
                tempfile.TemporaryDirectory() as d, \
                mock.patch.object(D, "RUNS_DIR", d):
            rep = D.run_door("smoke question", max_pages=1, max_minutes=0.05,
                             brain=sentinel)
        self.assertEqual(rep["brain"], "miko")


class TCkpt(unittest.TestCase):
    def test_v2_from_ckpt_is_v2(self):
        with tempfile.TemporaryDirectory() as d:
            b = awake(MikoBrainV2(sizes=SMALL, seed=4, ckpt_dir=d))
            rng = np.random.default_rng(4)
            links, y = mk_links(rng, 4)
            b.learn_vec(b._features({"page": {}, "run": {}, "links": links}), y)
            p = b.save()
            b2 = MikoBrainV2.from_ckpt(p)
        self.assertIsInstance(b2, MikoBrainV2)
        self.assertEqual(b2.n_vec, b.n_vec)
