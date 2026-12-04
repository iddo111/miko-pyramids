# -*- coding: utf-8 -*-
"""miko-v3-stage tests (15.11): request wrapper, junk-seed guard, answer types,
the persistent mind (round-trip + concurrent merge), the circuit breaker."""
import os
import socket
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import door_search as D  # noqa: E402
import mind_store as M  # noqa: E402
sys.path.insert(0, os.path.dirname(HERE))
from miko2.logic.journal import structure_claim  # noqa: E402

Q_RAW = "חפשי ברשת: מי המציא את הטרנזיסטור ובאיזו שנה? תני מקורות."


class RequestWrapper(unittest.TestCase):
    def test_wrapper_is_stripped(self):
        self.assertEqual(D.clean_question(Q_RAW), "מי המציא את הטרנזיסטור ובאיזו שנה?")

    def test_plain_question_untouched(self):
        q = "באיזה תאריך הוכרזה בית שערים כאתר מורשת עולמית של אונסק\"ו?"
        self.assertEqual(D.clean_question(q), q)

    def test_english_wrapper(self):
        self.assertEqual(D.clean_question("search the web: who founded Kraftwerk? with sources"),
                         "who founded Kraftwerk?")

    def test_prefixed_stopword_is_not_a_term(self):
        self.assertNotIn("ובאיזו", D._q_terms("מי המציא את הטרנזיסטור ובאיזו שנה?"))


class JunkSeed(unittest.TestCase):
    def test_frame_only_en_query_is_not_sent(self):
        # the live 15.11 query was "network net invent invented history" (raw
        # wrapper); cleaned, only frame words would be left -> no en search
        self.assertEqual(D._wiki_search_query(D.clean_question(Q_RAW), "en"), "")

    def test_frame_only_title_is_not_topical(self):
        q = D.clean_question(Q_RAW)
        seeds = [{"url": "https://en.wikipedia.org/wiki/I_Invented_Sex", "title": "I Invented Sex",
                  "source": "wiki-search"},
                 {"url": "https://he.wikipedia.org/wiki/טרנזיסטור", "title": "טרנזיסטור",
                  "source": "wiki-search"}]
        out = D.order_seeds(q, seeds)
        self.assertEqual([s["title"] for s in out], ["טרנזיסטור"])

    def test_langlink_title_feeds_the_en_query(self):
        q = D.clean_question(Q_RAW)
        self.assertTrue(D._wiki_search_query(q, "en", extra_en=["Transistor"]).startswith("transistor"))


class AnswerType(unittest.TestCase):
    def test_types(self):
        self.assertEqual(D.asked_types("מי המציא את הטרנזיסטור ובאיזו שנה?"), ["person", "year"])
        self.assertEqual(D.asked_types("how many moons does Mars have"), ["number"])

    def test_entities(self):
        s = "The transistor was invented in 1947 by John Bardeen and Walter Brattain."
        self.assertTrue(D.claim_has_type(s, "year"))
        self.assertTrue(D.claim_has_type(s, "person"))
        self.assertFalse(D.claim_has_type("A transistor is a semiconductor device.", "person"))

    def test_lead_and_plain_none(self):
        q = "מי המציא את הטרנזיסטור ובאיזו שנה?"
        cbu = {"https://he.wikipedia.org/wiki/x": {"title": "טרנזיסטור", "verified": [],
               "claims": ["טרנזיסטור הוא רכיב אלקטרוני בעל שלושה הדקים.",
                          "הטרנזיסטור הומצא ב-1947 על ידי ג'ון ברדין (John Bardeen) ווולטר בראטיין."]}}
        out = D.synthesize(q, cbu)
        self.assertTrue(out.startswith("התשובה הישירה"), out)
        self.assertIn("1947", out.splitlines()[1])
        cbu2 = {"u": {"title": "טרנזיסטור", "verified": [],
                      "claims": ["טרנזיסטור הוא רכיב אלקטרוני בעל שלושה הדקים."]}}
        self.assertTrue(D.synthesize(q, cbu2).splitlines()[1].startswith("לא מצאתי בדפים שקראתי משפט שנוקב ב"))


class HebrewPronoun(unittest.TestCase):
    def test_she_is_not_an_entity(self):
        c = structure_claim("היא הייתה זמרת.")
        self.assertEqual(c.entity, "")


class Mind(unittest.TestCase):
    def test_round_trip_and_concurrent_merge(self):
        d = tempfile.mkdtemp()
        a = M.MindStore(d)
        st, r = a.load()
        self.assertEqual((st, r), ({}, 0))
        r1 = a.commit({"kind": "stub", "w": 1}, "stub",
                      {"t": 0.1, "n_brain": 2, "n_prior": 2, "brain_ema": 0.0, "prior_ema": 0.0},
                      {"x.org": 0.5}, "run1")
        self.assertEqual((r1["round"], r1["merge"], r1["runs"]), (1, "clean", 1))
        # two runs start from round 1
        b, c = M.MindStore(d), M.MindStore(d)
        sb, _ = b.load()
        sc, _ = c.load()
        rb = b.commit({"kind": "stub", "w": 2}, "stub", dict(sb["trust"], n_brain=3), {"x.org": 0.7}, "runB")
        rc = c.commit({"kind": "stub", "w": 3}, "stub", dict(sc["trust"], n_prior=4), {"x.org": 0.4}, "runC")
        self.assertEqual(rb["merge"], "clean")
        self.assertTrue(rc["merge"].startswith("brain-lww"))
        fin, rnd = M.MindStore(d).load()
        self.assertEqual(rnd, 3)
        self.assertEqual(fin["runs"], 3)
        self.assertEqual(fin["brain"]["w"], 3)                       # last writer wins
        self.assertAlmostEqual(fin["p5"]["x.org"], 0.5 + 0.2 - 0.1)  # both deltas kept
        self.assertEqual((fin["trust"]["n_brain"], fin["trust"]["n_prior"]), (3, 4))


class Breaker(unittest.TestCase):
    def test_dead_endpoint_fails_fast_then_skipped(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()                                # nothing listens: connection refused
        old = dict(os.environ)
        try:
            os.environ.pop("MIKO_ORGAN_URL", None)
            os.environ["MIKO_FLEET_URL"] = "http://127.0.0.1:%d/v1/chat/completions" % port
            D._LLM_DEAD.clear()
            rd = tempfile.mkdtemp()
            D._STATE["run_dir"] = rd
            t = time.time()
            res = D.probe_endpoints(rd, budget_s=3)
            self.assertFalse(res[0]["ok"])
            self.assertEqual(D.live_endpoints(), [])
            ents, err = D.suggest_entities("who invented the transistor")
            self.assertEqual(ents, [])
            self.assertLess(time.time() - t, 4.0)
            j = open(os.path.join(rd, "journal.jsonl"), encoding="utf-8").read()
            self.assertEqual(j.count('"llm_fallback"'), 1)
        finally:
            os.environ.clear()
            os.environ.update(old)
            D._LLM_DEAD.clear()
            D._STATE["run_dir"] = None


if __name__ == "__main__":
    unittest.main()
