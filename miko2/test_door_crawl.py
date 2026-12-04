# -*- coding: utf-8 -*-
"""The door's crawl guide: link ranking, dead domains, picks per domain.

Read-only diagnosis of the 2026-09-25 runs (Fable subagent, 22:55), all measured:
  - /organ/joint answers lex "[BLANK]" for OOV/foreign tokens (אינפקטד, מאשרום,
    Safari, 2023). Lemmatizer kept the piece, so '[blank]' sat in the question's
    lemmas AND in every Latin/numeric link's lemmas: "Safari" scored overlap=1
    (prior 0.60) while "אייל ברקן" scored overlap=0 (0.38) on a Hebrew question.
  - fetch_fail taught nothing: no p5.update, no domain count. www.discogs.com's
  robots.txt is a Cloudflare 403 (fail closed), yet its P5 seed stays 1.0 and it
    won 4/4 picks on every hub page -- 38 discogs fetch_fails in one day.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "logic"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import door_search as D  # noqa: E402

import tempfile as _tempfile  # noqa: E402
D._STATE["run_dir"] = _tempfile.mkdtemp(prefix="miko-test-journal-")   # keep test events out of miko2/

# lex per token, as the organ pack reports them (measured 22:55 on eran3)
LEX = {"מי": "מי", "היו": "היה", "הישראלים": "ישראלי", "מאחורי": "מאחורי", "ז'אנר": "ז'אנר",
       "הניצחונות": "ניצחון", "הם": "הם", "אייל": "אייל", "ברקן": "ברקן"}


def fake_post(sents):
    """A stand-in for POST /organ/joint: Hebrew words get their lex, anything
    else (Latin, digits, punctuation, OOV) gets lex "[BLANK]"."""
    out = []
    for s in sents:
        toks = []
        for w in s.split():
            toks.append({"token": w, "lex": LEX.get(w, "[BLANK]"), "seg": [w]})
        out.append({"tokens": toks})
    return {"result": out}


def _lem():
    lem = D.Lemmatizer(url="http://127.0.0.1:1/never")
    lem._post = fake_post
    return lem


class TLemmatizer(unittest.TestCase):
    def test_blank_is_not_a_lemma_and_the_raw_token_survives(self):
        lem = _lem()
        got = lem.lemmas("מי הם אינפקטד מאשרום ?")
        self.assertIs(lem.organ_ok, True)          # the organ path, not the regex fallback
        self.assertNotIn("[blank]", got)
        self.assertIn("אינפקטד", got)
        self.assertIn("מאשרום", got)

    def test_frame_word_is_not_a_guide_lemma(self):
        lem = _lem()
        got = lem.lemmas("מי היו הישראלים מאחורי ז'אנר הניצחונות ?")
        self.assertIs(lem.organ_ok, True)
        self.assertNotIn("מאחורי", got)
        self.assertIn("ניצחון", got)

    def test_latin_junk_no_longer_outranks_hebrew_links(self):
        lem = _lem()
        q_lemmas = lem.lemmas("מי היו הישראלים מאחורי ז'אנר הניצחונות ?")
        self.assertIs(lem.organ_ok, True)
        safari, why_s = D.code_prior("https://www.apple.com/safari/", "Safari",
                                     q_lemmas, True, {}, lem)
        wiki, why_w = D.code_prior("https://he.wikipedia.org/wiki/אייל_ברקן", "אייל ברקן",
                                   q_lemmas, True, {}, lem)
        self.assertIn("overlap=0", why_s)
        self.assertLess(safari, wiki)


class TFetchFailTeaches(unittest.TestCase):
    def setUp(self):
        logic = D._load_logic()
        self.p5 = logic.SourcePrior()
        self.state = {"fail_count": {}}
        self.lem = D.Lemmatizer(url="http://127.0.0.1:1/never")
        self.lem.organ_ok = False

    def test_two_failures_veto_the_domain_and_lower_its_prior(self):
        self.assertEqual(self.p5.prior("https://www.discogs.com/artist/1-A"), 1.0)
        D._note_fetch_fail(self.state, self.p5, "https://www.discogs.com/artist/1-A")
        self.assertFalse(D._domain_failed(self.state, "https://www.discogs.com/artist/2-B"))
        D._note_fetch_fail(self.state, self.p5, "https://www.discogs.com/artist/2-B")
        # fail_count is keyed by dom_key (FIX3: subdomains are one site) --
        # www.discogs.com files under "discogs.com"
        self.assertEqual(self.state["fail_count"]["discogs.com"], 2)
        self.assertLess(self.p5.prior("https://www.discogs.com/artist/3-C"), 1.0)
        self.assertTrue(D._domain_failed(self.state, "https://www.discogs.com/artist/3-C"))
        prior, why = D.code_prior("https://www.discogs.com/artist/3-C", "C", set(), True, {},
                                  self.lem, fail_count=self.state["fail_count"])
        self.assertEqual((prior, why), (0.0, "domain-failed"))

    def test_other_domains_are_untouched(self):
        D._note_fetch_fail(self.state, self.p5, "https://www.discogs.com/artist/1-A")
        D._note_fetch_fail(self.state, self.p5, "https://www.discogs.com/artist/2-B")
        prior, why = D.code_prior("https://he.wikipedia.org/wiki/X", "X", set(), True, {},
                                  self.lem, fail_count=self.state["fail_count"])
        self.assertGreater(prior, 0.0)


class TPicksPerDomain(unittest.TestCase):
    def test_at_most_two_picks_per_domain_in_one_batch(self):
        cands = [("https://www.discogs.com/artist/%d-x" % i, "x%d" % i) for i in range(6)]
        cands += [("https://he.wikipedia.org/wiki/A", "A"), ("https://he.wikipedia.org/wiki/B", "B")]
        order = list(range(8))   # discogs ranked first, as in run 223409
        picks = D._pick_indices(order, cands, k=4)
        doms = [D.domain_of(cands[i][0]) for i in picks]
        self.assertEqual(len(picks), 4)
        self.assertLessEqual(doms.count("www.discogs.com"), 2)
        self.assertEqual(doms.count("he.wikipedia.org"), 2)

    def test_small_batches_are_not_padded(self):
        cands = [("https://a.example/1", "1"), ("https://a.example/2", "2"), ("https://a.example/3", "3")]
        self.assertEqual(D._pick_indices([0, 1, 2], cands, k=4), [0, 1])


import json    # noqa: E402
import os      # noqa: E402
import tempfile  # noqa: E402

import brain_stub  # noqa: E402

FX = HERE / "fixtures" / "pages"
HUB = "https://he.wikipedia.org/wiki/ניצחונות"
DISCOGS = ["https://www.discogs.com/artist/%d-Act-%d" % (i, i) for i in range(1, 7)]
WIKI2 = ["https://he.wikipedia.org/wiki/אייל_ברקן", "https://he.wikipedia.org/wiki/אינפקטד_מאשרום"]


class TDoorLoopOffline(unittest.TestCase):
    """The whole run_door loop on a fake web: no network, no fleet, no organ.
    The hub is the saved he.wikipedia/ניצחונות text with 6 discogs artist links
    (all fetch-fail, as measured: robots.txt 403) and 2 wiki links."""

    def setUp(self):
        idx = json.loads((FX / "index.json").read_text(encoding="utf-8"))
        self.pages = {
            HUB: (idx["hewiki_nitzhonot"]["title"], (FX / "hewiki_nitzhonot.txt").read_text(encoding="utf-8"),
                  [(u, "Act %d" % i) for i, u in enumerate(DISCOGS, 1)]
                  + [(WIKI2[0], "אייל ברקן"), (WIKI2[1], "אינפקטד מאשרום")]),
            WIKI2[1]: (idx["hewiki_infected"]["title"], (FX / "hewiki_infected.txt").read_text(encoding="utf-8"), []),
        }
        self.fetched = []
        self.saved = {k: getattr(D, k) for k in (
            "fetch_page", "ddg_seeds", "suggest_entities", "semanticscholar_search",
            "heq_span", "fleet_endpoints", "_call_endpoint", "load_brain", "RUNS_DIR")}
        D.fetch_page = self._fetch
        D.ddg_seeds = lambda q, n=8, **kw: ([{"title": "hub", "url": HUB}], None)
        D.suggest_entities = lambda q, timeout=60: ([], "offline")
        D.semanticscholar_search = lambda q, n=5, timeout=8: ([], "offline")
        D.heq_span = lambda q, t, m=6000: None
        D.fleet_endpoints = lambda: [("stub", "http://stub", "stub")]
        D._call_endpoint = lambda ep, msgs, **kw: (None, None, "prose, not numbers")
        D.load_brain = lambda st=None: brain_stub.StubBrain()
        self.tmp = tempfile.mkdtemp(prefix="miko-door-")
        D.RUNS_DIR = self.tmp

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(D, k, v)

    def _fetch(self, url, timeout=None):
        self.fetched.append(url)
        if url in self.pages:
            title, text, links = self.pages[url]
            return {"ok": True, "url": url, "orig_url": url, "title": title, "text": text, "links": links}
        return {"ok": False, "url": url, "error": "robots: robots.txt unreachable -- skipped (fail closed)"}

    def test_dead_domain_is_learned_and_the_hub_answers(self):
        report = D.run_door("מי היו הישראלים מאחורי ז'אנר הניצחונות?", max_pages=6, max_minutes=2.0, k_links=4)
        journal = [json.loads(l) for l in open(os.path.join(report["run_dir"], "journal.jsonl"), encoding="utf-8")]
        kinds = [e["kind"] for e in journal]
        # the hub's batch spent at most 2 of its 4 picks on discogs
        ranked = [e for e in journal if e["kind"] == "ranked_links"][0]
        self.assertLessEqual(sum(1 for p in ranked["picks"] if "discogs" in p["url"]), 2)
        self.assertTrue(any("wikipedia" in p["url"] for p in ranked["picks"]))
        # every discogs fetch failed; from the second failure on the domain is vetoed
        self.assertLessEqual(sum(1 for u in self.fetched if "discogs" in u), 2)
        state = json.load(open(os.path.join(report["run_dir"], "state.json"), encoding="utf-8"))
        self.assertGreaterEqual(state["fail_count"].get("discogs.com", 0), 1)
        # the answer came out of the hub itself
        self.assertIn("אייל ברקן", report["synthesis"])
        self.assertIn(HUB, report["synthesis"])
        # events carry a real timestamp, trust rides under its own key
        for e in journal:
            self.assertRegex(str(e["t"]), r"^\d{4}-\d{2}-\d{2} ")
        self.assertIn("trust_t", ranked)
        self.assertNotIn("fleet_error", kinds)


if __name__ == "__main__":
    unittest.main()
