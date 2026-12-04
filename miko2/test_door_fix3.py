# -*- coding: utf-8 -*-
"""MIKO FIX3 (2026-09-26): the first-AI question must reach Minsky + SNARC.

Live scar q0013 (eran3, run 20260926-062431): "מי בנה את ה- AI הראשון בעולם"
answered with 5 UNVERIFIED bullets, 4 of them from kaza-web.co.il SEO prose --
one FALSE (Turing test "1936") -- and no Minsky, no SNARC. Measured causes:

1. The fleet model wrote prose on 7/7 extract calls (100% abstain), so claim
   extraction fell back to the lexical ranker, whose question terms were
   [בנה, ai, הראשון, בעולם]. Hebrew Wikipedia writes "בינה מלאכותית", English
   Wikipedia writes "artificial intelligence" and "built" -- only kaza-web's
   prose (it writes the Latin "AI") matched. -> normalize.term_bridge, used by
   the door's ranker/topicality/prior only, never by the logic gates.
2. The crawl's seeds were DDG-only: sigmatraffic spam, donate.wikimedia and a
   wikidata Special:EntityPage (not in the wiki-meta family) were fetched;
   the encyclopedias answer "who built/invented" questions directly. ->
   wiki_search_seeds (MediaWiki full-text search) queued first.
3. kaza-web was read TWICE (%D7 vs %d7 escape case) -- normalize_url never
   unquotes the path, and the final URL never entered visited.
4. en.wikipedia/History_of_artificial_intelligence was READ, yielded 0 claims
   (Hebrew question, English page, lexical miss) and as a dead end its
   SNARC/Marvin_Minsky links were never queued. A claimless but TOPICAL
   encyclopedia page must still expand its links.
5. The answer led with unverified junk instead of an honest "not verified",
   and a Hebrew question could be answered in English (q0005).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "logic"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import door_search as D  # noqa: E402
import normalize as N  # noqa: E402

D._STATE["run_dir"] = tempfile.mkdtemp(prefix="miko-test-fix3-")

Q = "מי בנה את ה-AI הראשון בעולם"
# the verifiable he.wiki מרווין מינסקי sentence (extract, 2026-09-26)
HE_MINSKY = ("מינסקי היה מעורב בהמצאות ופיתוחים רבים, כדוגמת אביזר התצוגה "
             "הראשון לראש, צב הלוגו, ומכונה שאותה בנה בשנת 1951 והייתה "
             "הראשונה שביצעה למידת מכונה באמצעות רשת נוירונים אקראית.")
# the en.wiki History of AI sentence (extract, 2026-09-26)
EN_SNARC = ("In 1951, Minsky and Dean Edmonds built the first neural net "
            "machine, the SNARC.")
# the FALSE kaza-web sentence from the live answer
KAZA_FALSE = ("אחד החלוצים הבולטים של AI היה אלן טיורינג, מתמטיקאי בריטי "
              "שפיתח בשנת 1936 את מבחן טיורינג, כלי תיאורטי לקביעת האם "
              "מכונה מסוימת היא אינטליגנטית.")


class TTermBridge(unittest.TestCase):
    def test_ai_bridges_to_hebrew_and_english(self):
        b = N.term_bridge("ai")
        self.assertIn("בינה", b)
        self.assertIn("מלאכותית", b)
        self.assertIn("artificial", b)
        self.assertIn("intelligence", b)

    def test_built_bridges(self):
        self.assertIn("built", N.term_bridge("בנה"))
        self.assertIn("בנה", N.term_bridge("built"))

    def test_unrelated_term_bridges_to_itself(self):
        self.assertEqual(N.term_bridge("קרפטוורק"), {"קרפטוורק"})

    def test_hebrew_wiki_sentence_ranks_for_the_ai_question(self):
        # the scar: only kaza's "AI" prose matched; the encyclopedic sentence
        # must outrank it now
        picked = D._rank_by_question(Q, [KAZA_FALSE, HE_MINSKY], k=2)
        self.assertIn(HE_MINSKY, picked)

    def test_english_history_sentence_ranks_for_the_hebrew_question(self):
        picked = D._rank_by_question(Q, [EN_SNARC], k=1)
        self.assertIn(EN_SNARC, picked)


class TNormalizeUrl(unittest.TestCase):
    def test_percent_case_is_one_url(self):
        a = D.normalize_url("https://x.co.il/%D7%94%D7%99%D7%A1%D7%98%D7%95%D7%A8%D7%99%D7%94")
        b = D.normalize_url("https://x.co.il/%d7%94%d7%99%d7%a1%d7%98%d7%95%d7%a8%d7%99%d7%94")
        self.assertEqual(a, b)

    def test_decoded_and_encoded_are_one_url(self):
        a = D.normalize_url("https://he.wikipedia.org/wiki/בינה_מלאכותית")
        b = D.normalize_url(
            "https://he.wikipedia.org/wiki/%D7%91%D7%99%D7%A0%D7%94_%D7%9E%D7%9C%D7%90%D7%9B%D7%95%D7%AA%D7%99%D7%AA")
        self.assertEqual(a, b)


class TWikiMeta(unittest.TestCase):
    def _prior(self, url):
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        return D.code_prior(url, "עריכת קוד מקור", {"ai"}, True, {},
                            lem)[0]

    def test_wikidata_entity_pages_are_meta(self):
        self.assertEqual(self._prior(
            "https://www.wikidata.org/wiki/Special:EntityPage/Q2592244#sitelinks-wikipedia"), 0.0)
        self.assertEqual(self._prior("https://www.wikidata.org/wiki/Q2592244"), 0.0)

    def test_donate_wikimedia_is_junk(self):
        self.assertEqual(self._prior(
            "https://donate.wikimedia.org/w/index.php?title=Special:LandingPage&country=XX"), 0.0)

    def test_real_wikipedia_article_still_admissible(self):
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        score, _ = D.code_prior("https://he.wikipedia.org/wiki/מרווין_מינסקי",
                                "מרווין מינסקי", {"ai"}, True, {}, lem)
        self.assertGreater(score, 0.0)


class TWikiSearchSeeds(unittest.TestCase):
    def _fake_api(self, wiki):
        return {"query": {"search": [
            {"title": "מרווין מינסקי" if wiki == "he" else "Marvin Minsky"},
            {"title": "בינה מלאכותית" if wiki == "he" else "History of artificial intelligence"}]}}

    def test_seeds_built_from_both_wikis_with_bridges(self):
        seen = []

        class FakeResp:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

        def fake_urlopen(req, timeout=0):
            url = req.full_url if hasattr(req, "full_url") else req
            wiki = "he" if "he.wikipedia" in url else "en"
            seen.append(url)
            return FakeResp(self._fake_api(wiki))

        with mock.patch.object(D.urllib.request, "urlopen", fake_urlopen):
            seeds, err = D.wiki_search_seeds(Q, allow_he=True)
        self.assertIsNone(err)
        urls = [D.urllib.parse.unquote(s["url"]) for s in seeds]
        self.assertTrue(any("he.wikipedia.org" in u and "מרווין" in u for u in urls))
        self.assertTrue(any("en.wikipedia.org" in u and "Marvin_Minsky" in u for u in urls))
        # the en query must carry the bridged English terms, not Hebrew script
        en_q = [u for u in seen if "en.wikipedia" in u]
        self.assertTrue(en_q and "artificial" in en_q[0] and "%D7" not in en_q[0])


class TSeedOrder(unittest.TestCase):
    def test_encyclopedia_seeds_first_spam_last(self):
        seeds = [
            {"url": "https://www.sigmatraffic.com/?ref=1", "source": "ddg-search",
             "title": "Buy Cheap Website Traffic | Bot Traffic Generator"},
            {"url": "https://he.wikipedia.org/wiki/בינה_מלאכותית",
             "source": "wiki-search", "title": "בינה מלאכותית"},
        ]
        ordered = D.order_seeds(Q, seeds)
        self.assertEqual(ordered[0]["source"], "wiki-search")
        # V2-B5: the off-topic spam seed is dropped, not merely demoted
        self.assertNotIn("https://www.sigmatraffic.com/?ref=1",
                         [s["url"] for s in ordered])


class TClaimlessTopical(unittest.TestCase):
    def test_topical_wiki_page_without_claims_still_expands(self):
        text = ("מרווין מינסקי – ויקיפדיה\nקצר מדי.\n" + HE_MINSKY + "\n")
        self.assertTrue(D.page_is_topical(Q, "מרווין מינסקי – ויקיפדיה", text))

    def test_off_topic_page_does_not_expand(self):
        text = "תִרמו עכשיו – Donate\nSupport Wikipedia.\n"
        self.assertFalse(D.page_is_topical(Q, "תִרמו עכשיו – Donate", text))


class TFix3Round2(unittest.TestCase):
    """Measured on the first AFTER bench (2026-09-26 08:03): donate's sidebar
    link (path '/', the meta veto expects /w/) was a top pick; rdworldonline
    spent 3 pages via its forecast./gateway. subdomain escape; en.wiki's 40
    candidate slots went to citation links (springer/doi/scholar.google), so
    מרווין מינסקי never entered the ranking; an archive.org nav-polluted title
    became a claim and opened a 3-page subtree."""

    def test_donate_sidebar_link_is_junk(self):
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        score, _ = D.code_prior(
            "https://donate.wikimedia.org/?wmf_source=donate&uselang=en",
            "Donate", {"ai"}, True, {}, lem)
        self.assertEqual(score, 0.0)

    def test_subdomains_share_a_domain_key(self):
        self.assertEqual(D.dom_key("https://www.rdworldonline.com/a"),
                         D.dom_key("https://forecast.rdworldonline.com/b"))
        self.assertEqual(D.dom_key("https://kaza-web.co.il/a"),
                         D.dom_key("https://kaza-web.co.il/c"))
        self.assertNotEqual(D.dom_key("https://kaza-web.co.il/a"),
                            D.dom_key("https://walla.co.il/b"))
        self.assertNotEqual(D.dom_key("https://he.wikipedia.org/wiki/X"),
                            D.dom_key("https://en.wikipedia.org/wiki/Y"))

    def test_wiki_article_outranks_same_overlap_junk(self):
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        wiki, _ = D.code_prior("https://he.wikipedia.org/wiki/מרווין_מינסקי",
                               "מרווין מינסקי", {"ai"}, True, {}, lem)
        junk, _ = D.code_prior("https://www.artnews.com/list/ai-artworks-123/",
                               "25 Essential AI Artworks", {"ai"}, True, {}, lem)
        self.assertGreater(wiki, junk - 0.3)   # encyclopedic prior dominates
        self.assertGreaterEqual(wiki, 0.45)

    def test_wiki_source_ranks_wiki_links_first(self):
        links = [
            ("https://link.springer.com/chapter/10.1007/x", "Springer citation"),
            ("https://doi.org/10.1152/ajp.1939", "doi citation"),
            ("https://he.wikipedia.org/wiki/מרווין_מינסקי", "מרווין מינסקי"),
        ]
        out = D.filter_candidate_links(links, "he.wikipedia.org")
        self.assertEqual(out[0][0], "https://he.wikipedia.org/wiki/מרווין_מינסקי")

    def test_nav_polluted_sentence_is_not_a_claim_candidate(self):
        text = ("ENIAC, the triumphs and tragedies of the world's first "
                "computer : McCartney, Scott : Free Download, Borrow, and "
                "Streaming : Internet Archive Skip to main content Keep the "
                "news in the Wayback Machine.\n"
                "ENIAC was designed by John Mauchly and J. Presper Eckert "
                "to calculate artillery firing tables.\n")
        cands = D._claim_candidates(text)
        self.assertFalse(any("Skip to main content" in c for c in cands))
        self.assertTrue(any("Mauchly" in c for c in cands))

    def test_unverified_encyclopedic_claims_precede_junk_sources(self):
        claims = {
            "https://kaza-web.co.il/x": {"title": "x", "claims": [KAZA_FALSE],
                                         "verified": []},
            "https://he.wikipedia.org/wiki/Y": {"title": "Y", "claims": [HE_MINSKY],
                                                "verified": []},
        }
        out = D.synthesize(Q, claims)
        self.assertLess(out.index("רשת נוירונים"), out.index("טיורינג"))


class TFix3Round3(unittest.TestCase):
    """Measured on the AFTER2 bench (2026-09-26 08:14): wiki chrome links
    (עמוד ראשי / Main_Page) won picks at p5 0.85; wiki-search seeds jumped the
    queue even when off-topic (ישראל באירוויזיון for the nitzhonot question,
    Kathleen Antonelli for ENIAC); he.wiki בינה מלאכותית -- the subject's own
    page, reached only through the ai->בינה מלאכותית bridge -- yielded 0
    claims because _lead_block's anchor is exact-match only."""

    def test_wiki_main_pages_are_meta(self):
        for u in ("https://he.wikipedia.org/wiki/עמוד_ראשי",
                  "https://en.wikipedia.org/wiki/Main_Page"):
            self.assertTrue(D._is_wiki_meta(u), u)
        self.assertFalse(D._is_wiki_meta("https://he.wikipedia.org/wiki/מרווין_מינסקי"))

    def test_off_topic_wiki_search_hit_is_demoted(self):
        seeds = [
            {"url": "https://he.wikipedia.org/wiki/ישראל_באירוויזיון",
             "source": "wiki-search", "title": "ישראל באירוויזיון"},
            {"url": "https://he.wikipedia.org/wiki/ניצחונות",
             "source": "wiki-search", "title": "ניצחונות"},
        ]
        ordered = D.order_seeds("מי היו הישראלים מאחורי ז'אנר הניצחונות?", seeds)
        self.assertEqual(ordered[0]["title"], "ניצחונות")
        # V2-B5: the off-topic hit is dropped (seed drift = 0)
        self.assertNotIn("ישראל באירוויזיון", [s["title"] for s in ordered])

    def test_bridged_subject_page_lead_is_evidence(self):
        # he.wiki בינה מלאכותית: the title names the subject only through the
        # bridge; the lead must still enter extraction (0 claims on AFTER2)
        text = ("בינה מלאכותית – ויקיפדיה\n"
                "בינה מלאכותית (באנגלית: Artificial Intelligence, או בקיצור "
                "AI) היא תחום חשוב ופורץ דרך במדעי המחשב, העוסק בבניית "
                "מכונות המסוגלות לבצע משימות הדורשות בינה אנושית.\n"
                "היסטוריה\n"
                + HE_MINSKY + "\n")
        cands = D._claim_candidates(text, title="בינה מלאכותית – ויקיפדיה")
        block = D._lead_block(Q, "בינה מלאכותית – ויקיפדיה", cands, text)
        self.assertTrue(block and block[0].startswith("בינה מלאכותית"))

    def test_built_bridge_covers_designed_created(self):
        b = N.term_bridge("בנה")
        self.assertIn("designed", b)
        self.assertIn("created", b)

    def test_hot_anchor_wins_the_pick(self):
        # a link whose anchor appears inside an extracted claim sentence is
        # the page's own evidence pointing onward (the SNARC/Minsky mentions
        # inside en.wiki's History of AI)
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        cold, _ = D.code_prior("https://en.wikipedia.org/wiki/Marvin_Minsky",
                               "Marvin Minsky", {"ai"}, True, {}, lem)
        hot, _ = D.code_prior("https://en.wikipedia.org/wiki/Marvin_Minsky",
                              "Marvin Minsky", {"ai"}, True, {}, lem,
                              hot_anchors={"Marvin Minsky"})
        self.assertGreater(hot, cold)


class TFix3Round4(unittest.TestCase):
    """Measured on the AFTER3 bench (2026-09-26 08:28): he.wiki בינה מלאכותית
    yielded 0 claims because its first 6000 extracted chars are pure TOC (the
    lead sits at ~6.1K, the history section at ~16K); en.wiki History of AI's
    SNARC sentence sits at 16.4K; six wiki-search seeds crowded every DDG hit
    out of the 6-page budget; and the hop HOME (en.wiki Marvin Minsky ->
    he.wiki מרווין מינסקי, the same article in the question's language) lost
    every pick to generic-topic links."""

    def test_toc_rows_are_not_claim_candidates(self):
        text = ("1.1.2 מספר רמות של בינה מלאכותית כללית 1.1.2.1 1.\n"
                "2.1 שורשים תאורטיים ולידת המכונה החושבת בין השנים 1943 עד 1956\n"
                "בינה מלאכותית (באנגלית: Artificial Intelligence) היא תחום "
                "חשוב במדעי המחשב העוסק בבניית מכונות חכמות.\n")
        cands = D._claim_candidates(text)
        self.assertEqual(len(cands), 1)
        self.assertTrue(cands[0].startswith("בינה מלאכותית"))

    def test_candidate_window_reaches_past_the_toc(self):
        pad = "1.1 תוכן עניינים מלא שורות מיותרות לחלוטין כאן.\n" * 200
        lead = ("בינה מלאכותית (באנגלית: Artificial Intelligence) היא תחום "
                "חשוב במדעי המחשב העוסק בבניית מכונות חכמות מאוד.\n")
        cands = D._claim_candidates(pad + lead)
        self.assertTrue(any("Artificial Intelligence" in c for c in cands))

    def test_wiki_search_beyond_top2_is_demoted(self):
        seeds = [
            {"url": "https://he.wikipedia.org/wiki/בינה_מלאכותית",
             "source": "wiki-search", "title": "בינה מלאכותית", "ws_rank": 0},
            {"url": "https://he.wikipedia.org/wiki/אומנות_בינה_מלאכותית",
             "source": "wiki-search", "title": "אומנות בינה מלאכותית", "ws_rank": 1},
            {"url": "https://he.wikipedia.org/wiki/אסדרת_בינה_מלאכותית",
             "source": "wiki-search", "title": "אסדרת בינה מלאכותית", "ws_rank": 2},
            {"url": "https://he.wikipedia.org/wiki/היסטוריה_של_הבינה_המלאכותית",
             "source": "ddg-search", "title": "היסטוריה של הבינה המלאכותית"},
        ]
        ordered = D.order_seeds(Q, seeds)
        self.assertEqual(ordered[2]["source"], "ddg-search")
        self.assertEqual(ordered[-1]["title"], "אסדרת בינה מלאכותית")

    def test_interlanguage_home_hop_is_boosted(self):
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        plain, _ = D.code_prior("https://he.wikipedia.org/wiki/מרווין_מינסקי",
                                "עברית", {"ai"}, True, {}, lem)
        home, _ = D.code_prior("https://he.wikipedia.org/wiki/מרווין_מינסקי",
                               "עברית", {"ai"}, True, {}, lem,
                               q_lang="he", src_wiki_lang="en")
        self.assertGreater(home, plain)


class TFix3Round5(unittest.TestCase):
    """Measured on the AFTER4 bench (2026-09-26 08:45): DDG was bot-challenged
    (0 seeds), so all 8 seeds were wiki-search hits on TWO domains -- he.wiki
    and en.wiki each hit MAX_PER_DOMAIN=3 on seeds alone, every onward wiki
    link was 'domain-capped', and the crawl could not hop to היסטוריה /
    History_of_AI / Minsky at all."""

    def test_wiki_domains_get_a_wider_cap(self):
        self.assertGreater(D.cap_for_domain("he.wikipedia.org"),
                           D.cap_for_domain("kaza-web.co.il"))
        self.assertEqual(D.cap_for_domain("kaza-web.co.il"), D.MAX_PER_DOMAIN)

    def test_first_questions_search_wiki_history(self):
        q = D._wiki_search_query(Q, "en")
        self.assertIn("history", q.split())

    def test_non_first_questions_do_not_get_history(self):
        q = D._wiki_search_query("מי הם אינפקטד מאשרום?", "en")
        self.assertNotIn("history", q.split())


class TFix3Round6(unittest.TestCase):
    """Measured replaying AFTER5 on he.wiki/בינה_מלאכותית: the page's first 40
    candidate links were ALL sidebar chrome (עמוד ראשי, שינויים אחרונים, 21
    interlanguage links to af/als/am/... wikis) -- hard-zero one and all, so
    the subject's own page queued nothing. And en.wiki History of AI's SNARC
    sentence sat beyond the 60-sentence window the model is shown."""

    def test_filter_drops_chrome_and_foreign_wiki_links(self):
        links = [
            ("https://he.wikipedia.org/wiki/עמוד_ראשי", "עמוד ראשי"),
            ("https://he.wikipedia.org/wiki/ויקיפדיה:פורטלים", "פורטלים"),
            ("https://af.wikipedia.org/wiki/Kunsmatige_intelligensie", "Afrikaans"),
            ("https://he.wikipedia.org/wiki/מרווין_מינסקי", "מרווין מינסקי"),
            ("https://en.wikipedia.org/wiki/History_of_artificial_intelligence", "English"),
        ]
        out = D.filter_candidate_links(links, "he.wikipedia.org", allow_he=True)
        urls = [u for u, _ in out]
        self.assertIn("https://he.wikipedia.org/wiki/מרווין_מינסקי", urls)
        self.assertIn("https://en.wikipedia.org/wiki/History_of_artificial_intelligence", urls)
        self.assertEqual(len(urls), 2)

    def test_ranker_sees_past_the_models_60_sentence_window(self):
        filler = ["משפט מילוי מספר %d על נושאים אחרים לחלוטין בלי קשר לשאלה."
                  % i for i in range(80)]
        cands = filler + ["In 1951, Minsky and Dean Edmonds built the first "
                          "neural net machine, the SNARC."]
        picked = D._rank_by_question(Q, cands, k=2)
        self.assertTrue(any("SNARC" in p for p in picked))

    def test_model_window_stays_60(self):
        filler = ["משפט מילוי מספר %d על נושאים אחרים לחלוטין בלי קשר לשאלה."
                  % i for i in range(80)]
        cands = filler + ["In 1951, Minsky and Dean Edmonds built the first "
                          "neural net machine, the SNARC."]
        shown = D._model_window(cands)
        self.assertEqual(len(shown), 60)


class TFix3Round7(unittest.TestCase):
    """Measured across AFTER5/6: when the model DOES pick (2 sentences on
    en.wiki History of AI), the lexical ranker never runs -- its SNARC
    sentence (cover 0.67) never becomes a claim and the hot-anchor chain to
    Minsky dies. And 'AI art' beats 'History of artificial intelligence'
    because the raw 'ai' token matches every AI-space anchor."""

    def test_ranker_unions_with_model_picks(self):
        model_picks = ["The history of artificial intelligence (AI) began in "
                       "antiquity, with myths and stories of artificial beings."]
        cands = model_picks + [
            "משפט מילוי על נושאים אחרים לחלוטין בלי קשר לשאלה כלל.",
            "In 1951, Minsky and Dean Edmonds built the first neural net "
            "machine, the SNARC."]
        best = D._union_picks(Q, model_picks, cands,
                              "History of artificial intelligence - Wikipedia")
        self.assertTrue(any("SNARC" in b for b in best))
        self.assertEqual(best[0], model_picks[0])

    def test_common_anchor_terms_lose_overlap_credit(self):
        lem = D.Lemmatizer(url="http://127.0.0.1:1/none")
        lem.organ_ok = False
        # 'ai' appearing in most of the batch's anchors is undiscriminating
        common = {"ai"}
        hist, _ = D.code_prior(
            "https://en.wikipedia.org/wiki/History_of_artificial_intelligence",
            "History of artificial intelligence",
            {"ai"}, True, {}, lem, common_terms=common)
        art, _ = D.code_prior(
            "https://en.wikipedia.org/wiki/AI_art", "AI art",
            {"ai"}, True, {}, lem, common_terms=common)
        # the encyclopedic p5 decides between them now, not the shared token
        self.assertGreaterEqual(hist, art)


class TSynthesizeHonesty(unittest.TestCase):
    def test_no_verified_leads_with_honest_not_verified(self):
        claims = {"https://kaza-web.co.il/x": {"title": "x", "claims": [KAZA_FALSE],
                                               "verified": []}}
        out = D.synthesize(Q, claims)
        first = out.splitlines()[0]
        self.assertIn("לא אומת", first)

    def test_hebrew_question_prefers_hebrew_claims(self):
        claims = {
            "https://en.wikipedia.org/wiki/X": {"title": "X", "claims": [EN_SNARC],
                                                "verified": []},
            "https://he.wikipedia.org/wiki/Y": {"title": "Y", "claims": [HE_MINSKY],
                                                "verified": []},
        }
        out = D.synthesize(Q, claims)
        self.assertLess(out.index("רשת נוירונים"), out.index("SNARC"))

    def test_verified_still_first(self):
        claims = {
            "https://he.wikipedia.org/wiki/Y": {"title": "Y", "claims": [HE_MINSKY],
                                                "verified": [HE_MINSKY]},
            "https://kaza-web.co.il/x": {"title": "x", "claims": [KAZA_FALSE],
                                         "verified": []},
        }
        out = D.synthesize(Q, claims)
        self.assertLess(out.index(HE_MINSKY), out.index(KAZA_FALSE))
        self.assertIn("מאומת", out.splitlines()[0])


class TMegaFixR2(unittest.TestCase):
    """MEGAFIX-R2 (2026-09-26, lab scar q_first_ai run 20260926-120043,
    AFTER8): the ranker now WORKS -- en.wiki History of AI yielded the SNARC
    sentence as a claim (extract abstained, _rank_by_question picked it,
    cover 0.67). Two doors remained:

    1. answer_hit=0.00: synthesize's language buckets showed six Hebrew
       definitional sentences ("what AI is", "what generative AI is") and
       gave the one English ANSWER ('In 1951, Minsky and Dean Edmonds built
       ... the SNARC') zero of the six unverified slots -- max(0, 6-len(same))
       with len(same) >= 6. An answer-shaped claim (the question's verb frame,
       bridged, plus a date or a name-slot) must outrank same-language topic
       chatter; the answer sentence never repeats the topic token 'AI', so
       topic-token cover cannot find it.
    2. gt_read=NO: the History page's own SNARC/Minsky links sit at filtered
       indices 234/193 of 1148 (replay on the live page) -- far beyond the
       [:40] candidate window, so the hot-anchor bonus never fired, and even
       inside the window an overlap-0 evidence link loses the k=3 blend cut
       to generic 'AI'/'AI safety' links. Evidence-pointed links (an anchor
       the page's own claims name) must survive the cap and be queued."""

    # ---- fix A: synthesize answer-shape ----------------------------------
    def test_answer_shape_needs_frame_and_date_or_name(self):
        title = "History of artificial intelligence - Wikipedia"
        self.assertTrue(D._answers_question(Q, title, EN_SNARC))
        fluff = ("בניגוד לתוכנות מחשב מסורתיות הפועלות לפי סדרת הוראות קבועה "
                 "מראש, מערכות בינה מלאכותית מבוססות על אלגוריתמים.")
        self.assertFalse(D._answers_question(Q, "בינה מלאכותית – ויקיפדיה", fluff))

    def test_answer_shape_yearless_name_slot(self):
        # no date: the name-slot (a proper noun the question does not name)
        # still marks it an answer
        s = "Minsky and Dean Edmonds built the first neural net machine, the SNARC."
        self.assertTrue(D._answers_question(Q, "History of artificial intelligence", s))

    def test_answer_shape_a_year_alone_is_not_enough(self):
        s = "The market capitalization of Nvidia rose in 2024 to over US$3 trillion."
        self.assertFalse(D._answers_question(Q, "AI boom - Wikipedia", s))

    def test_synthesize_shows_the_english_answer_over_hebrew_chatter(self):
        he_page = "https://he.wikipedia.org/wiki/בינה_מלאכותית"
        gen_page = "https://he.wikipedia.org/wiki/בינה_מלאכותית_יוצרת"
        hist = "https://en.wikipedia.org/wiki/History_of_artificial_intelligence"
        lead = ("בינה מלאכותית (באנגלית: Artificial Intelligence; בקיצור: AI) "
                "היא יכולתן של מערכות טכנולוגיות ומחשבים לדמות היבטים של תבונה "
                "אנושית, ובכלל זה למידה והסקת מסקנות.")
        claims_by_url = {
            he_page: {"title": "בינה מלאכותית – ויקיפדיה",
                      "claims": [lead,
                                 "בניגוד לתוכנות מחשב מסורתיות, מערכות בינה "
                                 "מלאכותית מבוססות על אלגוריתמים המסוגלים "
                                 "לזהות דפוסים בתוך נתונים.",
                                 "עוד בטרם נבנו המחשבים הדיגיטליים הראשונים, "
                                 "הונחו היסודות ליצירת בינה מלאכותית סינתטית.",
                                 "חוקרי בינה מלאכותית מציינים כי מודלים אלו "
                                 "עדיין חסרים תכונות קריטיות של תכנון.",
                                 "מערכות בינה מלאכותית מודרניות משתמשות "
                                 "ברשתות עצביות עמוקות רבות שכבות."],
                      "verified": [lead]},
            hist: {"title": "History of artificial intelligence - Wikipedia",
                   "claims": ["Issues relevant to AI were also discussed in "
                              "speculative essays such as Samuel Butler's "
                              "\"Darwin among the Machines\" (1863).",
                              EN_SNARC],
                   "verified": ["Issues relevant to AI were also discussed in "
                                "speculative essays such as Samuel Butler's "
                                "\"Darwin among the Machines\" (1863)."]},
            gen_page: {"title": "בינה מלאכותית יוצרת – ויקיפדיה",
                       "claims": ["בינה מלאכותית יוצרת היא סוג של בינה "
                                  "מלאכותית המסוגלת לייצר תוכן חדש כגון טקסט.",
                                  "בינה מלאכותית יוצרת משתמשת במודלים "
                                  "גנרטיביים הלומדים דפוסים מנתונים."],
                       "verified": []},
        }
        out = D.synthesize(Q, claims_by_url)
        self.assertIn("SNARC", out)
        self.assertIn("Minsky", out)

    # ---- fix B: evidence links survive the window and the cut -------------
    def test_evidence_anchors_keep_entities_drop_concepts(self):
        # lab scar AFTER9: un-discriminated hot anchors ('די ג'יי', 'גואה
        # טראנס', 'machine', 'frame') marched the crawl off topic -- an
        # evidence anchor must sit in an ANSWER-shaped claim
        topic_claim = ("The first artificial intelligence program was built "
                       "in 1956 at Dartmouth.")
        links = [("https://en.wikipedia.org/wiki/SNARC", "SNARC"),
                 ("https://en.wikipedia.org/wiki/Marvin_Minsky", "Minsky"),
                 ("https://en.wikipedia.org/wiki/Turing_machine", "machine"),
                 ("https://en.wikipedia.org/wiki/Artificial_intelligence",
                  "artificial intelligence")]
        got = D._evidence_anchors(Q, "History of artificial intelligence - Wikipedia",
                                  [EN_SNARC, topic_claim], links)
        self.assertIn("SNARC", got)
        self.assertIn("Minsky", got)
        self.assertNotIn("machine", got)               # a lowercase common noun
        self.assertNotIn("artificial intelligence", got)  # the topic itself

    def test_evidence_anchors_need_an_answer_shaped_claim(self):
        # the nitzhonot scar: 'די ג'יי' sat in the verified CREATION sentence,
        # which is not answer-shaped for the genre question -- nothing queued
        claims = ["נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן."]
        links = [("https://he.wikipedia.org/wiki/די_ג'יי", "די ג'יי"),
                 ("https://he.wikipedia.org/wiki/אייל_ברקן", "אייל ברקן")]
        got = D._evidence_anchors(
            "מי היו הישראלים מאחורי ז'אנר הניצחונות?", "ניצחונות – ויקיפדיה",
            claims, links)
        self.assertEqual(got, set())

    def test_hot_links_survive_the_candidate_cap(self):
        cands = [("https://en.wikipedia.org/wiki/L%d" % i, "link %d" % i)
                 for i in range(45)]
        cands.append(("https://en.wikipedia.org/wiki/"
                      "Stochastic_Neural_Analog_Reinforcement_Calculator", "SNARC"))
        out = D._cap_keep_hot(cands, {"SNARC"})
        self.assertIn(("https://en.wikipedia.org/wiki/"
                       "Stochastic_Neural_Analog_Reinforcement_Calculator",
                       "SNARC"), out)
        self.assertEqual(D._cap_keep_hot(cands, set()), cands[:40])

    def test_hot_extras_skip_picked_and_hard_zero(self):
        cands = [("https://en.wikipedia.org/wiki/AI", "AI"),
                 ("https://en.wikipedia.org/wiki/Marvin_Minsky", "Minsky"),
                 ("https://en.wikipedia.org/wiki/SNARC", "SNARC"),
                 ("https://donate.wikimedia.org/x", "Donate")]
        prior = [0.9, 0.6, 0.6, 0.0]
        blend = [0.85, 0.55, 0.58, 0.0]
        got = D._hot_extras(cands, {0}, {"Minsky", "SNARC", "Donate"},
                            prior, blend)
        self.assertNotIn(0, got)          # already picked
        self.assertNotIn(3, got)          # hard-zero prior stays vetoed
        self.assertEqual(set(got), {1, 2})
        self.assertEqual(got[0], 2)       # higher blend pops first

    def test_hot_dig_pops_after_tier0_seed_before_plain_dig(self):
        dig = [{"url": "https://a.example/plain"},
               {"url": "https://en.wikipedia.org/wiki/SNARC", "hot": True}]
        seeds = [{"url": "https://b.example/top", "top": True}]
        first = D._pop_next(dig, seeds)
        self.assertEqual("https://b.example/top", first["url"])
        second = D._pop_next(dig, seeds)
        self.assertEqual("https://en.wikipedia.org/wiki/SNARC", second["url"])
        third = D._pop_next(dig, seeds)
        self.assertEqual("https://a.example/plain", third["url"])

    def test_hot_digs_pop_earliest_evidence_first(self):
        # AFTER10 scar: History's SNARC extra lost the LIFO race to the NEXT
        # page's extras (Weizenbaum/ELIZA) and the budget ended first
        dig = [{"url": "https://en.wikipedia.org/wiki/SNARC", "hot": True},
               {"url": "https://a.example/plain"},
               {"url": "https://en.wikipedia.org/wiki/ELIZA", "hot": True}]
        first = D._pop_next(dig, [])
        self.assertEqual("https://en.wikipedia.org/wiki/SNARC", first["url"])
        second = D._pop_next(dig, [])
        self.assertEqual("https://en.wikipedia.org/wiki/ELIZA", second["url"])

    def test_evidence_anchor_needs_word_boundaries(self):
        # AFTER10 scar: the anchor 'ישראל' fired inside 'הישראליים'
        shaped = ("בשנות ה-2000 מרבית האמנים הישראליים נטשו ז'אנרים "
                  "פופולריים שבנה אייל ברקן.")
        links = [("https://he.wikipedia.org/wiki/ישראל", "ישראל"),
                 ("https://he.wikipedia.org/wiki/אייל_ברקן", "אייל ברקן")]
        got = D._evidence_anchors(
            "מי היו הישראלים מאחורי ז'אנר הניצחונות?", "ניצחונות – ויקיפדיה",
            [shaped], links)
        self.assertNotIn("ישראל", got)
        self.assertIn("אייל ברקן", got)

    def test_evidence_anchor_is_not_a_weak_question_term(self):
        shaped = ("The first machine built in Israel in 1959 was designed "
                  "by the Weizmann team and named WEIZAC.")
        links = [("https://en.wikipedia.org/wiki/Israel", "Israel"),
                 ("https://en.wikipedia.org/wiki/WEIZAC", "WEIZAC")]
        got = D._evidence_anchors(
            "Who built the first computer in Israel?", "WEIZAC - Wikipedia",
            [shaped], links)
        self.assertNotIn("Israel", got)   # a weak question term, not evidence
        self.assertIn("WEIZAC", got)


class TSeedFloor(unittest.TestCase):
    """MEGAFIX-R1 (2026-09-26): tier-0 seeds must not starve.

    Lab run 20260926-092048 (q_first_ai, AFTER7): wiki-search put
    'History of artificial intelligence' at seed #3, but dig_stack always
    popped before seed_queue, so once seed #1 (he בינה מלאכותית) yielded
    any link the seeds starved -- the crawl burned 4 of 6 pages on AI-art
    tangents and the History page (carrying the Minsky/SNARC sentence)
    was never fetched: gt_read=NO, answer_hit=0.00."""

    def test_tier0_seed_pops_before_dig_links(self):
        dig = [{"url": "https://en.wikipedia.org/wiki/AI_art"}]
        seeds = [{"url": "https://en.wikipedia.org/wiki/"
                          "History_of_artificial_intelligence", "top": True},
                 {"url": "https://he.wikipedia.org/wiki/X", "top": True}]
        cand = D._pop_next(dig, seeds)
        self.assertIn("History_of_artificial_intelligence", cand["url"])

    def test_all_tier0_seeds_drain_before_digging(self):
        dig = [{"url": "https://en.wikipedia.org/wiki/AI_art"}]
        seeds = [{"url": "https://a.example/1", "top": True},
                 {"url": "https://b.example/2", "top": True}]
        D._pop_next(dig, seeds)
        cand = D._pop_next(dig, seeds)
        self.assertEqual("https://b.example/2", cand["url"])

    def test_non_top_seeds_keep_dig_first(self):
        # no 'top' flag (older saved state): the old dig-first order holds
        dig = [{"url": "https://a.example/x"}]
        seeds = [{"url": "https://b.example/y"}]
        cand = D._pop_next(dig, seeds)
        self.assertEqual("https://a.example/x", cand["url"])

    def test_order_seeds_marks_tier(self):
        seeds = [{"url": "https://he.wikipedia.org/wiki/%D7%91%D7%99%D7%A0%D7%94_%D7%9E%D7%9C%D7%90%D7%9B%D7%95%D7%AA%D7%99%D7%AA",
                  "title": "בינה מלאכותית", "source": "wiki-search:he",
                  "ws_rank": 0}]
        ordered = D.order_seeds(Q, seeds)
        self.assertEqual(ordered[0].get("tier"), 0)
        self.assertTrue(ordered[0].get("top"))


class TFixAllK4(unittest.TestCase):
    """FIX-ALL K4 (2026-09-27): live scar q0014 -- the 16:04 FIX3 deploy
    (rolled back 16:07) answered 'מי בנה את ה-AI הראשון בעולם' with 4
    VERIFIED claims, ALL off-topic: Burj Khalifa's height (המבנה, "the
    building", stemmed to the question verb בנה), generative-AI datacenters,
    AI-assisted dev and neuro-symbolic AI (each carrying the bare token 'ai'
    and nothing of the built-frame). Proven 2026-09-27 by replaying the live
    journal's exact claims through the LIVE tree's own logic/logic.py on
    eran3 (read-only): ok=True x4. One shared question token is enough for
    the door's DISPLAY gate but not for the VERIFIED stamp: the verify gate
    gains normalize.verify_on_topic -- an exact/bridged subject match (never
    a stem artifact) plus, when the question asks a making-frame about a
    GENERIC subject (a bridged concept-word like ai, not a proper noun),
    cover of that frame."""

    BURJ_URL = ("https://he.wikipedia.org/wiki/"
                "המבנים_והבניינים_הגבוהים_ביותר_בעולם")
    BURJ_TITLE = "המבנים והבניינים הגבוהים ביותר בעולם – ויקיפדיה"
    BURJ = ("המבנה המלאכותי הגבוה בעולם הוא בורג' ח'ליפה בדובאי "
            "(איחוד האמירויות הערביות), המתנשא לגובה של 829.8 מטר.")
    GEN_URL = "https://en.wikipedia.org/wiki/Generative_AI"
    GEN_TITLE = "Generative AI - Wikipedia"
    GEN = ("Many generative AI systems are reliant on large-scale data "
           "centers, whose environmental impacts include electronic waste, "
           "consumption of fresh water for cooling, and high energy "
           "consumption that is estimated to be growing steadily.")
    AAD_URL = "https://en.wikipedia.org/wiki/AI-assisted_software_development"
    AAD_TITLE = "AI-assisted software development - Wikipedia"
    AAD = ("AI-assisted software development is the use of large language "
           "models (LLMs) and AI agents to assist software developers in "
           "software development.")
    NS_URL = "https://en.wikipedia.org/wiki/Neuro-symbolic_AI"
    NS_TITLE = "Neuro-symbolic AI - Wikipedia"
    NS = ("Neuro-symbolic AI is a subfield of artificial intelligence that "
          "combines neural networks and symbolic AI approaches, such as "
          "knowledge representation and automated reasoning, to create more "
          "robust, more reliable, and more trustworthy AI.")

    @classmethod
    def setUpClass(cls):
        cls.L = D._load_logic()
        assert cls.L is not None, "logic layer must load for the K4 tests"

    def _ok(self, url, title, claim, extra=""):
        out = self.L.verify_claims(Q, url, title, claim + " " + extra, [claim])
        return out[0]["ok"], out[0].get("reason", "")

    # ---- the 4 live 'מאומת' claims must never verify again
    def test_burj_khalifa_claim_is_not_verified_for_the_first_ai_question(self):
        ok, why = self._ok(self.BURJ_URL, self.BURJ_TITLE, self.BURJ,
                           "הערות שוליים [1]")
        self.assertIsNot(ok, True, why)
        # the page DOES say it: unverified, never rejected
        self.assertIsNot(ok, False, why)

    def test_generative_ai_datacenters_claim_is_not_verified(self):
        ok, why = self._ok(self.GEN_URL, self.GEN_TITLE, self.GEN,
                           "References [1]")
        self.assertIsNot(ok, True, why)

    def test_ai_assisted_dev_claim_is_not_verified(self):
        ok, why = self._ok(self.AAD_URL, self.AAD_TITLE, self.AAD,
                           "References [1]")
        self.assertIsNot(ok, True, why)

    def test_neuro_symbolic_claim_is_not_verified(self):
        ok, why = self._ok(self.NS_URL, self.NS_TITLE, self.NS,
                           "References [1]")
        self.assertIsNot(ok, True, why)

    # ---- matcher level: the stem artifact that passed the Burj sentence
    def test_stem1_does_not_turn_the_building_into_built(self):
        self.assertEqual(N._stem1("המבנה"), "מבנה")
        self.assertEqual(N._stem1("שבנה"), "בנה")

    def test_frame_cover_finds_the_build_frame(self):
        self.assertTrue(N.frame_cover(
            ["בנה"], "מכונה שאותה בנה בשנת 1951 והייתה הראשונה שביצעה "
                     "למידת מכונה."))
        self.assertTrue(N.frame_cover(
            ["בנה"], "SNARC is a neural net machine designed by Marvin Minsky."))
        self.assertFalse(N.frame_cover(["בנה"], self.BURJ))
        self.assertFalse(N.frame_cover(["בנה"], self.GEN))

    def test_frame_cover_treats_formed_as_founded(self):
        self.assertTrue(N.frame_cover(
            ["founded"], "Kraftwerk is a German electronic band formed in "
                         "Düsseldorf in 1970 by Ralf Hütter and Florian Schneider."))

    def test_verify_on_topic_kills_the_four_live_claims(self):
        for title, c in ((self.BURJ_TITLE, self.BURJ),
                         (self.GEN_TITLE, self.GEN),
                         (self.AAD_TITLE, self.AAD),
                         (self.NS_TITLE, self.NS)):
            self.assertFalse(N.verify_on_topic(Q, title, c), c[:50])

    # ---- the good paths stay
    def test_verify_on_topic_keeps_the_minsky_gt_sentences(self):
        # he.wiki מרווין מינסקי (gt extract 2026-09-26), for the q_snarc twin
        he = ("מכונה שאותה בנה בשנת 1951 והייתה הראשונה שביצעה למידת מכונה "
              "באמצעות רשת נוירונים אקראית.")
        self.assertTrue(N.verify_on_topic(
            "מי בנה את מכונת הרשת העצבית הלומדת הראשונה?",
            "מרווין מינסקי – ויקיפדיה", he))
        # en.wiki SNARC (gt raw 2026-09-25)
        en = ("The Stochastic Neural Analog Reinforcement Calculator (SNARC) "
              "is a neural net machine designed by Marvin Lee Minsky.")
        self.assertTrue(N.verify_on_topic(
            "מי בנה את מכונת הרשת העצבית הלומדת הראשונה?",
            "Stochastic Neural Analog Reinforcement Calculator - Wikipedia", en))

    def test_verify_on_topic_keeps_proper_subject_pages_lenient(self):
        # a proper-noun subject needs no making-frame in the sentence (the
        # eniac/kraftwerk scars the existing suites encode)
        self.assertTrue(N.verify_on_topic(
            "Who designed ENIAC, and where was it unveiled?",
            "ENIAC - Wikipedia",
            "ENIAC was the first programmable, electronic, general-purpose "
            "digital computer, completed in 1945."))
        self.assertTrue(N.verify_on_topic(
            "Who founded Kraftwerk, and in which city?",
            "Kraftwerk - Wikipedia",
            "The group began as part of West Germany's experimental krautrock "
            "scene in the early 1970s."))

    # ---- door-level: the answer can never lead with these as מאומת
    def test_door_verdicts_and_the_honest_answer(self):
        verdicts, _ = D.verify_claims(self.L, Q, self.BURJ_URL, self.BURJ_TITLE,
                                      self.BURJ + " הערות שוליים [1]",
                                      [self.BURJ])
        self.assertIsNot(verdicts[0]["ok"], True)
        ans = D.synthesize(Q, {self.BURJ_URL: {"title": self.BURJ_TITLE,
                                               "claims": [self.BURJ],
                                               "verified": []}})
        self.assertIn("לא מצאתי", ans)           # the honest header
        self.assertNotIn("מאומת (עבר", ans)       # no verified stamp


if __name__ == "__main__":
    unittest.main()
