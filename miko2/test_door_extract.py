# -*- coding: utf-8 -*-
"""door_search.extract keeps a sentence on ONE line across inline tags.

Scar 2026-09-25 (M3-ASK, "why 0 verified claims"): extract() joined every HTML
text node with "\\n", so the he.wikipedia lead "אינפקטד מאשרום (באנגלית: Infected
Mushroom) היא להקת ..." was shattered at each link into "(ב" / "אנגלית" / ":" lines.
sentences() could not rebuild it, the fleet model re-joined it from memory without
the parenthetical, and P1 rejected the paraphrase: 0 verified claims on every run.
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
import normalize as N  # noqa: E402

# extract_claims journals abstains/off-topic pages to the run dir, or to the
# module dir when no run is active: keep the tests' events out of miko2/
import tempfile  # noqa: E402
D._STATE["run_dir"] = tempfile.mkdtemp(prefix="miko-test-journal-")

LEAD = ("אינפקטד מאשרום (באנגלית: Infected Mushroom) היא להקת טראנס פסיכדלי "
        "ישראלית, שהוקמה בשנת 1996.")
HTML = ("<html><head><title>אינפקטד מאשרום – ויקיפדיה</title></head><body>"
        "<nav><ul><li><a href='/wiki/Main'>עמוד ראשי</a></li>"
        "<li><a href='/wiki/Welcome'>ברוכים הבאים</a></li></ul></nav>"
        "<p><b>אינפקטד מאשרום</b> (ב<a href='/wiki/English'>אנגלית</a>: "
        "<span lang='en'>Infected Mushroom</span>) היא להקת "
        "<a href='/wiki/Psy'>טראנס פסיכדלי</a> ישראלית, שהוקמה בשנת "
        "<a href='/wiki/1996'>1996</a>.</p>"
        "<p>ההרכב החל דרכו<br>בחיפה.</p></body></html>")


class TExtract(unittest.TestCase):
    def setUp(self):
        self.title, self.text, self.links = D.extract(HTML, "https://he.wikipedia.org/wiki/X")

    def test_inline_tags_do_not_break_the_sentence(self):
        self.assertIn(LEAD, self.text.splitlines())

    def test_sentences_rebuild_the_lead(self):
        self.assertIn(LEAD, N.sentences(self.text))

    def test_blocks_and_br_still_break(self):
        lines = self.text.splitlines()
        self.assertIn("עמוד ראשי", lines)
        self.assertIn("ברוכים הבאים", lines)
        self.assertIn("ההרכב החל דרכו", lines)

    def test_title_and_links_unchanged(self):
        self.assertEqual(self.title, "אינפקטד מאשרום – ויקיפדיה")
        self.assertIn(("https://he.wikipedia.org/wiki/English", "אנגלית"), self.links)
        self.assertEqual(len(self.links), 5)


PAGE = ("אינפקטד מאשרום – ויקיפדיה\nעמוד ראשי\nברוכים הבאים\n"
        "אינפקטד מאשרום (באנגלית: Infected Mushroom) הוא הרכב טראנס פסיכדלי ישראלי. "
        "חברי ההרכב הם עמית דובדבני וארז אייזן. ההרכב החל דרכו בשנת 1996, ומאז הופיע ברחבי העולם.\n"
        "האלבום הראשון שלהם יצא בשנת 1999 בחברת התקליטים Dragonfly Records.\n")


class TExtractiveClaims(unittest.TestCase):
    """Scar 2026-09-25 22:17 (q0007): even on clean text the resident 7B model
    WROTE claims from memory ("... הידועה במוניטין הבינלאומי שלה", the same English
    blurb on VIAF and SoundCloud) -- 0 verified again. The model now only picks
    sentence NUMBERS; the claim text is copied from the page, verbatim by construction."""

    def _run(self, reply):
        saved = (D.fleet_endpoints, D._call_endpoint, D.heq_span)
        D.fleet_endpoints = lambda: [("stub", "http://stub", "stub")]
        D._call_endpoint = lambda ep, msgs, **kw: (None, None, reply)
        D.heq_span = lambda q, t, m=6000: None
        try:
            return D.extract_claims("מי הם אינפקטד מאשרום?", "https://he.wikipedia.org/wiki/X", "X", PAGE)
        finally:
            D.fleet_endpoints, D._call_endpoint, D.heq_span = saved

    def test_numbers_become_exact_page_sentences(self):
        sents = D._claim_candidates(PAGE)
        claims = self._run("2, 3")
        # model picks first, then the lexical ranker's union (FIX3 round 7):
        # the ranker's additions are exact page sentences too
        self.assertEqual(claims[:2], [sents[1], sents[2]])
        for c in claims:
            self.assertIn(c, PAGE)

    def test_written_text_is_never_a_claim_the_page_ranks_instead(self):
        # measured 22:19 on eran3: dictalm2.0 answers the numbers-only prompt with
        # prose. The prose is dropped; page sentences are ranked by question overlap.
        written = "אינפקטד מאשרום היא להקה מפורסמת שהוקמה ב-1996 על ידי ארז אייזן"
        claims = self._run(written)
        self.assertNotIn(written, claims)
        self.assertEqual(claims, [D._claim_candidates(PAGE)[0]])

    def test_no_overlap_no_claim(self):
        saved = D._claim_candidates
        try:
            self.assertEqual(D._rank_by_question("מי המציא את הטלפון?", saved(PAGE)), [])
        finally:
            D._claim_candidates = saved

    def test_none_and_out_of_range(self):
        self.assertEqual(self._run("NONE"), [])
        self.assertEqual(self._run("99"), [D._claim_candidates(PAGE)[0]])

    def test_navigation_is_not_a_candidate(self):
        self.assertNotIn("עמוד ראשי", D._claim_candidates(PAGE))

    def _run_heq(self, span):
        saved = (D.fleet_endpoints, D._call_endpoint, D.heq_span)
        D.fleet_endpoints = lambda: [("stub", "http://stub", "stub")]
        D._call_endpoint = lambda ep, msgs, **kw: (None, None, "NONE")
        D.heq_span = lambda q, t, m=6000: span
        try:
            return D.extract_claims("מי הם אינפקטד מאשרום?", "https://he.wikipedia.org/wiki/X", "X", PAGE)
        finally:
            D.fleet_endpoints, D._call_endpoint, D.heq_span = saved

    def test_heq_span_is_widened_to_its_page_sentence(self):
        self.assertEqual(self._run_heq("עמית דובדבני וארז אייזן"),
                         ["חברי ההרכב הם עמית דובדבני וארז אייזן."])

    def test_heq_span_from_navigation_is_dropped(self):
        self.assertEqual(self._run_heq("עמוד ראשי ברוכים הבאים"), [])


class TExtractiveAnswer(unittest.TestCase):
    """Scar 2026-09-25 22:29 (q0008): with 1 verified claim in hand, the model's
    'synthesis' invented James Brown, David Gilmour and two Grammys. The answer is
    now built from the page sentences themselves -- verified first, each with its URL."""

    def test_answer_is_only_page_sentences(self):
        V = "אינפקטד מאשרום (באנגלית: Infected Mushroom) הוא הרכב טראנס פסיכדלי ישראלי."
        U = "אינפקטד מאשרום הופיעו ברחבי העולם מאז 1996."
        cbu = {"https://he.wikipedia.org/wiki/X": {"title": "X", "claims": [V, U], "verified": [V]},
               "https://example.com/y": {"title": "Y", "claims": [U], "verified": []}}
        saved = D._call_endpoint

        def boom(*a, **k):
            raise AssertionError("no model may write the answer")
        D._call_endpoint = boom
        try:
            ans = D.synthesize("מי הם אינפקטד מאשרום?", cbu)
        finally:
            D._call_endpoint = saved
        self.assertLess(ans.index(V), ans.index(U))          # verified first
        self.assertEqual(ans.count(U), 1)                     # deduplicated
        self.assertIn("https://he.wikipedia.org/wiki/X", ans)
        body = [l for l in ans.splitlines() if l.startswith("- ")]
        for l in body:
            self.assertTrue(l[2:].split(" [")[0] in (V, U))   # nothing but page sentences

    def test_off_topic_unverified_lines_are_not_shown(self):
        # q0009: "similar artists List" and a whole Safari page reached the answer
        cbu = {"https://last.fm/x": {"title": "x", "claims": ["similar artists List"], "verified": []},
               "https://apple.com/safari": {"title": "s", "verified": [],
                                            "claims": ["Safari is the best way to experience the internet."]}}
        self.assertIn("לא מצאתי", D.synthesize("מי הם אינפקטד מאשרום?", cbu))

    def test_nothing_found_is_said_plainly(self):
        self.assertIn("לא מצאתי", D.synthesize("מי?", {}))


FX = HERE / "fixtures" / "pages"


def _page(name):
    import json
    idx = json.loads((FX / "index.json").read_text(encoding="utf-8"))[name]
    return idx["title"], (FX / (name + ".txt")).read_text(encoding="utf-8")


PROSE = "אינפקטד מאשרום היא להקה מפורסמת"   # what dictalm2.0 answers 35/36 times (measured)


def _claims(question, title, text, reply=PROSE, span=None):
    saved = (D.fleet_endpoints, D._call_endpoint, D.heq_span)
    D.fleet_endpoints = lambda: [("stub", "http://stub", "stub")]
    D._call_endpoint = lambda ep, msgs, **kw: (None, None, reply)
    D.heq_span = lambda q, t, m=6000: span
    try:
        return D.extract_claims(question, "https://x.example/p", title, text)
    finally:
        D.fleet_endpoints, D._call_endpoint, D.heq_span = saved


Q_NZ = "מי היו הישראלים מאחורי ז'אנר הניצחונות?"
BARKAN = "נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן."
NZ_LEAD = "ניצחונות הוא סגנון טראנס המבוסס על גואה טראנס."
KW_LEAD = ("Kraftwerk (German pronunciation: [ˈkʁaftvɛʁk] ⓘ, lit. 'power plant') is a German "
           "electronic band formed in Düsseldorf in 1970 by Ralf Hütter and Florian Schneider.")


class TRanking(unittest.TestCase):
    """Scar 2026-09-25 23:00 (bench baseline: gt page read 5/6, answer extracted 2/6).
    _rank_by_question tokenized ז'אנר as "אנר", counted מאחורי as content, and could
    not match הישראלים to הישראלי / בישראל -- so on he.wikipedia/ניצחונות the answer
    sentence scored 0 and q0011 ended with 0 claims from the right page. On the
    subject's OWN page (its title carries the question's subject) the subject word
    is in every sentence and says nothing; sentences are ranked by the REST of the
    question, and the lead paragraph is always evidence."""

    def test_frame_words_are_not_content_and_apostrophes_stay_inside_words(self):
        self.assertEqual(N.question_terms(Q_NZ), ["הישראלים", "ז'אנר", "הניצחונות"])
        self.assertEqual(N.question_terms("Who founded Kraftwerk, and in which city?"),
                         ["founded", "kraftwerk", "city"])

    def test_plural_and_prefix_forms_match(self):
        self.assertTrue(N.term_in("הישראלים", N.sentence_forms("הדי ג'יי הישראלי אייל ברקן")))
        self.assertTrue(N.term_in("ז'אנר", N.sentence_forms("ז'אנרים פופולריים אחרים")))
        self.assertFalse(N.term_in("founded", N.sentence_forms("formed in Düsseldorf")))
        self.assertFalse(N.term_in("המציא", N.sentence_forms("המכשיר הומצא")))  # lexical limit, stated
        # Review B1 (2026-09-26, supersedes this test's old assertions): a
        # question term must not match its shorter common-noun ROOT -- the
        # sentence may inflect the term, not reduce it (one-letter suffix
        # excepted, as above). ניצחון (a Eurovision win) is not ניצחונות (the
        # genre); ישראל (the country) is not הישראלים (the people).
        self.assertFalse(N.term_in("הישראלים", N.sentence_forms("נוצר בישראל")))
        self.assertFalse(N.term_in("הניצחונות", N.sentence_forms("ניצחון אחד")))

    def test_answer_sentence_ranks_on_the_subjects_own_page_only(self):
        self.assertEqual(D._rank_by_question(Q_NZ, [BARKAN], title="ניצחונות – ויקיפדיה"), [BARKAN])
        self.assertEqual(D._rank_by_question(Q_NZ, [BARKAN], title=""), [])   # 1/3 < 0.5 off the hub

    def test_real_nitzhonot_page_yields_barkan_and_the_lead(self):
        title, text = _page("hewiki_nitzhonot")
        claims = _claims(Q_NZ, title, text)
        self.assertIn(BARKAN, claims)
        self.assertIn(NZ_LEAD, claims)

    def test_kraftwerk_lead_is_evidence_although_it_says_formed_not_founded(self):
        title, text = _page("enwiki_kraftwerk")
        claims = _claims("Who founded Kraftwerk, and in which city?", title, text)
        self.assertIn(KW_LEAD, claims)
        for c in claims:   # hatnotes are navigation, never evidence
            self.assertNotIn("This article is about", c)
            self.assertNotIn("For their debut album", c)

    def test_diskonkey_lead_block_carries_the_inventor(self):
        title, text = _page("hewiki_diskonkey")
        claims = _claims("מי המציא את הדיסק און קי?", title, text)
        self.assertIn("את המכשיר פיתחה לראשונה חברת M-Systems הישראלית בראשות דב מורן.", claims)

    def test_infected_lead_block_has_the_members_without_heq(self):
        title, text = _page("hewiki_infected")
        claims = _claims("מי הם אינפקטד מאשרום?", title, text)
        self.assertIn("חברי ההרכב הם עמית דובדבני וארז אייזן.", claims)
        self.assertNotIn("ערך זה עוסק בלהקת הטראנס אינפקטד מאשרום.", claims)

    def test_eniac_designers_survive_the_initial(self):
        title, text = _page("enwiki_eniac")
        claims = _claims("Who designed ENIAC, and where was it unveiled?", title, text)
        self.assertTrue(any("John Mauchly and J. Presper Eckert" in c for c in claims), claims)


SAFARI = ("Safari - Apple\nEntertainment Accessories Support 0+ Safari Blazing fast.\n"
          "Safari is the best way to experience the internet on all your Apple devices.\n"
          "It brings robust customization options and powerful privacy protections.\n")


class TTopicGate(unittest.TestCase):
    """Scar 2026-09-25 (runs 223113, 152004): heq returns a span on EVERY page (its
    score is 0.0 even for the right answer), so apple.com/safari and a SoundCloud JS
    shell each got a "claim", their nav links were expanded, and the crawl walked
    soundcloud -> apple.com. A page that never names the question's subject (title
    or sentences) yields no claims: heq's span is dropped, so are the model's picks."""

    def test_off_topic_page_yields_nothing_even_with_a_span(self):
        span = "the best way to experience the internet"
        self.assertEqual(_claims("מי הם אינפקטד מאשרום?", "Safari - Apple", SAFARI, span=span), [])
        self.assertEqual(_claims("מי הם אינפקטד מאשרום?", "Safari - Apple", SAFARI, reply="2, 3"), [])

    def test_topical_page_keeps_the_span_and_the_picks(self):
        claims = _claims("מי הם אינפקטד מאשרום?", "X", PAGE, span="עמית דובדבני וארז אייזן")
        self.assertEqual(claims[0], "חברי ההרכב הם עמית דובדבני וארז אייזן.")   # the span's host first
        self.assertIn(D._claim_candidates(PAGE)[0], claims)                       # then the ranked lead

    def test_the_title_line_is_not_a_claim(self):
        title, text = _page("maariv_infected")
        claims = _claims("מי הם אינפקטד מאשרום?", title, text)
        self.assertNotIn(title, claims)
        self.assertTrue(claims)

    def test_synthesis_shows_the_hubs_own_sentences(self):
        cbu = {"https://he.wikipedia.org/wiki/x": {"title": "ניצחונות – ויקיפדיה",
                                                   "claims": [NZ_LEAD, BARKAN], "verified": []}}
        ans = D.synthesize(Q_NZ, cbu)
        self.assertIn(BARKAN, ans)
        self.assertIn(NZ_LEAD, ans)


if __name__ == "__main__":
    unittest.main()
