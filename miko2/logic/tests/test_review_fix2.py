# -*- coding: utf-8 -*-
"""FIX2 (2026-09-26): the adversarial review's BLOCK items, with the reviewer's
exact inputs (probe2.py, posted as claude-cli-REVIEW-807b).

B1  normalize.term_in's prefix rule (a shared 4+ letter stem, one form a prefix
    of the other, diff <= 4) let a genre/proper-noun question term match its
    common-noun ROOT: "הניצחון באירוויזיון היה של דנה אינטרנשיונל." came back
    VERIFIED for "מי היו הישראלים מאחורי ז'אנר הניצחונות?" (הניצחונות matched
    ניצחון) and the ranker picked "ישראל זכתה בניצחון השלישי שלה ..." on a
    Eurovision page.
B2  a 7-token non-terminal dash list item ("יהל שרמן – די ג'יי ישראלי מהסצנה")
    is above LABEL_MAX_WORDS=6, so sentences() glued it into the next paragraph
    and structure_claim parsed the glued monster: entity "יהל שרמן", attribute
    "...מהסצנה הסוגה מאופיינת ב-BPM גבוה של 145 בערך" -> VERIFIED with a false
    attribute. The implementer's own measurement (normalize.py, 2026-09-25
    23:30): every 5-8-word non-terminal line on 7 real pages was a TOC row /
    caption / infobox cell / nav -- never prose. A dash list row is
    self-contained, not the start of the next paragraph.
M3  the Astral decoy test passed only on a script mismatch: a Hebrew decoy
    ("אסטרל פרוג'קשן הוא הרכב ניצחונות מישראל.") and an English decoy against an
    English question both VERIFIED -- a class-membership claim whose only
    entity-attribute tie on the page is the claim's own sentence (P2's
    tautology, claim-pipeline diagnosis 22:55). And the Kraftwerk quote
    fragment "We are not the band." VERIFIED with entity "We": a pronoun is
    not an entity.
"""
import importlib
import json
import os
import sys
import tempfile

L = importlib.import_module("miko2.logic.logic")
N = importlib.import_module("miko2.logic.normalize")
J = importlib.import_module("miko2.logic.journal")

_M2 = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_M2, os.path.join(_M2, "logic")):
    if p not in sys.path:
        sys.path.insert(0, p)
import door_search as D  # noqa: E402

D._STATE["run_dir"] = tempfile.mkdtemp(prefix="miko-test-fix2-")

FX = os.path.join(_M2, "fixtures", "pages")

Q_NZ = "מי היו הישראלים מאחורי ז'אנר הניצחונות?"
Q_NZ_EN = "Who were the Israelis behind the nitzhonot genre?"
NZ_URL = "https://he.wikipedia.org/wiki/ניצחונות"
NZ_TITLE = "ניצחונות – ויקיפדיה"


def _page(name):
    with open(os.path.join(FX, name + ".txt"), encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------ B1
EURO = "הניצחון באירוויזיון היה של דנה אינטרנשיונל."
EURO_PAGE = ("אירוויזיון – ויקיפדיה\nאירוויזיון הוא תחרות זמר שנתית.\n"
             "ישראל זכתה בניצחון השלישי שלה באירוויזיון 1998 עם דנה אינטרנשיונל.\n"
             "הניצחון באירוויזיון היה של דנה אינטרנשיונל.\nהתחרות נערכת מאז 1956.\n")
EURO_TITLE = "אירוויזיון – ויקיפדיה"
EURO_URL = "https://he.wikipedia.org/wiki/אירוויזיון"


def test_b1_eurovision_win_sentence_is_not_verified_for_the_genre_question():
    out = L.verify_claims(Q_NZ, EURO_URL, EURO_TITLE, EURO_PAGE, [EURO])
    assert out[0]["ok"] is not True, out[0].get("reason")


def test_b1_eurovision_sentence_is_not_verified_even_on_the_genre_page():
    # the reviewer's exact probe: the sentence appended to the nitzhonot page
    out = L.verify_claims(Q_NZ, EURO_URL, EURO_TITLE,
                          _page("hewiki_nitzhonot") + "\n" + EURO + "\n", [EURO])
    assert out[0]["ok"] is not True, out[0].get("reason")


def test_b1_ranker_does_not_pick_the_win_sentence_on_a_eurovision_page():
    cands = D._claim_candidates(EURO_PAGE, title=EURO_TITLE)
    ranked = D._rank_by_question(Q_NZ, cands, title=EURO_TITLE)
    assert not any("ניצחון" in s for s in ranked), ranked


def test_b1_a_genre_term_does_not_match_its_common_noun_root():
    # the root cause at the matcher level: ניצחון (a win) is not ניצחונות (the genre)
    assert not N.term_in("הניצחונות", N.sentence_forms(EURO))
    # a one-letter plural/gender suffix still matches (the Barkan sentence kept
    # its ranking in the 2026-09-25 AFTER benchmark exactly via הישראלי/הישראלים)
    assert N.term_in("הישראלים", N.sentence_forms(
        "נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן."))


# ------------------------------------------------------------------ B2
GLUE_INPUT = ("אייל ברקן הוא די ג'יי ישראלי.\n"
              "יהל שרמן – די ג'יי ישראלי מהסצנה\n"
              "הסוגה מאופיינת ב-BPM גבוה של 145 בערך.\n")


def test_b2_a_dash_list_item_is_not_glued_into_the_next_paragraph():
    s = N.sentences(GLUE_INPUT)
    assert s == ["אייל ברקן הוא די ג'יי ישראלי.",
                 "יהל שרמן – די ג'יי ישראלי מהסצנה",
                 "הסוגה מאופיינת ב-BPM גבוה של 145 בערך."], s


def test_b2_the_standalone_item_has_no_false_attribute():
    item = next(x for x in N.sentences(GLUE_INPUT) if x.startswith("יהל שרמן"))
    c = J.structure_claim(item)
    assert c.entity == "יהל שרמן"
    assert "הסוגה" not in (c.attribute or ""), (c.entity, c.attribute)


def test_b2_the_reviewers_input_yields_no_false_verification():
    s = N.sentences(GLUE_INPUT)
    out = L.verify_claims(Q_NZ, NZ_URL, NZ_TITLE,
                          _page("hewiki_nitzhonot") + "\n" + GLUE_INPUT, s)
    for o in out:
        assert o["ok"] is not True, o


# ------------------------------------------------------------------ M3
HE_DECOY = "אסטרל פרוג'קשן הוא הרכב ניצחונות מישראל."
EN_DECOY = "Astral Projection is a nitzhonot act from Israel."


def test_m3_hebrew_astral_decoy_is_not_verified():
    out = L.verify_claims(Q_NZ, NZ_URL, NZ_TITLE,
                          _page("hewiki_nitzhonot") + "\n" + HE_DECOY + "\n", [HE_DECOY])
    assert out[0]["ok"] is not True, out[0].get("reason")


def test_m3_english_question_english_decoy_is_not_verified():
    out = L.verify_claims(Q_NZ_EN, NZ_URL, NZ_TITLE,
                          _page("hewiki_nitzhonot") + "\n" + EN_DECOY + "\n", [EN_DECOY])
    assert out[0]["ok"] is not True, out[0].get("reason")


def test_m3_a_pronoun_is_not_an_entity_kraftwerk_quote_fragment():
    c = "We are not the band."
    out = L.verify_claims("Who founded Kraftwerk, and in which city?",
                          "https://www.theguardian.com/music/2020/florian-schneider-obituary",
                          "Florian Schneider, Kraftwerk co-founder, dies aged 73",
                          _page("enwiki_kraftwerk") + "\n" + c + "\n", [c])
    assert out[0]["ok"] is not True, out[0].get("reason")
