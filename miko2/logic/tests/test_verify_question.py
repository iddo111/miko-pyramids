# -*- coding: utf-8 -*-
"""VERIFIED must mean "about the question's subject", not "the regex found a copula".

Measured 2026-09-25 22:55 (claim-pipeline diagnosis, offline replay of all 104
candidate sentences of the q0010/q0011 pages): VERIFIED == structure_claim parsed,
12/12. P2 is tautological on page sentences (entity and attribute are substrings
of the very sentence it checks), so "את היום הראשון הם סיימו עם שורה של שיתופי
פעולה" (maariv, a festival's first day) and "Scrobbling is when Last.fm tracks..."
were VERIFIED for "מי הם אינפקטד מאשרום?", and the decoy "Astral Projection is a
nitzhonot act from Israel" appended to the ניצחונות page was ACCEPTED.
"""
import importlib
import json
import os

import pytest

L = importlib.import_module("miko2.logic.logic")

FX = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "fixtures", "pages"))


def _page(name):
    with open(os.path.join(FX, "index.json"), encoding="utf-8") as f:
        idx = json.load(f)[name]
    with open(os.path.join(FX, name + ".txt"), encoding="utf-8") as f:
        return idx["url"], idx["title"], f.read()


def _ok(question, page, claim, extra=""):
    url, title, text = _page(page)
    out = L.verify_claims(question, url, title, text + extra, [claim])
    return out[0]["ok"], out[0].get("reason", "")


Q_NZ = "מי היו הישראלים מאחורי ז'אנר הניצחונות?"
Q_IM = "מי הם אינפקטד מאשרום?"


def test_decoy_about_another_band_is_not_verified():
    decoy = "Astral Projection is a nitzhonot act from Israel."
    ok, why = _ok(Q_NZ, "hewiki_nitzhonot", decoy, extra="\n" + decoy + "\n")
    assert ok is not True, why


def test_festival_first_day_is_not_verified_for_a_who_are_they_question():
    c = ("את היום הראשון הם סיימו עם שורה של שיתופי פעולה והרבה מאוד אנרגיה לקראת "
         "שני הימים הנוספים של הפסטיבל בפארק הירדן.")
    ok, why = _ok(Q_IM, "maariv_infected", c)
    assert ok is None, why          # unverified, never rejected: the page does say it


def test_greek_act_on_the_genre_page_is_not_verified():
    ok, why = _ok(Q_NZ, "hewiki_nitzhonot", "Darma - קוסטאס גאבאלאקיס ותאודוריס צימאס.")
    assert ok is None, why


@pytest.mark.parametrize("question,page,claim", [
    (Q_IM, "hewiki_infected", "חברי ההרכב הם עמית דובדבני וארז אייזן."),             # anaphor on the subject's page
    ("Who founded Kraftwerk, and in which city?", "enwiki_kraftwerk",
     "Kraftwerk (German pronunciation: [ˈkʁaftvɛʁk] ⓘ, lit. 'power plant') is a German "
     "electronic band formed in Düsseldorf in 1970 by Ralf Hütter and Florian Schneider."),
    ("Who designed ENIAC, and where was it unveiled?", "enwiki_eniac",
     "ENIAC (/ˈɛniæk/; Electronic Numerical Integrator and Computer)[1][2] was the first "
     "programmable, electronic, general-purpose digital computer, completed in 1945."),  # footnotes after the paren
    ("מי המציא את הדיסק און קי?", "hewiki_diskonkey",
     "דִּיסְק אוֹן קִי (לפי האקדמיה ללשון העברית: הֶחְסֵן נַיָּד, ובקיצור הֶחְסֵן) הוא מכשיר זעיר "
     "לאחסון נתונים למחשב, המשתמש בזיכרון הֶבְזֵק (Flash) לאחסון נתונים ובממשק ה-USB של "
     "המחשב להעברתם אל המחשב או ממנו[1]."),                                            # niqqud
    ("מי המציא את הדיסק און קי?", "hewiki_diskonkey",
     "את המכשיר פיתחה לראשונה חברת M-Systems הישראלית בראשות דב מורן."),               # OVS + anaphor
    (Q_NZ, "hewiki_nitzhonot", "נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן."),  # pro-drop passive + agent
    (Q_NZ, "hewiki_nitzhonot",
     'יהל שרמן (מוכר בשם הבמה "DJ Yahel") - בעברו יצר מספר טרקים בסגנון הניצחונות.'),   # dash list item
])
def test_sentences_about_the_subject_verify(question, page, claim):
    ok, why = _ok(question, page, claim)
    assert ok is True, why
