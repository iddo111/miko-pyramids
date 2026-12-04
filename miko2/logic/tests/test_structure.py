# -*- coding: utf-8 -*-
"""structure_claim finds entity/attribute across a parenthetical after the entity.

Scar 2026-09-25 22:30 (MIKO "why 0 verified"): once claims became real page
sentences, every Wikipedia lead came back "P1 ok; P2/P3 skipped (no
entity/attribute)" -- leads put a parenthetical between the name and the copula:
"אינפקטד מאשרום (באנגלית: Infected Mushroom, ...) הוא הרכב ..." and
"Infected Mushroom (Hebrew: ...) is an Israeli musical duo ...".
"""
from miko2.logic.journal import structure_claim

HE = ('אינפקטד מאשרום (באנגלית: Infected Mushroom, מילולית: פטריה נגועה, מכונה "אינפקטד" '
      'ובקיצור "IM") הוא הרכב טראנס פסיכדלי ומוזיקה אלקטרונית ישראלי, בעל מוניטין בין-לאומי.')
EN = ("Infected Mushroom (Hebrew: אינפקטד מאשרום) is an Israeli musical duo formed in Haifa "
      "in 1996 by producers Erez Eisen (ארז אייזן) and Amit Duvdevani (עמית דובדבני).")


def test_hebrew_lead_with_parenthetical():
    c = structure_claim(HE)
    assert c.entity == "אינפקטד מאשרום"
    assert c.attribute.startswith("הרכב טראנס פסיכדלי")


def test_english_lead_keeps_inner_parentheticals_verbatim():
    c = structure_claim(EN)
    assert c.entity == "Infected Mushroom"
    assert c.attribute.startswith("an Israeli musical duo")
    assert "Erez Eisen (ארז אייזן)" in c.attribute      # P2 checks the attribute against the page


def test_plain_copula_unchanged():
    assert structure_claim("Nitzhonot is a subgenre of psytrance.").entity == "Nitzhonot"
    assert structure_claim("ניצחונות הוא סגנון של טראנס.").entity == "ניצחונות"


# Measured 2026-09-25 22:55 on the saved ניצחונות page: 92/104 page sentences did
# not parse -- 15 had a copula the regex missed (היה/הייתה, subjects that start
# with את), 11 were verb-initial ("נוצר ב... על ידי ..."), 5 were "NAME (...) - desc"
# list items; the answer sentences (אייל ברקן, יהל שרמן, Astrix) were among them.

def test_dash_list_item():
    c = structure_claim('יהל שרמן (מוכר בשם הבמה "DJ Yahel") - בעברו יצר מספר טרקים בסגנון הניצחונות.')
    assert c.entity == "יהל שרמן"
    assert c.attribute == "בעברו יצר מספר טרקים בסגנון הניצחונות"
    assert structure_claim("Darma - קוסטאס גאבאלאקיס ותאודוריס צימאס.").entity == "Darma"


def test_verb_initial_passive_with_agent():
    c = structure_claim("נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן.")
    assert c.entity.endswith("אייל ברקן")
    assert c.attribute == "נוצר בשנות ה-90 בישראל"      # verbatim, so P2 finds it in the page


def test_object_first_active_sentence():
    c = structure_claim("את המכשיר פיתחה לראשונה חברת M-Systems הישראלית בראשות דב מורן.")
    assert c.entity.endswith("דב מורן")
    assert c.attribute.startswith("את המכשיר פיתחה")


def test_past_copula_and_footnotes_after_the_parenthetical():
    assert structure_claim("האלבום היה להיט גדול בישראל.").entity == "האלבום"
    c = structure_claim("ENIAC (Electronic Numerical Integrator and Computer)[1][2] was the first computer.")
    assert c.entity == "ENIAC"
    assert c.attribute.startswith("the first computer")


def test_niqqud_does_not_hide_the_entity():
    c = structure_claim("דִּיסְק אוֹן קִי (לפי האקדמיה: הֶחְסֵן נַיָּד) הוא מכשיר זעיר לאחסון נתונים.")
    assert c.entity == "דיסק און קי"


def test_a_subject_cannot_start_with_a_function_word():
    assert structure_claim("את היום הראשון הם סיימו עם שורה של שיתופי פעולה.").entity == ""
    assert structure_claim("דוגמה לכך היא הטראק Dancing with Kadafi.").entity == ""
