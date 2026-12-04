# -*- coding: utf-8 -*-
"""normalize.sentences rebuilds the sentences the 22:00 extractor now emits.

Scars 2026-09-25 23:00 (MIKO bench baseline + claim-pipeline diagnosis, measured
on the saved he.wikipedia/ניצחונות, en.wikipedia/ENIAC and he.wikipedia/דיסק_און_קי
texts):
  - a line ending ".[1]" is not "terminal" -> it joins forward, and the q0011
    answer sentence ("... אייל ברקן.[1]") was glued to "הסוגה מאופיינת ..." (6/18
    sentences on that page were glued this way);
  - "J. Presper Eckert" is split at the initial -> the ENIAC claim lost "Eckert";
  - a SINGLE label line (title, heading, infobox cell, "ישראל ישראל") between two
    complete sentences is joined into the next sentence ("דיסק און קי דיסק און קי
    (באנגלית: ...) הוא ..."), which structure_claim can no longer parse.
The splitter was written for the OLD extractor (a line break at every link); the
fragment rule is kept only where a fragment is still possible: a label whose next
line CONTINUES it, or a lone label in the middle of a running sentence.
"""
from miko2.logic.normalize import sentences, contains_span

NZ = ("ניצחונות הוא סגנון טראנס המבוסס על גואה טראנס. "
      "נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן.[1]\n"
      "הסוגה מאופיינת ב-BPM גבוה של 145 בערך, ושלא כמו ז'אנרים פופולריים אחרים של טראנס.\n")
BARKAN = "נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן."


def test_footnote_after_the_period_ends_the_sentence():
    s = sentences(NZ)
    assert BARKAN in s
    assert s[0] == "ניצחונות הוא סגנון טראנס המבוסס על גואה טראנס."
    assert s[2].startswith("הסוגה מאופיינת")
    assert not any("[1]" in x for x in s)
    # P1 still finds the cut sentence verbatim in the page
    assert contains_span(NZ, BARKAN)


def test_initial_does_not_split_a_name():
    text = ("ENIAC was designed by John Mauchly and J. Presper Eckert to calculate "
            "artillery firing tables.[7][8] However, its first program was a study.\n")
    s = sentences(text)
    assert s[0] == ("ENIAC was designed by John Mauchly and J. Presper Eckert to "
                    "calculate artillery firing tables.")
    assert s[1] == "However, its first program was a study."


def test_lone_label_between_sentences_is_a_heading_not_a_fragment():
    text = ("דיסק און קי\n"
            "דיסק און קי (באנגלית: DiskOnKey) הוא מכשיר זעיר לאחסון נתונים למחשב.\n"
            "היסטוריה\n"
            "[עריכת קוד מקור | עריכה]\n"
            "את המכשיר פיתחה לראשונה חברת M-Systems הישראלית בראשות דב מורן.\n")
    s = sentences(text)
    assert s == ["דיסק און קי (באנגלית: DiskOnKey) הוא מכשיר זעיר לאחסון נתונים למחשב.",
                 "את המכשיר פיתחה לראשונה חברת M-Systems הישראלית בראשות דב מורן."]


def test_list_item_ending_with_a_footnote_stands_alone():
    text = ("Agneton (שם הבמה של אליאס גיטץ)[2]\n"
            "יוון יוון\n"
            "הפופולריות של הסצנה היוונית עלתה בראשית שנות ה-2000.\n")
    s = sentences(text)
    assert s == ["Agneton (שם הבמה של אליאס גיטץ)",
                 "הפופולריות של הסצנה היוונית עלתה בראשית שנות ה-2000."]


def test_old_extractor_fragments_are_still_rebuilt():
    # a label followed by a CONTINUATION line, and a lone label inside a running
    # sentence (the 2026-09-25 hewiki fixture was saved by the old extractor)
    text = ("יהל שרמן\n(מוכר בשם הבמה\n\"DJ Yahel\"\n) - בעברו יצר מספר טרקים.\n"
            "הסגנון נוצר בשנות ה-90 בישראל על ידי\nאייל ברקן\nוחבריו.\n")
    s = sentences(text)
    assert s == ['יהל שרמן (מוכר בשם הבמה "DJ Yahel" ) - בעברו יצר מספר טרקים.',
                 "הסגנון נוצר בשנות ה-90 בישראל על ידי אייל ברקן וחבריו."]


def test_closing_quote_after_the_period_is_terminal():
    text = 'הופיע תחת השם "Doctor Acid". שיתף פעולה עם Indra.\n'
    assert sentences(text) == ['הופיע תחת השם "Doctor Acid".', "שיתף פעולה עם Indra."]


# Measured 2026-09-25 23:30 on the saved en.wikipedia/ENIAC, en.wikipedia/Kraftwerk
# and he.wikipedia/דיסק_און_קי texts (miko2/fixtures/pages): the lead sentence of
# each page was glued to the caption / infobox lines above it, or cut at "lit.".
ENIAC_LEAD = ("ENIAC (/ˈɛniæk/; Electronic Numerical Integrator and Computer)[1][2] was the "
              "first programmable, electronic, general-purpose digital computer, completed in 1945.")
KW_LEAD = ("Kraftwerk (German pronunciation: [ˈkʁaftvɛʁk] ⓘ, lit. 'power plant') is a German "
           "electronic band formed in Düsseldorf in 1970 by Ralf Hütter and Florian Schneider.")


def test_caption_ending_with_a_paren_does_not_swallow_the_lead():
    text = ("Built\n1945\n"
            "Glenn A. Beck (background) and Betty Snyder (foreground) program ENIAC in BRL "
            "building 328. (U.S. Army photo, ca. 1947–1955)\n"
            + ENIAC_LEAD + " Other computers had some of these features.\n")
    s = sentences(text)
    assert ENIAC_LEAD in s
    assert "Glenn A. Beck (background) and Betty Snyder (foreground) program ENIAC in BRL building 328." in s
    assert "(U.S. Army photo, ca. 1947–1955)" in s


def test_lit_abbreviation_does_not_split_the_lead():
    s = sentences("Website\nkraftwerk.com\n" + KW_LEAD + " Widely considered innovators, Kraftwerk was among the first.\n")
    assert s == [KW_LEAD, "Widely considered innovators, Kraftwerk was among the first."]


def test_short_caption_lines_before_the_lead_are_labels():
    text = ("7\nמתג הגנה מפני כתיבה (בחלק מהמכשירים)\n8\nמקום לשבב זיכרון הבזק נוסף\n"
            "דיסק און קי ושני כרטיסי זיכרון\nדיסק און קי מפורק\n"
            "דִּיסְק אוֹן קִי (לפי האקדמיה ללשון העברית: הֶחְסֵן נַיָּד) הוא מכשיר זעיר לאחסון נתונים למחשב.\n")
    s = sentences(text)
    assert s == ["דִּיסְק אוֹן קִי (לפי האקדמיה ללשון העברית: הֶחְסֵן נַיָּד) הוא מכשיר זעיר לאחסון נתונים למחשב."]
