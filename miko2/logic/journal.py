# -*- coding: utf-8 -*-
"""Read claims out of a dig.py run journal (journal.jsonl). stdlib only.

The journal stores claims as bare strings per URL. The logic layer judges
STRUCTURED claims (entity + attribute + source). `structure_claim` is a
small heuristic for that step; the door (K2) or an organ may do better.
"""
import json
import re

from .claims import Claim

# An encyclopedia lead puts a parenthetical between the name and the copula
# ("X (Hebrew: ...) is ...", "X (באנגלית: ...) הוא ..."), often followed by
# footnote markers ("ENIAC (...)[1][2] was"); both are skipped. The attribute
# keeps its own parentheticals verbatim, because P2 checks it against the page.
_PAREN = r"(?:\s*\([^()]*\))?(?:\[\d{1,3}\])*"
_HE_COPULA = r"(?:היא|הוא|הם|הן|היו|היה|הייתה|היתה)"
_ENTITY_ATTR_RES = [
    # "X is/are/was/were ... <attr>" — entity before the copula
    re.compile(r"^([A-Z][\w.'-]*(?: [\w.'-]+){0,4}?)" + _PAREN +
               r" (?:is|are|was|were|became|emerged as)\b(.+)$"),
    # Hebrew "X היא/הוא ..." — minimal
    re.compile(r"^([\w׳״\"'-]+(?: [\w׳״\"'-]+){0,3}?)" + _PAREN +
               r" " + _HE_COPULA + r"\b(.+)$"),
]
# Measured 2026-09-25 22:55 on the saved he.wikipedia/ניצחונות and דיסק_און_קי
# pages: the answer sentences were verb-initial passives with an agent
# ("נוצר ב... על ידי אייל ברקן" -- Hebrew pro-drop, the subject is the page's
# topic), object-first actives ("את המכשיר פיתחה ... דב מורן") and list items
# ("יהל שרמן (...) - בעברו יצר ..."). In all three the attribute is a VERBATIM
# slice of the sentence, so P2 can find entity and attribute in one page sentence.
_HE_PASSIVE = (r"נוצר|נוצרה|נוצרו|נוסד|נוסדה|נוסדו|הוקם|הוקמה|הוקמו|פותח|פותחה|פותחו|"
               r"הומצא|הומצאה|הומצאו|נבנה|נבנתה|נבנו|נכתב|נכתבה|נכתבו|הוקלט|הוקלטה|"
               r"הוקלטו|הופק|הופקה|הופקו|יוצר|יוצרה|יוצרו")
_HE_ACTIVE = (r"פיתח|פיתחה|פיתחו|המציא|המציאה|המציאו|בנה|בנתה|בנו|ייסד|ייסדה|ייסדו|"
              r"יסד|יסדה|יסדו|הקים|הקימה|הקימו|יצר|יצרה|יצרו|הפיק|הפיקה|הפיקו|כתב|"
              r"כתבה|כתבו|עיצב|עיצבה|עיצבו|תכנן|תכננה|תכננו|הקליט|הקליטה|הקליטו")
_AGENT_RES = [
    # "<passive verb> ... על ידי <agent>": attribute = the verbatim prefix, entity = agent
    re.compile(r"^((?:" + _HE_PASSIVE + r")\b[^.]*?)\s+על[ -]ידי\s+(.+?)\s*\.?$"),
    # "את <object> <active verb> [adverb] <agent>": attribute = prefix, entity = agent
    re.compile(r"^(את\s+.+?\s+(?:" + _HE_ACTIVE + r")\b(?:\s+(?:לראשונה|גם|רק|אז|לבסוף))?)"
               r"\s+(.+?)\s*\.?$"),
]
# "NAME (...) - description" list items (Wikipedia artist lists)
_DASH_ITEM_RE = re.compile(r"^([^\s\-–][^\-–]{0,60}?)" + _PAREN + r"\s+[-–]\s+(.+?)\s*\.?$")
_NIQQUD_RE = re.compile(r"[֑-ׇ]")
# a subject never starts with a particle, a preposition or a discourse noun
# ("את היום הראשון הם סיימו", "דוגמה לכך היא הטראק ..." -- both were VERIFIED);
# and a pronoun/demonstrative is never an ENTITY at all ("We are not the
# band." -- a Guardian quote fragment -- was VERIFIED with entity "We",
# review M3 2026-09-26)
_NOT_A_SUBJECT = frozenset((
    "את", "של", "על", "עם", "אם", "כי", "אבל", "גם", "רק", "אז", "כך", "אחרי", "לפני",
    "בין", "אצל", "מאז", "כאשר", "אשר", "זה", "זו", "זאת", "אלה", "יש", "אין", "לא", "כדי",
    "כמו", "דוגמה", "דוגמא", "example", "examples",
    "i", "we", "they", "he", "she", "it", "you",
    # v3 (15.11): the Hebrew pronouns too -- "היא הייתה זמרת." parsed with
    # entity "היא" (she) through the Hebrew copula pattern
    "אני", "אנחנו", "אנו", "אתה", "אתם", "אתן", "הוא", "היא", "הם", "הן",
    "this", "that", "these", "those", "there", "here"))


def _claim(text, url, entity, attribute):
    entity = entity.strip(" ,;:")
    if not entity or entity.split()[0].lower().strip("\"'") in _NOT_A_SUBJECT:
        return Claim(text=text, url=url)
    return Claim(text=text, entity=entity, attribute=attribute.strip(" ."), url=url)


def structure_claim(text, url=""):
    """Best-effort (entity, attribute) split of a free-text claim. The
    attribute is the whole predicate; P2 then checks the SPECIFIC noun the
    question asked about against it. Matching is niqqud-insensitive (the
    דיסק_און_קי lead is vocalised); the returned pieces are niqqud-free, and
    P2 normalises both sides the same way."""
    plain = _NIQQUD_RE.sub("", text).strip()
    for rx in _ENTITY_ATTR_RES:
        m = rx.match(plain)
        if m:
            return _claim(text, url, m.group(1), m.group(2))
    for rx in _AGENT_RES:
        m = rx.match(plain)
        if m:
            return _claim(text, url, m.group(2), m.group(1))
    m = _DASH_ITEM_RE.match(plain)
    if m and len(m.group(1).split()) <= 5:
        return _claim(text, url, m.group(1), m.group(2))
    return Claim(text=text, url=url)


def claims_from_journal(journal_path):
    out = []
    with open(journal_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("kind") != "claims":
                continue
            for c in ev.get("claims", []):
                out.append(structure_claim(c, url=ev.get("url", "")))
    return out
