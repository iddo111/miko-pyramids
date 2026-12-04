# -*- coding: utf-8 -*-
"""Text normalization for the logic gates. stdlib only.

P1 compares a claim's supporting span against fetched page text. Both sides
must be normalized the same way before comparison: unicode NFKC, casefold,
Hebrew niqqud stripped, quotes/dashes unified, whitespace collapsed.
"""
import re
import unicodedata

NIQQUD_RE = re.compile(r"[֑-ׇ]")  # Hebrew points/accents
WS_RE = re.compile(r"\s+")

_QUOTE_MAP = {
    "“": '"', "”": '"', "„": '"', "״": '"', "׳": "'",
    "‘": "'", "’": "'", "–": "-", "—": "-", "−": "-",
}


def normalize(text):
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    for a, b in _QUOTE_MAP.items():
        t = t.replace(a, b)
    t = NIQQUD_RE.sub("", t)
    t = WS_RE.sub(" ", t)
    return t.casefold().strip()


def normalize_punct_light(text):
    """Like normalize(), but also drops punctuation that LLM-extracted claims
    routinely add or drop around the verbatim words (bullets, asterisks,
    trailing periods). Word characters and spaces are kept."""
    t = normalize(text)
    return WS_RE.sub(" ", re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)).strip()


def contains_span(page_text, span):
    """P1's core: is `span` found verbatim (normalized) inside `page_text`?
    Tries strict normalization first, then punctuation-light."""
    if not span:
        return False
    p = normalize(page_text)
    s = normalize(span)
    if s and s in p:
        return True
    s2 = normalize_punct_light(span)
    return bool(s2) and s2 in normalize_punct_light(page_text)


# A statement ends with . ! ? … (optionally closed by a quote/paren), then any
# footnote markers -- or with a bare footnote marker (Wikipedia list items and
# table cells: 'Agneton (שם הבמה של אליאס גיטץ)[2]'). Scar 2026-09-25 23:00: with
# the plain [.!?…]$ a line ending '.[1]' was "not terminal", joined forward, and
# the a dev question answer sentence was glued to the next paragraph (6/18 sentences on
# the saved he.wikipedia/ניצחונות page).
_FOOT = r"(?:\[\d{1,3}\])"
TERMINAL_RE = re.compile(r"(?:[.!?…][\"'”’»)]?|" + _FOOT + r")" + _FOOT + r"*$")
# A LONG line ending in ")" with no period is a caption or an infobox value
# ("Glenn A. Beck ... program ENIAC in BRL building 328. (U.S. Army photo, ca.
# 1947–1955)"), complete in itself -- measured 23:30 on the saved ENIAC page,
# where it was glued in front of the lead. Short ones ("(Top)", "(1947–1955)")
# stay labels: _is_label sees them first.
_ENDS_STATEMENT_RE = re.compile(r"(?:[.!?…][\"'”’»)]?|" + _FOOT + r"|\))" + _FOOT + r"*$")
_TRAILING_FOOT_RE = re.compile(_FOOT + r"+$")
# split between sentences: after .!?… (+ optional closing quote) and any footnote
# markers, at whitespace. Two fixed-width lookbehinds because re demands it.
_SPLIT_RE = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"'”’»)]))" + _FOOT + r"*\s+")
# a piece ending in an initial ("J.", "U.S.") or an abbreviation is not a
# sentence end; neither is a split whose next piece starts in lowercase
# ("lit. 'power plant')" cut the Kraftwerk lead in two, measured 23:30)
_ABBREV_END_RE = re.compile(
    r"(?:^|[^\w])(?:[A-Z]|Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|No|Inc|Ltd|Co|"
    r"lit|cf|ca|approx|e\.g|i\.e)\.$")
_LOWER_START_RE = re.compile(r"^[\"'(]*[a-z]")
_BRACKET_LINE_RE = re.compile(r"^\[.*\]$")   # '[עריכת קוד מקור | עריכה]'
# Measured 2026-09-25 23:30 on 7 saved pages (miko2/fixtures/pages): every one
# of the 70 lines with 5-8 words and no terminal punctuation was a TOC row, a
# caption, an infobox cell or nav -- none was prose. 6 keeps a 7-word
# old-extractor fragment (test_sentences) a fragment.
LABEL_MAX_WORDS = 6

# A "NAME - description" list row with no terminal punctuation ("יהל שרמן –
# די ג'יי ישראלי מהסצנה") is a SELF-CONTAINED item, like a label -- never the
# start of the next paragraph. Scar 2026-09-26 (review B2): a 7-token row is
# above LABEL_MAX_WORDS, so it joined forward and the glued monster
# ("...מהסצנה הסוגה מאופיינת ב-BPM גבוה ...") structured as entity "יהל שרמן"
# with a false attribute and was VERIFIED. The 23:30 measurement stands: every
# 5-8-word non-terminal line on 7 real pages was a list/label row, not prose.
_DASH_LINE_RE = re.compile(r"^[^\s\-–—][^\-–—]{0,80}?\s[-–—]\s+\S")
_DASH_LINE_MAX_WORDS = 8


def _is_label(line):
    """A short fragment with no terminal punctuation: a header, tag, caption
    or nav crumb — NOT prose (e.g. 'Nitzhonot', '130-150 BPM', 'The Pioneers').
    A whole line in square brackets is a wiki edit link, a label too."""
    if _BRACKET_LINE_RE.match(line):
        return True
    return len(line.split()) <= LABEL_MAX_WORDS and not TERMINAL_RE.search(line)


def _continuation(line):
    """Does this line CONTINUE the previous fragment rather than start a new
    statement? Measured 2026-09-25 on the saved pages: real continuations
    begin with closing punctuation or a lowercase letter ('") - בעברו...',
    '. נוצר ב...'), while a tag list is followed by a fresh capitalized
    sentence ('The Tel Aviv duo...'). Hebrew has no case, so a Hebrew-letter
    start is treated as a new statement."""
    ch = line[0]
    return not ch.isalnum() or ch.islower()


_BINDS_FORWARD_RE = re.compile(r"[(\[\"'“‘,:;–—-]$")


def _binds_forward(line):
    """A line ending in an opening bracket/quote, a comma, a colon or a dash
    cannot end a statement: whatever follows continues it ('(מוכר בשם הבמה "'
    + 'DJ Yahel' + '") - ...' in the old-extractor hewiki fixture)."""
    return bool(_BINDS_FORWARD_RE.search(line))


# ------------------------------------------------------- question terms
# Shared by the door's sentence ranker (door_search._rank_by_question), its
# answer filter and logic.verify_claims -- ONE matcher, so "on topic" means the
# same thing everywhere (FIVE LAWS #1). Scar 2026-09-25 23:00: the door's own
# tokenizer split ז'אנר into "אנר", counted מאחורי as content and could not
# match הישראלים to הישראלי/בישראל; a dev question read he.wikipedia/ניצחונות and
# extracted nothing from it (bench baseline 0/4 facts).
_TOKEN_RE = re.compile(r"[\w֐-׿]+(?:['׳’][\w֐-׿]+)*")
_HE_PREFIX_RE = re.compile(r"^[והבכלמש]{1,2}(?=[א-ת]{3,})")
_FINALS = str.maketrans("םןץףך", "מנצפכ")

# question-frame words: they shape the question, they never name its subject
Q_STOP = frozenset((
    "מי", "מה", "מתי", "איך", "כיצד", "למה", "מדוע", "איפה", "היכן", "כמה", "האם", "איזה",
    "איזו", "אילו", "הם", "הן", "הוא", "היא", "את", "של", "על", "עם", "זה", "זו", "זאת",
    "אלה", "היה", "היו", "הייתה", "היתה", "מאחורי", "אחרי", "לפני", "בין", "אצל", "כדי",
    "אשר", "כאשר", "אם", "כי", "גם", "רק", "או", "כל", "עוד", "כבר", "אז", "כך", "כמו",
    "יש", "אין", "לא", "כן", "אותו", "אותה", "אותם", "שלו", "שלה", "שלהם", "ידי",
    "who", "whom", "whose", "what", "which", "when", "where", "why", "how", "is", "are",
    "was", "were", "be", "been", "being", "the", "a", "an", "of", "and", "or", "but", "in",
    "on", "at", "to", "for", "by", "with", "from", "as", "into", "did", "does", "do", "has",
    "have", "had", "it", "its", "his", "her", "their", "they", "he", "she", "this", "that",
    "these", "those", "not", "so", "if", "behind"))
# weak terms count for ranking but never anchor a page nor prove a sentence is
# about the subject: nationality, ordinals and answer-slot nouns ("in which
# city") sit in half of Iddo's questions and in half of every news title.
WEAK_TERMS = frozenset((
    "ישראל", "ישראלי", "ישראלית", "ישראלים", "ישראליות", "israel", "israeli", "israelis",
    "עולם", "world", "ראשון", "ראשונה", "ראשונים", "ראשונות", "first", "שנה", "שנת", "שנים",
    "year", "years", "עיר", "city", "מקום", "place", "אנשים", "people", "name", "שם"))
# definite nouns and sentence-initial pronouns that point back at the page's
# subject; verb-initial passives are Hebrew pro-drop ("נוצר ... על ידי" = "[it]
# was created by"), the subject being the discourse topic.
ANAPHOR_RE = re.compile(
    r"(?:^|[\s\"'(])(?:ההרכב|הלהקה|הצמד|השלישייה|הקבוצה|הסגנון|הז'אנר|הסוגה|הזרם|"
    r"החברה|המכשיר|ההתקן|המכונה|המוצר|הפרויקט|הטכנולוגיה|"
    r"the (?:band|group|duo|trio|genre|style|company|device|machine|project|technology))"
    r"(?=$|[\s,.;:\"')])|"
    r"^(?:הם|היא|הוא|נוצר|נוצרה|נוסד|נוסדה|הוקם|הוקמה|פותח|פותחה|הומצא|הומצאה|"
    r"It|They|He|She)\b", re.I)


def tokens(text):
    """Lowercased content tokens, niqqud stripped, inner apostrophes kept
    (ז'אנר, ג'יי, O'Brien)."""
    t = NIQQUD_RE.sub("", text or "").lower()
    return [w for w in _TOKEN_RE.findall(t) if len(w) >= 2]


def stem(tok):
    """A token without its Hebrew proclitics (ו/ה/ב/כ/ל/מ/ש)."""
    return _HE_PREFIX_RE.sub("", tok)


def _cmp(tok):
    """Comparison form: final letters unified so ניצחון is a prefix of ניצחונות."""
    return tok.translate(_FINALS)


def question_terms(question):
    """The question's content words, in order, no duplicates."""
    out = []
    for w in tokens(question):
        # v3 (15.11): a stopword behind a proclitic is still a stopword
        # ("ובאיזו", "לאיזה", "מהיכן" were counted as subject terms)
        if w not in Q_STOP and stem(w) not in Q_STOP and w not in out:
            out.append(w)
    return out


def is_weak(term):
    return term in WEAK_TERMS or stem(term) in WEAK_TERMS


def sentence_forms(text):
    """Every token of a sentence, raw and prefix-stripped."""
    forms = set()
    for w in tokens(text):
        forms.add(_cmp(w))
        forms.add(_cmp(stem(w)))
    return forms


def term_in(term, forms, strict=False):
    """Does a question term occur in a sentence's forms? Exact (raw or
    prefix-stripped) always; unless strict, also a shared stem of 4+ letters
    where one form is a prefix of the other and they differ by at most 4
    letters. The two directions are not equal: the sentence may INFLECT the
    question's term freely (ז'אנר -> ז'אנרים, kraftwerk -> kraftwerk's), but it
    may not REDUCE the term to a shorter root dropping more than 20% of its
    letters -- a one-letter suffix is fine (הישראלי -> הישראלים, 6/7). Scar
    2026-09-26 (review B1): without that floor a genre/proper-noun question
    term matched its common-noun ROOT (הניצחונות the genre, 8 letters, matched
    ניצחון a Eurovision win, 6 -- 75%), and "הניצחון באירוויזיון היה של דנה
    אינטרנשיונל." was VERIFIED for the genre question. Not a morphology:
    המציא/הומצא do NOT match, founded/formed do NOT match, designed/design
    (75%) do NOT match (stated limit)."""
    if _cmp(term) in forms or _cmp(stem(term)) in forms:
        return True
    if strict:
        return False
    qs = _cmp(stem(term))
    if len(qs) < 4:
        return False
    for f in forms:
        if len(f) < 4 or abs(len(f) - len(qs)) > 4:
            continue
        if f.startswith(qs):
            return True
        if len(f) >= 0.8 * len(qs) and qs.startswith(f):
            return True
    return False


def anchored_terms(question, title):
    """The question's strong terms that the page TITLE names exactly: on
    such a page every sentence is about the subject already."""
    if not title:
        return set()
    tf = sentence_forms(title)
    return {t for t in question_terms(question)
            if not is_weak(t) and term_in(t, tf, strict=True)}


def names_subject(question, title, sentence):
    """Is this sentence about the question's subject? It names a strong
    question term itself, or it sits on the subject's own page (title
    anchored) and points back at the subject with an anaphor. Used by the
    door to decide what the answer may show and by logic.verify_claims to
    decide what may count as VERIFIED (2026-09-25: a maariv sentence about a
    festival's first day was 'verified' for a question about the band)."""
    strong = [t for t in question_terms(question) if not is_weak(t)]
    if not strong:
        return True          # nothing to anchor on: do not gate
    sf = sentence_forms(sentence)
    if any(term_in(t, sf) for t in strong):
        return True
    if anchored_terms(question, title):
        return bool(ANAPHOR_RE.search(sentence.strip()))
    return False


# Cross-language concept bridges for the DOOR's ranking only (FIX3 2026-09-26).
# Live scar a dev question: the question's only subject token was the Latin acronym
# "ai"; he.wikipedia writes "בינה מלאכותית", en.wikipedia writes "artificial
# intelligence" and "built" -- the lexical ranker matched only kaza-web's SEO
# prose (which writes "AI"), so junk outranked every encyclopedia and the
# answer was 5 unverified bullets, one false. These bridges are used by the
# door's sentence ranker, topicality gate and link prior -- NEVER by the
# verification gates (names_subject/anchored_terms keep their exact semantics;
# verify stays verbatim-and-copula, ranking gets smarter).
TERM_BRIDGE = {
    "ai": ("artificial", "intelligence", "בינה", "מלאכותית"),
    "בינה": ("ai", "artificial", "intelligence"),
    "מלאכותית": ("ai", "artificial", "intelligence"),
    "artificial": ("ai",),
    "intelligence": ("ai",),
    "בנה": ("built", "build", "designed", "created", "made"),
    "בנתה": ("built",), "בנו": ("built",), "נבנה": ("built",), "נבנתה": ("built",),
    "built": ("בנה", "בנתה", "בנו", "נבנה"),
    "המציא": ("invented", "invent"), "המציאה": ("invented",), "המציאו": ("invented",),
    "invented": ("המציא", "המציאה", "המציאו"),
    "ייסד": ("founded",), "ייסדה": ("founded",), "ייסדו": ("founded",),
    "יסד": ("founded",), "הקים": ("founded", "established", "formed"),
    "הקימה": ("founded", "established", "formed"), "הקימו": ("founded", "established", "formed"),
    "founded": ("ייסד", "הקים", "נוסד", "נוסדה"),
    "נוסד": ("founded", "established"), "נוסדה": ("founded", "established"),
    "פיתח": ("developed", "develop"), "פיתחה": ("developed",), "פיתחו": ("developed",),
    "developed": ("פיתח", "פיתחה", "פיתחו"),
    "תכנן": ("designed",), "עיצב": ("designed",),
    "designed": ("תכנן", "עיצב", "בנה"),
    "created": ("בנה", "יצר"), "יצר": ("created", "made"),
    "ראשון": ("first",), "ראשונה": ("first",), "ראשונים": ("first",),
    "first": ("ראשון", "ראשונה"),
    "עולם": ("world",), "world": ("עולם",),
    "מכונה": ("machine",), "מכונת": ("machine",), "כונת": ("machine",),
    "machine": ("מכונה", "מכונת"),
    "למידת": ("learning",), "למידה": ("learning",), "לומדת": ("learning",),
    "learning": ("למידת", "למידה", "לומדת"),
    "עצבית": ("neural",), "neural": ("עצבית",),
    "רשת": ("network", "net"), "network": ("רשת",), "net": ("רשת",),
}


def term_bridge(term):
    """The term plus its cross-language bridge alternates (TERM_BRIDGE above).
    Ranking-only: a group counts as covered when ANY alternate occurs."""
    out = {term}
    for key in (term, stem(term)):
        out |= set(TERM_BRIDGE.get(key, ()))
    return out


# -------------------------------------------- verify on-topic (FIX-ALL K4)
# Live scar a dev question (2026-09-26 16:04, rolled back 16:07; replayed and proven
# 2026-09-27 with the live tree's own code on eran3): names_subject's ONE
# strong-token pass let FOUR off-topic sentences verify and lead the answer
# to "מי בנה את ה-AI הראשון בעולם" -- Burj Khalifa's height (המבנה, "the
# building", stem()s to the question verb בנה, "built"), generative-AI
# datacenters, AI-assisted dev and neuro-symbolic AI (each carrying the bare
# token "ai" and nothing of the built-frame). For the VERIFIED stamp the
# subject must be named EXACTLY (a raw token or a bridge alternate, never a
# stem artifact), and when the question asks a making-frame (built /
# invented / founded / designed ...) about a GENERIC subject (a bridged
# concept-word like ai, not a proper noun like ENIAC), the sentence must
# also PLAY that frame. The door's display gate keeps names_subject,
# unchanged; this module only gains the stricter verify-side check.
FRAME_FAMILIES = (
    # build / make (בנה already bridges to these in TERM_BRIDGE)
    frozenset(("בנה", "בנתה", "בנו", "נבנה", "נבנתה", "נבנו",
               "built", "build", "designed", "created", "made")),
    # invent / develop ("מי המציא את הדיסק און קי" answers with "פיתחה",
    # measured on the saved he.wiki page 2026-09-25)
    frozenset(("המציא", "המציאה", "המציאו", "הומצא", "הומצאה", "הומצאו",
               "invented", "invent",
               "פיתח", "פיתחה", "פיתחו", "פותח", "פותחה",
               "developed", "develop")),
    # found / establish (Kraftwerk's lead says "formed", measured 2026-09-25)
    frozenset(("ייסד", "ייסדה", "ייסדו", "יסד", "יסדה", "יסדו",
               "נוסד", "נוסדה", "נוסדו",
               "הקים", "הקימה", "הקימו", "הוקם", "הוקמה", "הוקמו",
               "founded", "established", "formed")),
    # design
    frozenset(("תכנן", "תכננה", "תכננו", "עיצב", "עיצבה", "עיצבו",
               "designed")),
    # create / produce
    frozenset(("יצר", "יצרה", "יצרו", "יוצר", "יוצרה", "יוצרו",
               "נוצר", "נוצרה", "נוצרו", "created", "made",
               "הפיק", "הפיקה", "הפיקו", "הופק", "הופקה", "produced")),
    # write
    frozenset(("כתב", "כתבה", "כתבו", "נכתב", "נכתבה", "נכתבו",
               "wrote", "written")),
    # record
    frozenset(("הקליט", "הקליטה", "הקליטו", "הוקלט", "הוקלטה", "recorded")),
)

_FRAME_OF = {}
for _fam in FRAME_FAMILIES:
    for _m in _fam:
        _FRAME_OF.setdefault(_cmp(_m), set()).add(id(_fam))
_FRAME_OF = {k: tuple(v) for k, v in _FRAME_OF.items()}
_FAM_BY_ID = {id(f): f for f in FRAME_FAMILIES}

_STEM1_RE = re.compile(r"^[והבכלמש](?=[א-ת]{3,})")


def _stem1(tok):
    """At most ONE proclitic, unlike stem()'s two: המבנה -> מבנה (never בנה),
    while שבנה -> בנה still resolves. The two-char strip turned the Burj
    Khalifa page's first word into the question's verb (scar a dev question)."""
    return _STEM1_RE.sub("", tok)


def frame_families(term):
    """The making-frame families the term belongs to (built / invented /
    founded / designed ...), else ()."""
    out = []
    for key in (_cmp(term), _cmp(stem(term))):
        for fid in _FRAME_OF.get(key, ()):
            fam = _FAM_BY_ID[fid]
            if fam not in out:
                out.append(fam)
    return tuple(out)


def frame_cover(frame_terms, sentence):
    """Does the sentence PLAY one of the question's making-frames? A raw
    token or a one-proclitic form of it must be a family member (המבנה and
    מבנה never count as בנה; the English "create" is not "created")."""
    forms = set()
    for w in tokens(sentence):
        forms.add(_cmp(w))
        forms.add(_cmp(_stem1(w)))
    for t in frame_terms:
        for fam in frame_families(t):
            if any(_cmp(m) in forms for m in fam):
                return True
    return False


def verify_on_topic(question, title, sentence):
    """May this sentence carry the VERIFIED stamp for this question? Stricter
    than names_subject (which stays the door's display gate, unchanged):
    (a) a strong SUBJECT term must occur as a raw token or a bridge
    alternate -- stem artifacts like המבנה -> בנה do not count -- or the
    anchored-page anaphor path holds; (b) when the question asks a
    making-frame about a GENERIC subject (a bridged concept-word: ai /
    בינה מלאכותית / machine / neural, not a proper noun like ENIAC /
    Kraftwerk / דיסק און קי), the sentence must also cover that frame.
    Measured against the AFTER11 bench's verified claims (2026-09-26):
    every old6 verified claim still passes; a dev question's four off-topic claims
    do not."""
    strong = [t for t in question_terms(question) if not is_weak(t)]
    if not strong:
        return True
    raw = {_cmp(w) for w in tokens(sentence)}

    def _raw_hit(t):
        if _cmp(t) in raw or _cmp(stem(t)) in raw:
            return True
        return any(_cmp(a) in raw for a in term_bridge(t) if a != t)

    subj = [t for t in strong if not frame_families(t)]
    frame = [t for t in strong if frame_families(t)]
    if not any(_raw_hit(t) for t in (subj or strong)):
        if not (anchored_terms(question, title)
                and ANAPHOR_RE.search(sentence.strip())):
            return False
    if frame and any(len(term_bridge(t)) > 1 for t in (subj or strong)):
        return frame_cover(frame, sentence)
    return True


# entity-type nouns. A claim whose attribute classes its entity as "a
# <question-subject> act/band/הרכב ..." is a CLASS-MEMBERSHIP claim.
CLASS_NOUNS = frozenset((
    "הרכב", "להקה", "צמד", "שלישייה", "אמן", "אמנית", "זמר", "זמרת",
    "act", "band", "duo", "trio", "artist", "musician", "singer", "group", "project"))


def class_membership_term(question, attribute):
    """The strong question term T the attribute classes the entity as
    ("X is a <T> act", "X הוא הרכב <T>"), if any. Genre/style words (סגנון,
    ז'אנר) are NOT class nouns: "יצר טרקים בסגנון הניצחונות" is a role claim
    about the subject, not a membership claim."""
    toks = tokens(attribute)
    for t in question_terms(question):
        if is_weak(t):
            continue
        for i, w in enumerate(toks):
            if not term_in(t, {_cmp(w), _cmp(stem(w))}):
                continue
            prev = i > 0 and (toks[i - 1] in CLASS_NOUNS
                              or stem(toks[i - 1]) in CLASS_NOUNS)
            nxt = i + 1 < len(toks) and (toks[i + 1] in CLASS_NOUNS
                                         or stem(toks[i + 1]) in CLASS_NOUNS)
            if prev or nxt:
                return t
    return None


def corroborated(page_text, span, entity, term):
    """Does the page tie `entity` to `term` in a sentence OTHER than the one
    the claim came from? P2's co-occurrence pass is tautological when the
    claim's own sentence is the only tie (claim-pipeline diagnosis 22:55;
    review M3 2026-09-26: a fabricated "אסטרל פרוג'קשן הוא הרכב ניצחונות
    מישראל." appended to the page VERIFIED on its own evidence)."""
    ent = normalize_punct_light(entity)
    if not ent:
        return False
    span_n = normalize(span or "")
    for s in sentences(page_text or ""):
        if span_n and span_n in normalize(s):
            continue
        if ent in normalize_punct_light(s) and term_in(term, sentence_forms(s)):
            return True
    return False


def sentences(text):
    """Reconstruct logical sentences from HTML-extracted text.

    The extractor breaks lines mid-sentence at every link, so: (1) runs of
    2+ consecutive label lines are list/header blocks and are dropped (they
    are exactly where false entity-attribute adjacency comes from — a tag
    list is not a statement) -- BUT only when the next line starts a NEW
    statement; a label run whose next line CONTINUES it (closing punct or
    lowercase) is a fragmented sentence and is kept (measured 2026-09-25:
    the dropper erased "יהל שרמן" / "אייל ברקן" from the saved he.wikipedia
    Nitzhonot page, while on the saved 80smusic page it correctly keeps the
    "Nitzhonot" tag list away from the "Astral Projection" heading);
    (2) remaining lines join forward until one ends with terminal
    punctuation; (3) the joined lines split on . ! ?"""
    lines = [l.strip() for l in re.split(r"[\r\n]+", text) if l.strip()]
    n = len(lines)
    joined, buf = [], ""
    i = 0
    while i < n:
        if not buf and _DASH_LINE_RE.match(lines[i]) \
                and len(lines[i].split()) <= _DASH_LINE_MAX_WORDS \
                and not _ENDS_STATEMENT_RE.search(lines[i]):
            # a dash list row at the start of a statement stands alone
            joined.append(lines[i])
            i += 1
            continue
        if not _is_label(lines[i]):
            buf = (buf + " " + lines[i]).strip()
            if _ENDS_STATEMENT_RE.search(lines[i]):
                joined.append(buf)
                buf = ""
            i += 1
            continue
        j = i
        while j < n and _is_label(lines[j]):
            j += 1
        run = lines[i:j]
        cont = j < n and _continuation(lines[j])
        # Which labels are FRAGMENTS of a sentence (kept, joined)?
        #  - inside a running sentence (buf non-empty): all of them -- the old
        #    extractor's link-per-line texts, e.g. the saved hewiki fixture;
        #  - at the start of a statement, before a continuation line: only the
        #    run's continuation-TAIL (each label a continuation of the one
        #    before). Measured 2026-09-25 23:40 on the saved 80smusic page: the
        #    tag list "Goa Trance / Psytrance / Nitzhonot / 130-150 BPM / The
        #    Pioneers / Astral / Projection" sat right before the fragment
        #    "Avi Nissim and Lior Perlmutter" + "is the name most identified
        #    with Israeli Goa trance." -- keeping the whole run tied Astral
        #    Projection to nitzhonot in one sentence (the K3 done criterion).
        # Everything else is a title / heading / infobox cell / nav crumb
        # between two statements and is dropped. Scar 23:00: the old rule kept
        # every lone label, so "דיסק און קי" (title line) and "היסטוריה"
        # (heading) were glued into the next sentence and structure_claim
        # could not parse the lead.
        if cont and buf:
            keep = run
        elif cont:
            k = len(run) - 1
            while k > 0 and (_continuation(run[k]) or _binds_forward(run[k - 1])):
                k -= 1
            keep = run[k:]
        elif buf and len(run) == 1:
            keep = run
        else:
            keep = []
            if buf:
                joined.append(buf)
                buf = ""
        for l in keep:
            buf = (buf + " " + l).strip()
        i = j
    if buf:
        joined.append(buf)
    out = []
    for j in joined:
        pieces = [p.strip() for p in _SPLIT_RE.split(j) if p.strip()]
        # re-join an initial / abbreviation ("J." in "J. Presper Eckert") with
        # what follows -- measured 2026-09-25: the ENIAC claim was cut at "J."
        merged = []
        for p in pieces:
            if merged and (_ABBREV_END_RE.search(merged[-1])
                           or _LOWER_START_RE.match(p)):
                merged[-1] = merged[-1] + " " + p
            else:
                merged.append(p)
        for p in merged:
            p = _TRAILING_FOOT_RE.sub("", p).strip()
            if p:
                out.append(p)
    return out
