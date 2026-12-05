# -*- coding: utf-8 -*-
"""kb.py: the facts MIKO keeps between runs, the three memory questions, and the plain-Python logic rules.

No network, and never the real state folder: every KB here lives in memory or in pytest's tmp_path, on a hand-set clock.
Run from the repo root:  python -m pytest -q miko2/test_kb.py
"""
import calendar
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kb as K  # noqa: E402

T0 = calendar.timegm((2026, 7, 15, 12, 0, 0))     # "now" in every test; mid-July, so no clock change is near
DAY, HOUR = 86400.0, 3600.0
U = "https://x.org/page"
Q = "pyramid razor"
FIRST = "The first blade stayed sharp."            # a sentence that still says something when it is read again
LOADED0 = {"facts": 0, "visits": 0, "bad_lines": 0, "left_out": 0, "turned": 0, "kinds_dropped": 0,
           "undirected": 0, "regraded": 0}


def _kb(folder=None):
    """a KB on a hand-set clock (clock[0] is 'now'); in memory unless a folder is given."""
    clock = [T0]
    return K.KB(folder=folder, now=lambda: clock[0], memory_only=folder is None), clock


def _visit(kb, clock, ago, **v):
    """record a visit that happened `ago` seconds before 'now'."""
    clock[0] = T0 - ago
    kb.add_visit(**v)
    clock[0] = T0


def _stamp(ago):
    """the 'YYYY-MM-DD HH:MM:SS' local time kb writes, `ago` seconds before 'now'."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(T0 - ago))


def _fact(url, claim="a kept sentence", grade="controlled", **kw):
    return dict(url=url, claim=claim, grade=grade, **kw)


def _row(url, grade="controlled", polarity="for", **kw):
    """a fact as the rules read it: the rank is filled from the grade, the way KB does."""
    return dict(url=url, grade=grade, rank=K.RANK[grade], polarity=polarity, **kw)


def _has(term, text):
    """the caller's own word matcher (door_search brings its own)."""
    return term.lower() in text.lower()


# ---------------------------------------------------------------- facts: add, read, save, reload
def test_add_fact_new_then_duplicate():
    kb, _ = _kb()
    f = _fact("https://a.org/1", "Razors stayed sharp.", title="first")
    assert kb.add_fact(f) is True
    assert kb.add_fact(f) is False                                    # the same page and sentence: known already
    assert kb.add_fact(dict(f, title="other title")) is False         # only url + claim decide
    assert kb.count() == (1, 1)
    assert kb.facts_of("https://a.org/1")[0]["title"] == "first"      # the first copy stays
    assert kb.add_fact(_fact("https://a.org/1", "Another sentence.")) is True       # same page, new sentence
    assert kb.add_fact(_fact("https://b.org/2", "Razors stayed sharp.")) is True    # same sentence, other page
    assert kb.count() == (3, 2)                                       # (facts, distinct pages)
    assert "id" not in f and "rank" not in f                          # the caller's dict is left alone


def test_add_fact_fills_id_rank_relation_and_time():
    kb, clock = _kb()
    kb.add_fact(_fact("u1", "c1", grade="controlled"))
    f = kb.facts_of("u1")[0]
    assert f["id"] == K.fact_id("u1", "c1")
    assert (f["rank"], f["rel"]) == (K.RANK["controlled"], "measured")
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", f["t"])
    clock[0] = T0 + 2 * DAY
    kb.add_fact(_fact("u2", "c2"))
    assert kb.facts_of("u2")[0]["t"] > f["t"]                         # a later clock stamps a later time
    kb.add_fact(_fact("u3", "c3", t="2001-01-01 00:00:00"))
    assert kb.facts_of("u3")[0]["t"] == "2001-01-01 00:00:00"         # a stamp the caller gives is kept
    kb.add_fact({"url": "u4", "claim": "c4"})                         # no grade at all: the weakest rung
    assert (kb.facts_of("u4")[0]["rank"], kb.facts_of("u4")[0]["rel"]) == (0, "states")


def test_facts_of_and_facts_of_question_come_back_strongest_first():
    kb, _ = _kb()
    kb.add_fact(_fact("u1", "weak", grade="anecdote", qkey="Q"))
    kb.add_fact(_fact("u1", "best", grade="blinded", qkey="Q"))
    kb.add_fact(_fact("u1", "good", grade="controlled", qkey="Q"))
    kb.add_fact(_fact("u2", "fair", grade="uncontrolled", qkey="Q"))
    kb.add_fact(_fact("u3", "elsewhere", grade="controlled", qkey="R"))
    kb.add_fact(_fact("u4", "asked without a key", grade="controlled", qkey=""))
    assert [f["claim"] for f in kb.facts_of("u1")] == ["best", "good", "weak"]
    assert [f["claim"] for f in kb.facts_of_question("Q")] == ["best", "good", "fair", "weak"]
    assert kb.facts_of("nope") == []
    assert kb.facts_of_question("") == [] and kb.facts_of_question(None) == [] and kb.facts_of_question("zzz") == []
    # (an empty key means 'no question', not 'the question with the empty key')


def test_save_then_reload_gives_the_same_facts(tmp_path):
    kb, _ = _kb(str(tmp_path))
    kb.add_fact(_fact("https://a.org/1", "Razors stayed sharp.", title="Pyramid razor study", qkey=Q,
                      authors=["Ann Hartmann", "Bo Lee"], insts=["Uni A"], funders=["Fund X"], year=2019, n=40, p=0.03,
                      polarity="for", outcome="sharpness", owner="Ann Hartmann", verified=True, preprint=False))
    kb.add_fact(_fact("https://a.org/2", "אינפקטד מאשרום היא להקה", grade="background", authors=["עידו פרץ"]))
    before = kb.facts_of("https://a.org/1") + kb.facts_of("https://a.org/2")
    assert before[0]["authors"] == ["Ann Hartmann", "Bo Lee"] and before[0]["insts"] == ["Uni A"]
    assert before[1]["insts"] == [] and before[1]["authors"] == ["עידו פרץ"]     # list fields are lists, empty when absent
    assert kb.save() == 2
    assert "אינפקטד מאשרום" in (tmp_path / "facts.jsonl").read_text(encoding="utf-8")   # readable text, not \u escapes
    again, _ = _kb(str(tmp_path))                                     # a later run on the same folder
    assert again.loaded == dict(LOADED0, facts=2)
    assert again.facts_of("https://a.org/1") + again.facts_of("https://a.org/2") == before
    assert again.count() == (2, 2)


def test_save_only_appends_and_known_facts_stay_known(tmp_path):
    folder = tmp_path / "state" / "kb"                                # created by the first save
    path = folder / "facts.jsonl"
    kb, _ = _kb(str(folder))
    kb.add_fact(_fact("u1", FIRST))
    assert kb.save() == 1
    first = path.read_text(encoding="utf-8")
    line = json.loads(first)
    assert list(line) == sorted(line)                                 # sorted keys: one fact always writes one line
    assert kb.save() == 0 and path.read_text(encoding="utf-8") == first         # nothing new, nothing written
    again, _ = _kb(str(folder))
    assert again.add_fact(_fact("u1", FIRST)) is False                # known from the last run
    assert again.add_fact(_fact("u2", "The second blade stayed sharp.")) is True
    assert again.save() == 1
    second = path.read_text(encoding="utf-8")
    assert second.startswith(first) and second.count("\n") == 2       # one line appended, nothing rewritten
    assert not (folder / "visits.jsonl").exists()                     # no visits, no visits file


def test_memory_only_never_touches_the_disk(tmp_path):
    folder = tmp_path / "kb"
    kb = K.KB(folder=str(folder), memory_only=True)                   # memory_only wins over a given folder
    assert kb.folder is None
    assert kb.add_fact(_fact("u", "c")) is True
    kb.add_visit(url="u", kind="page", ok=1, relevant=1)
    assert kb.save() == 0
    assert not folder.exists()
    assert kb.count() == (1, 1)                                       # still a working KB in memory


def test_load_skips_merge_markers_bad_lines_and_duplicates(tmp_path):
    one = {"url": "https://a/1", "claim": FIRST, "grade": "controlled", "t": "2026-07-15 12:00:00"}
    two = {"url": "https://a/2", "claim": "He claims the blade stayed sharp.", "grade": "anecdote",
           "t": "2026-07-15 12:00:00"}
    lines = [json.dumps(one), "<<<<<<< HEAD", "this is not json", "", "=======", json.dumps(one), json.dumps(two),
             ">>>>>>> branch", "{broken"]
    (tmp_path / "facts.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    kb, _ = _kb(str(tmp_path))
    assert kb.loaded == dict(LOADED0, facts=2, bad_lines=2)           # markers and blanks are not 'bad'; a repeat is not new
    assert kb.count() == (2, 2)
    f = kb.facts_of("https://a/2")[0]
    assert f["id"] == K.fact_id("https://a/2", two["claim"]) and f["rank"] == K.RANK["anecdote"]   # a bare line gets both


# ---------------------------------------------------------------- every kept sentence is read again when the base opens
MOTTO = ("Magnitudo scientifica non in accusatione aut in silentio erga inventa et veritates incommodas cernitur, "
         "sed in libero examine, confirmatione, ampliatione aut clara refutatione novarum theoriarum cognitionis.")
GREATNESS = ("Scientific greatness does not reveal itself in accusation or in silence toward inconvenient findings "
             "and truths, but in open examination, confirmation, expansion, or clear refutation of new epistemologies.")
APEX = ("The unexplained long-distance effect was detected only in the biosensors placed at the PS apex and was not "
        "detected in the biosensors placed at the calibration control point (p = 2.8×10-5).")


def _file(tmp_path, rows):
    (tmp_path / "facts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    return _kb(str(tmp_path))[0]


def test_a_sentence_she_cannot_grade_or_that_says_nothing_is_left_out_and_a_direction_is_read_again(tmp_path):
    kb = _file(tmp_path, [
        dict(url="https://z/1", claim=MOTTO, grade="uncontrolled", polarity="against", kind="paper"),
        dict(url="https://z/1", claim=GREATNESS, grade="uncontrolled", polarity="against", kind="paper"),
        dict(url="https://t/1", claim=APEX, grade="controlled", polarity="against", kind="paper", p=2.8e-05),
        dict(url="https://t/1", claim="The gas concentration was higher at the apex (p = 0.006).", grade="controlled",
             polarity="for", kind="paper", p=0.006),
        dict(url="https://w/1", claim=MOTTO, grade="background")])        # no evidence grade: kept as it is
    assert kb.loaded == dict(LOADED0, facts=3, left_out=2, turned=1)
    assert kb.facts_of("https://z/1") == []
    assert [f["polarity"] for f in kb.facts_of("https://t/1")] == ["for", "for"]
    assert (tmp_path / "facts.jsonl").read_text(encoding="utf-8").count("\n") == 5   # the file is never rewritten
    assert kb.add_fact(_fact("https://n/1", "c")) is True                 # a new fact was graded today: not re-read


def test_a_direction_read_from_a_number_alone_needs_a_kind_of_thing(tmp_path):
    cubits = "Statistical tests (Rayleigh, binomial) show clustering near 14 cubits (p < 0.05)."
    kb = _file(tmp_path, [
        dict(url="https://s/1", claim=cubits, grade="controlled", polarity="for", kind="paper", p=0.05,
             outcome="growth", title="Evidence for construction phasing in the Great Pyramid"),
        dict(url="https://t/1", claim="The gas concentration at the apex differed from the control point (p = 0.006).",
             grade="controlled", polarity="for", kind="paper", p=0.006, outcome="biosensor"),
        dict(url="https://w/1", claim="There was no significant difference between items in pyramids and items outside.",
             grade="controlled", polarity="against", kind="web"),
        dict(url="https://o/1", claim="Bovis claimed that the cat had been preserved by the shape.", grade="anecdote",
             polarity="for", kind="web", owner="Bovis")])
    assert kb.loaded == dict(LOADED0, facts=4, kinds_dropped=1, undirected=1)
    f = kb.facts_of("https://s/1")[0]
    assert not f.get("outcome") and not f.get("polarity")          # a kept, measured line; it takes no side
    assert kb.facts_of("https://t/1")[0]["polarity"] == "for"      # its kind is named
    assert kb.facts_of("https://w/1")[0]["polarity"] == "against"  # its own words give the direction
    assert kb.facts_of("https://o/1")[0]["polarity"] == "for"      # a say-so is not read by this rule


def test_the_judges_latest_word_on_a_paper_wins(tmp_path):
    book = dict(url="https://b/1", claim="Management reforms failed on their own terms.", grade="controlled",
                polarity="against", kind="paper", qkey=Q, t="2026-07-14 10:00:00")
    kept = dict(url="https://k/1", claim=FIRST, grade="controlled", polarity="for", kind="paper", qkey=Q,
                t="2026-07-14 10:00:00")
    back = dict(url="https://r/1", claim="The second blade stayed sharp.", grade="controlled", polarity="for",
                kind="paper", qkey=Q, t="2026-07-14 10:00:00")
    (tmp_path / "visits.jsonl").write_text("".join(json.dumps(v) + chr(10) for v in [
        dict(url="https://b/1", qkey=Q, kind="work", ok=1, relevant=1, t="2026-07-14 10:00:00"),   # let in ...
        dict(url="https://b/1", qkey=Q, kind="work", ok=1, relevant=0, t="2026-07-15 09:00:00"),   # ... then judged off
        dict(url="https://b/1", qkey="another question", kind="work", ok=1, relevant=0, t="2026-07-15 09:00:00"),
        dict(url="https://k/1", qkey="another question", kind="work", ok=1, relevant=0, t="2026-07-15 09:00:00"),
        dict(url="https://r/1", qkey=Q, kind="work", ok=1, relevant=0, t="2026-07-13 09:00:00"),   # judged off ...
        dict(url="https://r/1", qkey=Q, kind="work", ok=1, relevant=1, t="2026-07-14 10:00:00"),   # ... then let in
    ]), encoding="utf-8")
    kb = _file(tmp_path, [book, kept, back])
    assert kb.loaded["left_out"] == 1 and kb.facts_of("https://b/1") == []
    assert len(kb.facts_of("https://k/1")) == 1          # off ANOTHER question takes nothing from this one
    assert len(kb.facts_of("https://r/1")) == 1          # the later word let it in
    assert kb.retract("https://k/1", Q) == 1 and kb.facts_of("https://k/1") == []     # the judge speaks during a run
    assert kb.retract("https://k/1", Q) == 0


def test_a_papers_kind_must_be_named_by_its_own_words_or_by_a_paper_of_the_same_people(tmp_path):
    phases = "Statistical tests show clustering near 14 cubits (p < 0.05)."
    kb = _file(tmp_path, [
        dict(url="https://s/1", claim=phases, title="Evidence for construction phasing in the Great Pyramid",
             grade="controlled", polarity="for", kind="paper", outcome="growth", authors=["Joonas Saarinen"]),
        dict(url="https://r/1", claim="Seeds under the pyramid germinated faster than the controls (p = 0.01).",
             grade="controlled", polarity="for", kind="paper", outcome="growth", authors=["Beverly Rubik"]),
        dict(url="https://t/1", claim="The gas concentration of the biosensors was higher at the apex (p = 0.006).",
             grade="controlled", polarity="for", kind="paper", outcome="biosensor", authors=["Osamu Takagi"]),
        dict(url="https://t/2", claim="A significant difference was obtained between the two layers (p = 0.0004).",
             title="Potential Power of the Pyramidal Structure III", grade="controlled", polarity="for", kind="paper",
             outcome="biosensor", authors=["Osamu Takagi", "M. Sakamoto"]),
        dict(url="https://w/1", claim="The plants were said to grow faster.", grade="anecdote", kind="page",
             outcome="health")])                                           # a web page: its sentence's kind stays
    assert kb.loaded["kinds_dropped"] == 1
    facts = [K.KB._fact(r) for r in kb.db.execute("SELECT * FROM facts")]
    assert {f["url"]: f["outcome"] for f in facts} == {
        "https://s/1": None, "https://r/1": "growth", "https://t/1": "biosensor", "https://t/2": "biosensor",
        "https://w/1": "health"}
    rep = K.rule_replication(facts, "for", by_outcome=True)
    assert rep["growth"]["groups"] == 1 and rep["growth"]["who"] == ["Beverly Rubik"]   # no second group for growth
    assert rep["biosensor"]["groups"] == 1 and rep["biosensor"]["sources"] == 2


# ---------------------------------------------------------------- visits and the three memory questions
def test_known_dead_needs_repeated_failures_inside_the_window():
    kb, clock = _kb()
    assert kb.known_dead(U) is None                                   # never visited
    _visit(kb, clock, 3 * DAY, url=U, kind="page", ok=0, error="HTTP 503")
    assert kb.known_dead(U) is None                                   # one failure is not a dead road (need = 2)
    _visit(kb, clock, 2 * DAY, url=U, kind="page", ok=0, error="HTTP 503")
    why = kb.known_dead(U)
    assert why.startswith("failed 2 times in 7 days") and "HTTP 503" in why
    assert kb.known_dead(U, need=3) is None
    assert kb.known_dead(U, days=2.5) is None                         # only the failure 2 days ago is inside 2.5 days
    old = "https://x.org/old"
    for _ in range(2):
        kb.add_visit(url=old, kind="page", ok=0, error="timeout", t=_stamp(10 * DAY))   # a stamp the caller gives is kept
    assert kb.known_dead(old) is None                                 # both are older than the 7 days
    assert kb.known_dead(old, days=14).startswith("failed 2 times in 14 days")
    wordy = "https://x.org/wordy"
    for _ in range(2):
        kb.add_visit(url=wordy, kind="page", ok=0, error="E" * 100)
    assert "(" + "E" * 60 + ")" in kb.known_dead(wordy)              # the reason is cut at 60 characters


def test_known_dead_is_cleared_by_a_success_and_ignores_work_visits():
    kb, _ = _kb()
    for _ in range(2):
        kb.add_visit(url=U, kind="page", ok=0, error="x")
    assert kb.known_dead(U)
    kb.add_visit(url=U, kind="page", ok=1, relevant=1)
    assert kb.known_dead(U) is None                                   # it worked once: not a dead road
    paper = "https://x.org/paper"
    for _ in range(3):
        kb.add_visit(url=paper, kind="work", ok=0, error="x")
    assert kb.known_dead(paper) is None                               # a 'work' visit is an index record, not a fetch


def test_judged_off_topic_is_per_page_question_and_window():
    kb, clock = _kb()
    _visit(kb, clock, 10 * DAY, url=U, qkey=Q, kind="work", ok=1, relevant=0)
    assert kb.judged_off_topic(U, Q) is True                          # default window: 14 days
    assert kb.judged_off_topic(U, Q, days=7) is False                 # ... but not inside a 7-day memory
    assert kb.judged_off_topic(U, "another question") is False        # off topic for one question says nothing on another
    assert kb.judged_off_topic("https://x.org/other", Q) is False
    _visit(kb, clock, HOUR, url="https://x.org/on", qkey=Q, kind="work", ok=1, relevant=1)
    assert kb.judged_off_topic("https://x.org/on", Q) is False        # judged on topic


def test_read_before_returns_the_latest_good_read_inside_the_window():
    kb, clock = _kb()
    assert kb.read_before(U, Q) is None
    _visit(kb, clock, 10 * HOUR, url=U, qkey=Q, kind="page", ok=1, relevant=1, n_claims=1)
    _visit(kb, clock, 2 * HOUR, url=U, qkey=Q, kind="page", ok=1, relevant=1, n_claims=7)
    seen = kb.read_before(U, Q)
    assert seen["url"] == U and seen["n_claims"] == 7                 # the most recent read, as a plain dict
    assert kb.read_before(U, Q, hours=1) is None                      # not read within the last hour
    assert kb.read_before(U, "another question") is None
    assert kb.read_before("https://x.org/other", Q) is None
    old = "https://x.org/old"
    _visit(kb, clock, 30 * HOUR, url=old, qkey=Q, kind="page", ok=1, relevant=1)
    assert kb.read_before(old, Q) is None                             # the default window is 20 hours
    assert kb.read_before(old, Q, hours=48) is not None
    _visit(kb, clock, HOUR, url="https://x.org/failed", qkey=Q, kind="page", ok=0, relevant=1, error="x")
    _visit(kb, clock, HOUR, url="https://x.org/off", qkey=Q, kind="page", ok=1, relevant=0)
    assert kb.read_before("https://x.org/failed", Q) is None          # a failed fetch and an off-topic read
    assert kb.read_before("https://x.org/off", Q) is None             # are not 'read before'


def test_memory_questions_survive_save_and_reload(tmp_path):
    kb, clock = _kb(str(tmp_path))
    dead, off, read = "https://x.org/dead", "https://x.org/off", "https://x.org/read"
    _visit(kb, clock, DAY, url=dead, kind="page", ok=0, error="timeout")
    _visit(kb, clock, DAY, url=dead, kind="page", ok=0, error="timeout")
    _visit(kb, clock, 2 * DAY, url=off, qkey=Q, kind="work", ok=1, relevant=0)
    _visit(kb, clock, 3 * HOUR, url=read, qkey=Q, kind="page", ok=1, relevant=1)
    kb.save()
    assert len((tmp_path / "visits.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    later, _ = _kb(str(tmp_path))                                     # the next run, same hour
    assert later.loaded["visits"] == 4
    assert later.known_dead(dead) and later.judged_off_topic(off, Q) and later.read_before(read, Q)
    assert not later.known_dead(read) and not later.judged_off_topic(read, Q) and later.read_before(dead, Q) is None


# ---------------------------------------------------------------- asking the facts
def test_facts_about_counts_distinct_terms_in_claim_or_title():
    kb, _ = _kb()
    kb.add_fact(_fact("u1", "Pyramid razor sharpness was kept.", grade="controlled"))        # 3 terms
    kb.add_fact(_fact("u2", "A razor in a pyramid stayed sharp.", grade="uncontrolled"))     # 2 terms
    kb.add_fact(_fact("u3", "Pyramids are big.", grade="background"))                        # 1 term
    kb.add_fact(_fact("u4", "Nothing relevant.", grade="anecdote", title="Razor sharpness in pyramids"))   # title only
    terms = ["pyramid", "razor", "sharpness"]

    def urls(**kw):
        return [f["url"] for f in kb.facts_about(terms, _has, **kw)]

    assert urls() == ["u1", "u2", "u4"]                               # default min_hits = 2, strongest grade first
    assert urls(min_hits=1) == ["u1", "u2", "u4", "u3"]
    assert urls(min_hits=3) == ["u1", "u4"]
    assert urls(min_hits=9) == ["u1", "u4"]                           # never more hits than there are terms
    assert urls(min_hits=1, limit=2) == ["u1", "u2"]
    assert [f["url"] for f in kb.facts_about(["razor"], _has)] == ["u1", "u2", "u4"]   # one term: one hit is enough
    assert kb.facts_about([], _has) == [] and kb.facts_about(None, _has) == []
    assert kb.facts_about(terms, lambda term, text: False) == []      # 'on topic' is the caller's matcher


def test_owners_for_names_the_people_behind_directional_claims():
    kb, _ = _kb()
    facts = [
        _row("u1", "controlled", "for", owner="Ann Hartmann", authors=["Bo Leeman"]),
        _row("u2", "anecdote", "against", owner="Cy Lee", authors=["Dee Hartmann"]),   # "Lee" is too short, Hartmann known
        _row("u3", "controlled", None, owner="Eve Stone"),                             # no direction
        _row("u4", "theory", "for", owner="Fay Rock"),                                 # below anecdote
        _row("u5", "blinded", "for", owner="Gus Moore", authors=["Hal Kent-Smith", "Ian Zander"]),   # first author only
        _row("u6", "blinded", "for", owner="Jo Pike"),
    ]
    assert kb.owners_for(facts) == ["Hartmann", "Leeman", "Moore", "Kent-Smith"]       # the default limit of 4 cuts "Pike"
    assert kb.owners_for(facts, limit=10) == ["Hartmann", "Leeman", "Moore", "Kent-Smith", "Pike"]
    assert kb.owners_for(facts, limit=2) == ["Hartmann", "Leeman"]
    assert kb.owners_for(facts, min_rank=K.RANK["blinded"]) == ["Moore", "Kent-Smith", "Pike"]
    assert kb.owners_for([]) == []


# ---------------------------------------------------------------- grades, keys, ids
def test_grade_ladder_and_relation_of():
    assert K.GRADES == ("background", "theory", "anecdote", "uncontrolled", "controlled", "blinded", "replicated")
    assert [K.RANK[g] for g in K.GRADES] == list(range(7))            # weakest to strongest
    assert [K.relation_of(g) for g in K.GRADES] == ["states", "proposes", "claims", "measured", "measured",
                                                     "measured", "reviewed"]
    assert K.relation_of("anecdote", pooled=True) == "reviewed"       # pooled trials are a review at any grade
    assert K.relation_of(None) == "states"
    import evidence                                                   # the grader whose grades kb stores: one ladder
    assert (K.GRADES, K.RANK) == (evidence.GRADES, evidence.RANK)


def test_qkey_and_fact_id_are_stable():
    assert K.qkey(["razor", "pyramid"]) == K.qkey(["pyramid", "razor", "razor"]) == "pyramid razor"   # order, repeats
    assert K.qkey(["b", "a", "", None]) == "a b"                      # empty terms are dropped
    assert K.qkey(("z", "y")) == "y z"
    assert K.qkey([]) == "" and K.qkey(None) == ""
    assert K.qkey(["pyramid"]) != K.qkey(["pyramid", "razor"])        # another question, another key
    fid = K.fact_id("https://a.org/1", "Razors stayed sharp.")
    assert fid == hashlib.sha1("https://a.org/1|Razors stayed sharp.".encode("utf-8")).hexdigest()[:16]   # saved files rely on it
    assert fid == K.fact_id("https://a.org/1", "Razors stayed sharp.") and len(fid) == 16
    assert fid != K.fact_id("https://a.org/2", "Razors stayed sharp.")
    assert fid != K.fact_id("https://a.org/1", "Razors stayed dull.")
    assert K.fact_id(None, None) == K.fact_id("", "")                 # a missing part is the empty string
    assert K.fact_id("u", "אינפקטד") == hashlib.sha1("u|אינפקטד".encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- the rules
def test_same_group_means_same_page_author_surname_or_institution():
    a = _row("u1", authors=["Ann Hartmann"], insts=["MIT"])
    assert K.same_group(a, _row("u1"))                                # the same page
    assert K.same_group(a, _row("u2", authors=["bo HARTMANN"]))       # a shared surname, in any case
    assert K.same_group(a, _row("u2", insts=["mit"]))                 # a shared institution, in any case
    assert not K.same_group(a, _row("u2", authors=["Bo Lee"], insts=["Oxford"]))
    assert not K.same_group(_row("u1"), _row("u2"))                   # nothing known about either
    assert not K.same_group(_row(None), _row(None))                   # two pages without an address are not one page
    assert not K.same_group(_row("u1", authors=[""]), _row("u2", authors=[""]))     # empty names never match


def test_groups_merge_everything_connected_through_shared_authors():
    one, two = _row("u1", authors=["A One"]), _row("u2", authors=["B Two"])
    three, four = _row("u3", authors=["C Three", "A One"]), _row("u4", authors=["D Four"])

    def urls(facts):
        return sorted(sorted(f["url"] for f in g) for g in K.groups(facts))

    assert urls([one, two, four]) == [["u1"], ["u2"], ["u4"]]         # three independent groups
    assert urls([one, two, three, four]) == [["u1", "u3"], ["u2"], ["u4"]]
    bridge = _row("u5", authors=["B Two", "C Three"])                 # links two and three, which link one
    assert urls([one, two, bridge, three]) == [["u1", "u2", "u3", "u5"]]
    x = _row("x1", authors=["A One", "C Three"])
    y = _row("x2", authors=["A One", "B Two"])
    z = _row("x3", authors=["C Three"])
    assert urls([x, y, z]) == [["x1", "x2", "x3"]]                    # z matches only x, a member of the x + y group
    assert K.groups([]) == []


def test_by_source_groups_facts_by_page():
    a1, a2, b1 = _row("a"), _row("a", "blinded"), _row("b")
    got = K.by_source([a1, b1, a2])
    assert got["a"] == [a1, a2] and got["b"] == [b1]                  # the order inside a page is kept
    assert K.by_source([]) == {}


def test_source_direction_best_grade_decides_then_the_majority():
    assert K.source_direction([]) == (None, None)
    assert K.source_direction([_row("u", "background", "for"), _row("u", "theory", "against")]) == (None, None)
    assert K.source_direction([_row("u", "controlled", None)]) == (None, None)       # no direction at all
    pol, best = K.source_direction([_row("u", "controlled", "for", claim="c1")])
    assert (pol, best["claim"]) == ("for", "c1")
    # the strongest grade decides, however many weaker sentences disagree
    pol, best = K.source_direction([_row("u", "anecdote", "for", claim="a1"), _row("u", "anecdote", "for", claim="a2"),
                                    _row("u", "controlled", "against", claim="c1")])
    assert (pol, best["claim"]) == ("against", "c1")
    # at that grade the majority decides
    pol, best = K.source_direction([_row("u", "controlled", "for"), _row("u", "controlled", "for"),
                                    _row("u", "controlled", "against"), _row("u", "anecdote", "against")])
    assert (pol, best["polarity"]) == ("for", "for")
    # a tie at the strongest grade: the source pulls both ways, so it takes no side
    assert K.source_direction([_row("u", "controlled", "for"), _row("u", "controlled", "against")]) == (None, None)


def test_rule_conflict_gives_reasons_to_trust_a_fact_less():
    assert K.rule_conflict({}) == []
    assert K.rule_conflict({"authors": ["Ann Hartmann"], "funders": ["Hartmann Foundation"]}) == \
        ["an author is also the funder"]
    assert K.rule_conflict({"authors": ["Bo Lee"], "funders": ["Lee Fund"]}) == []   # a surname under 4 letters is too short
    for company in ("Acme Corp", "Acme Inc.", "Foo GmbH", "Foo LLC", "Foo Pty", "Acme Company"):
        why = K.rule_conflict({"insts": [company]})
        assert len(why) == 1 and why[0].startswith("company-linked"), company
    assert K.rule_conflict({"insts": ["University of Tel Aviv"]}) == []
    fact = {"authors": ["Ann Hartmann"]}                              # the claimant's own data needs the caller's matcher
    assert K.rule_conflict(fact, ["hartmann", "razor"]) == []
    why = K.rule_conflict(fact, ["hartmann", "razor"], _has)
    assert len(why) == 1 and "own data" in why[0] and "Hartmann" in why[0]
    assert K.rule_conflict(fact, ["har"], _has) == []                 # question terms under 4 letters are ignored
    anything = (lambda term, text: True)                              # with a matcher that matches everything:
    assert K.rule_conflict({"authors": ["Bo Lee"]}, ["razor"], anything) == []        # a 3-letter surname still is too short
    assert len(K.rule_conflict(fact, ["razor"], anything)) == 1
    assert "own data" in K.rule_conflict({"owner": "Ann Hartmann"}, ["hartmann"], _has)[0]     # the owner counts too
    assert len(K.rule_conflict({"insts": ["Acme Corp"], "funders": ["Foo GmbH"]})) == 1       # one company reason is enough
    both = {"authors": ["Ann Hartmann"], "funders": ["Hartmann GmbH"]}
    assert len(K.rule_conflict(both, ["hartmann"], _has)) == 3        # funder, own data and company-linked together


def test_rule_contradictions_pairs_independent_sources_with_opposite_results():
    yes = _row("u1", "controlled", "for", authors=["A One"], insts=["I1"], outcome="sharpness")
    no = _row("u2", "controlled", "against", authors=["B Two"], insts=["I2"], outcome="sharpness")
    assert K.rule_contradictions([yes, no]) == [(yes, no)]            # (the 'for' side, the 'against' side)
    assert K.rule_contradictions([yes, dict(no, polarity="for")]) == []              # the same direction: no clash
    assert K.rule_contradictions([yes, dict(no, insts=["i1"])]) == []                # one group arguing with itself
    assert K.rule_contradictions([yes, dict(no, outcome="growth")]) == []            # another outcome: no clash
    assert K.rule_contradictions([yes, no], min_rank=K.RANK["blinded"]) == []        # both below the asked grade
    assert K.rule_contradictions([]) == []
    say_yes = _row("u5", "anecdote", "for", authors=["E Five"], outcome="sharpness")
    say_no = _row("u6", "anecdote", "against", authors=["F Six"], outcome="sharpness")
    assert K.rule_contradictions([say_yes, say_no]) == [(say_yes, say_no)]            # two say-sos clash by default
    assert K.rule_contradictions([say_yes, say_no], min_rank=K.RANK["controlled"]) == []
    strong_no = _row("u3", "blinded", "against", authors=["C Three"], insts=["I3"], outcome="sharpness")
    strong_yes = _row("u4", "replicated", "for", authors=["D Four"], insts=["I4"], outcome="sharpness")
    pairs = K.rule_contradictions([yes, no, strong_no, strong_yes])
    assert [(a["url"], b["url"]) for a, b in pairs] == [("u4", "u3"), ("u4", "u2"), ("u1", "u3"), ("u1", "u2")]


def test_rule_replication_counts_independent_groups_not_sources():
    facts = [
        _row("u1", "controlled", "for", authors=["A One"], insts=["I1"]),
        _row("u2", "blinded", "for", authors=["B Two"], insts=["I1"]),          # the same institution as u1: one group
        _row("u3", "controlled", "for", authors=["C Three", "E Extra"], owner="Z Owner", insts=["I3"]),
        _row("u4", "controlled", "against", authors=["D Four"], insts=["I4"]),
    ]
    got = K.rule_replication(facts)
    assert (got["groups"], got["sources"]) == (2, 3)                  # three sources, two independent groups
    assert sorted(got["who"]) == ["B Two", "C Three"]                 # a group is named by its strongest source's first author
    against = K.rule_replication(facts, "against")
    assert (against["groups"], against["sources"], against["who"]) == (1, 1, ["D Four"])
    say_so = [_row("u1", "anecdote", "for", authors=["A One"])]
    assert K.rule_replication(say_so)["groups"] == 0                  # a say-so is not a measurement (min_rank)
    assert K.rule_replication(say_so, min_rank=K.RANK["anecdote"])["groups"] == 1
    assert K.rule_replication([]) == {"groups": 0, "sources": 0, "who": []}
    one_source = [_row("u1", "controlled", "for", authors=["A One"]), _row("u1", "blinded", "for", authors=["A One"])]
    assert K.rule_replication(one_source)["sources"] == 1             # two sentences of one page are one source
    assert K.rule_replication([_row("u1", "controlled", "for", owner="Ann Hartmann")])["who"] == ["Ann Hartmann"]


def test_rule_replication_per_kind_of_thing_measured():
    """a rat's blood and a cucumber's gas are two claims: a group that measured one has not repeated the other."""
    facts = [
        _row("u1", "controlled", "for", authors=["A One"], outcome="biosensor", kind="paper"),
        _row("u2", "controlled", "for", authors=["A One"], outcome="biosensor", kind="paper"),
        _row("u3", "controlled", "for", authors=["B Two"], outcome="health", kind="paper"),
        _row("u4", "controlled", "for", authors=["C Three"], outcome="enzyme", kind="paper"),
        _row("u5", "controlled", "for", authors=["D Four"], outcome="enzyme", kind="paper"),
        _row("u6", "controlled", "for", authors=["E Five"], kind="page"),
    ]
    assert K.rule_replication(facts)["groups"] == 5                   # all kinds in one pot: it looks replicated
    got = K.rule_replication(facts, by_outcome=True)
    assert {k: (v["groups"], v["sources"]) for k, v in got.items()} == {
        "biosensor": (1, 2), "health": (1, 1), "enzyme": (2, 2), "": (1, 1)}
    assert K.rule_replication([], by_outcome=True) == {}


def test_studies_for_belief_one_entry_per_independent_group_and_direction():
    assert K.studies_for_belief([]) == []
    facts = [
        _row("u1", "controlled", "for", authors=["Ann Hartmann"], year=2019, n=40),
        _row("u2", "blinded", "for", authors=["Cy Hartmann"], year=2020, n=60),     # a shared surname: the same people
        _row("u3", "uncontrolled", "for", authors=["Di Hartmann"], year=2021),      # and again
        _row("u4", "controlled", "against", authors=["Bo Lee"], year=2018),
        _row("u5", "theory", "for", authors=["Cy Doe"]),                            # below anecdote: not a study
    ]
    got = K.studies_for_belief(facts)
    fresh = {s["label"]: s for s in got if not s.get("same_group")}
    repeat = [s for s in got if s.get("same_group")]
    assert sorted(fresh) == ["Bo Lee 2018", "Cy Hartmann 2020"]       # the strongest source stands for its group
    best = fresh["Cy Hartmann 2020"]
    assert (best["polarity"], best["grade"], best["n"]) == ("for", "blinded", 60)
    assert fresh["Bo Lee 2018"]["polarity"] == "against"
    assert len(repeat) == 1                                           # the others count once more, not once each
    assert repeat[0]["label"] == "Cy Hartmann 2020 (same group again)" and 0 < repeat[0]["w"] < 1


def test_studies_for_belief_labels_and_flags():
    facts = [
        _row("u1", "controlled", "for", owner="Ann Hartmann", funders=["Foo Inc"], retracted=1),
        _row("u2", "blinded", "against", authors=["Bo Lee"], year=2021, preprint=1, outcome="sharpness"),
        _row("u3", "controlled", "for", title="x" * 50, year=2000),
    ]
    by = {s["url"]: s for s in K.studies_for_belief(facts)}
    assert by["u1"]["label"] == "Ann Hartmann"                        # no authors: the owner; no year: no suffix
    assert (by["u1"]["retracted"], by["u1"]["coi"]) == (True, True)   # a company is paying
    assert (by["u2"]["preprint"], by["u2"]["coi"], by["u2"]["retracted"]) == (True, False, False)
    assert by["u3"]["label"] == "x" * 30 + " 2000"                    # no authors, no owner: the title, cut at 30
    assert (by["u2"]["outcome"], by["u3"]["outcome"]) == ("sharpness", "")     # what kind of thing it measured, if known
    own = [_row("u9", "controlled", "for", authors=["Ann Hartmann"])]      # the claimant's own data, via the matcher
    assert K.studies_for_belief(own, ["hartmann"], _has)[0]["coi"] is True
    assert K.studies_for_belief(own)[0]["coi"] is False


def test_a_paper_is_filed_under_the_kind_most_of_its_sentences_name():
    import kb as KBM
    paper = [{"kind": "paper", "outcome": "biosensor"}, {"kind": "paper", "outcome": "biosensor"},
             {"kind": "paper", "outcome": "health"}]
    assert KBM.source_outcome(paper, paper[2]) == "biosensor"
    page = [{"kind": "page", "outcome": "sharpness"}, {"kind": "page", "outcome": "growth"},
            {"kind": "page", "outcome": "growth"}]
    assert KBM.source_outcome(page, page[0]) == "sharpness"         # a page: the sentence's own kind
    assert KBM.source_outcome([], None) is None



# ---------------------------------------------------------------- rule: known experimenter; facts by id; a model's numbers
GAS = "The gas concentration at the pyramid apex differed from the control point (p = 0.006)."


def _takagi(kb, n=3, **kw):
    """n measured sentences of one paper of the series (three make its people known)."""
    for i in range(n):
        f = dict(url="https://doi.org/t1", claim=GAS if i == 0 else "%s Run %d." % (GAS, i), grade="controlled",
                 polarity="for", kind="paper", verified=1, outcome="biosensor", qkey="pyramid razor",
                 authors=["Osamu Takagi", "Masamichi Sakamoto"], title="Potential Power of the Pyramidal Structure")
        f.update(kw)
        kb.add_fact(f)


def test_a_paper_of_people_who_measured_the_subject_before_is_on_the_question():
    kb, _ = _kb()
    _takagi(kb)
    head = ["pyramid", "power"]
    for names in (["Osamu Takagi"], ["O. Takagi", "K. Kokubo"], ["Takagi O", "Kokubo K"]):       # the indexes' spellings
        got = kb.known_experimenter({"url": "https://doi.org/t2", "authors": names}, head, _has)
        assert got and got["url"] == "https://doi.org/t1"
    assert kb.known_experimenter({"url": "https://doi.org/x", "authors": ["Hiroshi Takagi"]}, head, _has) is None   # a namesake
    assert kb.known_experimenter({"url": "https://doi.org/x", "authors": ["Song Bai"]}, head, _has) is None
    assert kb.known_experimenter({"url": "https://doi.org/x", "authors": []}, head, _has) is None
    # the same paper met again under another question needs no author at all
    assert kb.known_experimenter({"url": "https://doi.org/t1", "authors": []}, head, _has)["url"] == "https://doi.org/t1"
    # the held sentence must be about THIS subject
    assert kb.known_experimenter({"url": "https://doi.org/t2", "authors": ["Osamu Takagi"]}, ["orgone"], _has) is None


def test_only_a_verified_measured_sentence_under_a_named_kind_makes_a_known_experimenter():
    w = {"url": "https://doi.org/t2", "authors": ["Osamu Takagi"]}
    for change in (dict(grade="anecdote"), dict(outcome=None), dict(verified=0), dict(kind="page")):
        kb, _ = _kb()
        _takagi(kb, **change)
        assert kb.known_experimenter(w, ["pyramid"], _has) is None, change
    kb, _ = _kb()
    _takagi(kb, n=2)                                    # one or two sentences are a stray, not a record
    assert kb.known_experimenter(w, ["pyramid"], _has) is None
    kb.add_fact(dict(url="https://doi.org/t0", claim="The pyramid effect on the biosensors was significant (p = 0.01).",
                     grade="uncontrolled", kind="paper", verified=1, outcome="biosensor", authors=["O. Takagi"]))
    assert kb.known_experimenter(w, ["pyramid"], _has)["grade"] == "controlled"       # the third, from another paper of his


def test_surnames_in_every_spelling_of_the_indexes():
    assert K._surnames(["Osamu Takagi", "Takagi O", "O. Takagi", "Sakamoto MK"]) == {"takagi", "sakamoto"}
    assert K._name_keys(["Osamu Takagi", "Takagi O", "O. Takagi"]) == {("takagi", "o")}
    assert K._name_keys(["Plato", ""]) == set()
    a = dict(url="https://a", authors=["Takagi O"])                  # one record from Europe PMC, one from OpenAlex
    assert K.same_group(a, dict(url="https://b", authors=["Osamu Takagi"]))
    assert not K.same_group(a, dict(url="https://b", authors=["Okada Olivia"]))


def test_facts_by_id_brings_a_sentence_kept_under_another_question():
    kb, _ = _kb()
    _takagi(kb)
    fid = K.fact_id("https://doi.org/t1", GAS)
    assert kb.facts_of_question("another question") == []
    assert [f["claim"] for f in kb.facts_by_id([fid, fid, "no such id"])] == [GAS]
    assert kb.facts_by_id([]) == [] and kb.facts_by_id(None) == []


def test_a_models_numbers_kept_as_a_measurement_are_read_again_as_computed(tmp_path):
    model = ("Resonant response of the Great Pyramid interacting with external electromagnetic waves of the radio "
             "frequency range (the wavelength range is 200-600 m) is theoretically investigated.")
    kb = _file(tmp_path, [dict(url="https://doi.org/b1", claim=model, grade="uncontrolled", kind="paper",
                               outcome="physics", polarity="for"),
                          dict(url="https://doi.org/p1", grade="uncontrolled", kind="paper", outcome="physics",
                               claim="This is my proposal for an experiment on the magnetic field of the Great Pyramid."),
                          dict(url="https://doi.org/t1", claim=GAS, grade="controlled", kind="paper", polarity="for",
                               outcome="biosensor")])
    assert kb.loaded == dict(LOADED0, facts=3, regraded=2)
    plan = kb.facts_of("https://doi.org/p1")[0]
    assert plan["grade"] == "theory" and plan["tags"] == ["a plan, not run"]
    f = kb.facts_of("https://doi.org/b1")[0]
    assert (f["grade"], f["rank"], f["rel"], f["polarity"]) == ("theory", K.RANK["theory"], "proposes", None)
    assert "computed, not measured" in f["tags"]
    assert kb.facts_of("https://doi.org/t1")[0]["grade"] == "controlled"


def test_a_kept_outline_sentence_is_left_out_or_read_as_a_proposal(tmp_path):
    book = ("Answering the question of why reforms have failed, this book examines the existence of conflicting forms "
            "of knowledge within public bureaucracies and the ways these systems preserve managerial control.")
    idea = "This paper proposes a hypothesis that large pyramidal stone structures may act as antennas."
    kb = _file(tmp_path, [dict(url="https://b/1", claim=book, grade="controlled", polarity="against", kind="paper",
                               outcome="preservation"),
                          dict(url="https://i/1", claim=idea, grade="anecdote", polarity="for", kind="paper"),
                          dict(url="https://t/1", claim=GAS, grade="controlled", kind="paper", polarity="for",
                               outcome="biosensor")])
    assert kb.loaded == dict(LOADED0, facts=2, left_out=1, regraded=1)
    assert kb.facts_of("https://b/1") == []
    f = kb.facts_of("https://i/1")[0]
    assert f["grade"] == "theory" and f["polarity"] is None and f["tags"] == ["an outline, not a result"]
