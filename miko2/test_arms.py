# -*- coding: utf-8 -*-
"""Tests of the reinforcement over the kinds of ask (door_search.py, the 'arms'): what a kind of ask brought
decides which ask is made next, an ask that paid gets its next page, and the lesson is kept between runs.
No network, no model."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import door_search as D  # noqa: E402


class _KB:
    def __init__(self, folder):
        self.folder = str(folder)


def _on(monkeypatch, folder=None):
    monkeypatch.setenv("MIKO_SMART", "1")
    monkeypatch.delenv("MIKO_ARMS", raising=False)
    monkeypatch.setitem(D._SM, "kb", _KB(folder) if folder else None)


def _ask(arm, q="pyramid power", src="crossref", kind="search", page=1):
    return {"src": src, "kind": kind, "q": q, "page": page, "arm": arm}


def test_a_kind_that_paid_scores_above_one_that_brought_nothing_and_a_new_kind_is_tried(monkeypatch):
    _on(monkeypatch)
    st = {"arms_prior": {"good": [10, 20.0], "bad": [10, 0.0]}, "arms_run": {}}
    good, bad, new = (D._arm_score(st, a) for a in ("good", "bad", "never"))
    assert good > new > bad                      # 2.0 a paper > the optimistic start > 0 a paper
    st["arms_run"] = {"bad": {"n": 5, "sum": 15.0}}                 # this run counts with the earlier ones
    assert D._arm_score(st, "bad") > bad


def test_the_next_ask_is_the_best_kind_among_the_first_few_of_the_plan(monkeypatch):
    _on(monkeypatch)
    st = {"arms_prior": {"good": [10, 20.0], "bad": [10, 0.0]}}
    plan = [_ask("bad", "a"), _ask("bad", "b"), _ask("good", "c"), _ask("bad", "d"), _ask("good", "far")]
    assert D._arm_pick(st, plan)["q"] == "c" and [a["q"] for a in plan] == ["a", "b", "d", "far"]
    assert D._arm_pick(st, plan)["q"] == "far"                       # now inside the window of four
    assert D._arm_pick(st, plan)["q"] == "a"                         # equal kinds: the plan's own order
    one = [_ask("bad", "last")]
    assert D._arm_pick(st, one)["q"] == "last" and one == []


def test_switched_off_the_plan_keeps_its_own_order(monkeypatch):
    _on(monkeypatch)
    monkeypatch.setenv("MIKO_ARMS", "0")
    st = {"arms_prior": {"good": [10, 20.0], "bad": [10, 0.0]}}
    plan = [_ask("bad", "a"), _ask("good", "c")]
    assert D._arm_pick(st, plan)["q"] == "a"


def test_an_ask_whose_paper_carried_evidence_gets_its_next_page_at_the_head_once(monkeypatch):
    _on(monkeypatch)
    ask = _ask("crossref:experiment", "pyramid power experiment")
    st = {"refill_plan": [_ask("pubmed:plain", "x", src="pubmed"), _ask("epmc:plain", "y", src="epmc")]}
    D._arm_reward(st, {"arm": ask["arm"], "ask": ask}, 0.0)                    # a paper off the question
    assert len(st["refill_plan"]) == 2 and st["arms_run"][ask["arm"]] == {"n": 1, "sum": 0.0}
    D._arm_reward(st, {"arm": ask["arm"], "ask": ask}, 2.0)                    # a controlled result
    assert st["refill_plan"][0] == dict(ask, page=2) and st["arms_run"][ask["arm"]] == {"n": 2, "sum": 2.0}
    D._arm_reward(st, {"arm": ask["arm"], "ask": ask}, 1.0)                    # the same ask pays again: no second copy
    assert [a.get("page") for a in st["refill_plan"]] == [2, 1, 1]
    st["refill_plan"].append(st["refill_plan"].pop(0))                        # it waits at the end of the plan ...
    D._arm_reward(st, {"arm": ask["arm"], "ask": ask}, 1.0)
    assert st["refill_plan"][0] == dict(ask, page=2) and len(st["refill_plan"]) == 3    # ... and is moved to the head


def test_only_a_free_search_gets_more_pages_and_never_past_the_last_page(monkeypatch):
    _on(monkeypatch)
    st = {"refill_plan": []}
    D._arm_reward(st, {"arm": "openalex:plain", "ask": _ask("openalex:plain", src="openalex")}, 3.0)
    D._arm_reward(st, {"arm": "pubmed:cites", "ask": {"src": "pubmed", "kind": "cites", "id": "1", "arm": "pubmed:cites"}}, 3.0)
    D._arm_reward(st, {"arm": "crossref:x", "ask": _ask("crossref:x", page=D.ARM_MAX_PAGE)}, 3.0)
    D._arm_reward(st, {"arm": "no ask kept"}, 3.0)
    assert st["refill_plan"] == [] and st["arms_run"]["openalex:plain"]["n"] == 1
    D._arm_reward(st, {"arm": "crossref:titles", "ask": _ask("crossref:titles", kind="bare", page=3)}, 0.3)
    assert st["refill_plan"] == [_ask("crossref:titles", kind="bare", page=4)]
    D._arm_reward(st, {}, 3.0)                                                 # a page no ask brought: nothing happens
    monkeypatch.setenv("MIKO_ARMS", "0")
    D._arm_reward(st, {"arm": "pubmed:plain", "ask": _ask("pubmed:plain", src="pubmed")}, 3.0)
    assert len(st["refill_plan"]) == 1 and st["arms_run"]["pubmed:plain"]["n"] == 1       # counted, not acted on


def test_the_lesson_is_kept_between_runs(monkeypatch, tmp_path):
    _on(monkeypatch, tmp_path)
    run1 = {"qkey": "pyramid razor", "arms_run": {"crossref:experiment": {"n": 4, "sum": 6.0},
                                                    "pubmed:plain": {"n": 3, "sum": 0.0}}}
    table = D._arms_save(run1, str(tmp_path))
    assert table["crossref:experiment"]["papers"] == 4 and table["crossref:experiment"]["this_run"] == [4, 6.0]
    lines = [json.loads(x) for x in (tmp_path / D.ARMS_FILE).read_text(encoding="utf-8").splitlines()]
    assert [(r["arm"], r["n"], r["sum"], r["qkey"]) for r in lines] == [
        ("crossref:experiment", 4, 6.0, "pyramid razor"), ("pubmed:plain", 3, 0.0, "pyramid razor")]
    with open(tmp_path / D.ARMS_FILE, "a", encoding="utf-8") as fh:
        fh.write("<<<<<<< a merge marker\n{broken\n")                           # a bad line is skipped, not fatal
    run2 = {"qkey": "another question", "arms_run": {"pubmed:plain": {"n": 1, "sum": 2.0}}}
    assert D._arms_prior(run2) == {"crossref:experiment": [4, 6.0], "pubmed:plain": [3, 0.0]}
    plan = [_ask("pubmed:plain", "a", src="pubmed"), _ask("crossref:experiment", "b")]
    assert D._arm_pick(run2, plan)["q"] == "b"                                 # what run 1 learned decides in run 2
    table = D._arms_save(run2, str(tmp_path))
    assert table["pubmed:plain"]["papers"] == 4 and table["pubmed:plain"]["value"] == 2.0
    assert table["crossref:experiment"]["this_run"] == [0, 0.0]
    assert D._arms_prior({}) == {"crossref:experiment": [4, 6.0], "pubmed:plain": [4, 2.0]}


def test_nothing_is_written_when_no_ask_brought_a_paper_or_when_switched_off(monkeypatch, tmp_path):
    _on(monkeypatch, tmp_path)
    assert D._arms_save({"arms_run": {}}, str(tmp_path)) == {}
    monkeypatch.setenv("MIKO_ARMS", "0")
    D._arms_save({"arms_run": {"pubmed:plain": {"n": 1, "sum": 2.0}}}, str(tmp_path))
    assert not (tmp_path / D.ARMS_FILE).exists()


# ---------------------------------------------------------------- the title rule 'the subject is the treatment'
class _JudgedKB:
    """a knowledge base that remembers the small judge said NO to every paper."""
    folder = ""

    def judged_off_topic(self, url, key, days=14.0):
        return True


Q_PYR = "pyramid power controlled experiments biosensor water food measurements"
T_ENZYME = ("AFM study of changes in properties of horseradish peroxidase after incubation of its solution near "
            "a pyramidal structure")
T_NEURON = "Effect of ketamine on pyramidal neurons in rats"


def _work(title, n):
    return {"w": {"url": "https://doi.org/10.1/x%d" % n, "title": title, "abstract": "", "src": "epmc"},
            "reason": "paper", "arm": "epmc:learned"}


def test_an_old_no_of_the_small_judge_does_not_hide_a_paper_whose_title_says_it_tested_the_subject(monkeypatch, tmp_path):
    monkeypatch.setenv("MIKO_SMART", "1")
    monkeypatch.delenv("MIKO_TREAT", raising=False)
    monkeypatch.delenv("MIKO_DAVID", raising=False)             # no body: nothing of hers is opened or written
    monkeypatch.setitem(D._SM, "kb", _JudgedKB())
    assert D._treatment(Q_PYR, T_ENZYME) == ("near a pyramidal", "enzyme") and D._treatment(Q_PYR, T_NEURON) is None
    st = {"question": Q_PYR, "qkey": "k", "visited": set(), "seed_queue": [],
          "works_pool": [_work(T_NEURON, 1), _work(T_ENZYME, 2)]}
    assert D._queue_works(st, str(tmp_path)) == 1
    assert [it["work"]["title"] for it in st["seed_queue"]] == [T_ENZYME]      # the neuron paper stays judged off
    monkeypatch.setenv("MIKO_TREAT", "0")                                      # switched off: the old verdict rules
    st = {"question": Q_PYR, "qkey": "k", "visited": set(), "seed_queue": [], "works_pool": [_work(T_ENZYME, 2)]}
    assert D._treatment(Q_PYR, T_ENZYME) is None and D._queue_works(st, str(tmp_path)) == 0
