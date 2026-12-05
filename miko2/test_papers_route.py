# -*- coding: utf-8 -*-
"""Tests of the paper routes of door_search.py that need no network and no model: the names learned from the
titles of papers that measured something, and the order in which title-only papers are opened."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import door_search as D  # noqa: E402

Q = "pyramid shape effects measurements controlled studies razor blade food preservation plants"
TAKAGI = "Potential Power of the Pyramidal Structure"


def _state(**kw):
    st = {"question": Q, "subjects": ["pyramid power", "pyramid shape"], "phrases": {}, "refill_plan": []}
    st.update(kw)
    return st


def test_a_name_is_two_title_words_with_a_question_word_and_never_crosses_punctuation():
    assert D._title_phrases(TAKAGI + " VI: Pyramid Effects due to Bio-Entanglement", Q) == ["pyramidal structure"]
    assert D._title_phrases("The Structure, Pyramid by Pyramid", Q) == []          # 'structure, pyramid' is no name
    assert D._title_phrases("Effect of pyramid shape on razor blade sharpness", Q) == [
        "pyramid shape", "razor blade", "blade sharpness"]
    assert D._title_phrases("Quantum dots in silicon", Q) == []                     # no word of the question


def test_one_measured_paper_asks_the_titles_and_two_ask_the_libraries_once():
    st = _state()
    assert D._learn_phrases(st, TAKAGI, "u1", None) == 0
    assert [a["arm"] for a in st["refill_plan"]] == ["crossref:learned-titles"]            # one paper: titles only
    assert D._learn_phrases(st, TAKAGI, "u1", None) == 0 and len(st["refill_plan"]) == 1    # the same paper again
    assert D._learn_phrases(st, TAKAGI + " II", "u2", None) == 1
    assert [a["arm"] for a in st["refill_plan"]] == ["epmc:learned", "openalex:learned", "crossref:learned-titles"]
    assert all(a["q"] == "pyramidal structure" for a in st["refill_plan"])
    assert D._learn_phrases(st, TAKAGI + " III", "u3", None) == 0                           # asked once per run
    assert len(st["refill_plan"]) == 3


def test_the_subjects_own_name_is_never_a_learned_name():
    st = _state()
    D._learn_phrases(st, "Pyramid power and plants", "u1", None)
    D._learn_phrases(st, "Pyramid power and seeds", "u2", None)
    assert st["refill_plan"] == [] and st["phrases"]["pyramid power"] == ["u1", "u2"]


def test_no_plan_yet_means_nothing_is_learned():
    st = _state()
    del st["refill_plan"]
    assert D._learn_phrases(st, TAKAGI, "u1", None) == 0 and st["phrases"] == {}


def test_a_title_that_is_only_the_subjects_name_is_not_opened():
    st = _state()
    assert D._only_the_name(st, "Pyramid Power") and D._only_the_name(st, "The Power of the Pyramid")
    assert not D._only_the_name(st, "Pyramid Power in Colors")
    assert not D._only_the_name(st, TAKAGI)


def test_title_only_papers_with_a_known_name_or_more_question_words_come_first():
    st = _state()
    plain = D._bare_score(st, "Pyramid Power in Colors")
    assert D._bare_score(st, "Effect of pyramid shape on razor blade sharpness") > plain   # more of the question
    assert D._bare_score(st, TAKAGI + " II") == plain                                      # nothing learned yet
    st["phrases"] = {"pyramidal structure": ["u1"]}                   # one paper with that name measured something
    assert D._bare_score(st, TAKAGI + " II") > plain


def test_a_name_in_a_title_does_not_cross_a_dash():
    """05.12.2026: 'within a pyramid model--a preliminary study' gave the name 'pyramid model--a'."""
    assert D._title_phrases("Biological phenomena within a pyramid model--a preliminary study on wound healing",
                            Q) == ["pyramid model"]
    assert D._title_phrases("Effect of varying durations of pyramid exposure - an indication towards overexposure",
                            Q) == ["pyramid exposure"]
