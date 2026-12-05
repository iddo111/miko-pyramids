# -*- coding: utf-8 -*-
"""Tests of sugya.py: the rules that put every claim through objections, answers and a verdict.
No network, no model: facts in, verdicts out."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evidence as EV  # noqa: E402
import sugya as SG  # noqa: E402

R = EV.RANK
SHAPE = "same-volume control of another shape"


def F(claim, url, grade, pol=None, kind="paper", outcome=None, authors=(), owner=None, year=None, p=None, n=None,
      named=(), missing=(), checks=(), title="", **kw):
    f = {"id": "%s|%s" % (url, claim[:30]), "claim": claim, "url": url, "kind": kind, "grade": grade,
         "rank": R[grade], "polarity": pol, "outcome": outcome, "authors": list(authors), "owner": owner,
         "year": year, "p": p, "n": n, "conf_named": list(named), "conf_missing": list(missing),
         "checks": list(checks), "title": title or url, "verified": 1, "insts": [], "funders": [], "tags": []}
    f.update(kw)
    return f


def term_in(term, text):
    return term.lower() in (text or "").lower()


def by_id(s):
    return {x["id"]: x for x in s["sides"]}


def kinds(side):
    return [o["k"] for o in side["objections"]]


def takagi(n_papers=2, named=("a control point away from the object",), missing=(SHAPE, "temperature")):
    return [F("The pyramid effect on the biosensors was significant (p = 0.006).", "doi:t%d" % i, "controlled", "for",
              outcome="biosensor", authors=["Osamu Takagi", "M. Sakamoto"], year=2019 + i, p=0.006, named=named,
              missing=missing) for i in range(n_papers)]


WIKI = "https://en.wikipedia.org/wiki/Pyramid_power"


def wiki_against(grade="controlled"):
    return F("With control protocols in place, there was no significant difference between items in pyramids and "
             "items outside.", WIKI, grade, "against", kind="page", title="Pyramid power - Wikipedia")


# ---------------------------------------------------------------- who is a side
def test_one_group_is_one_side_and_a_page_owner_speaks_for_himself():
    facts = takagi(3) + [wiki_against(),
                         F("Bovis claimed that a pyramid mummified dead cats.", WIKI, "anecdote", "for", kind="page",
                           owner="Bovis", outcome="preservation", title="Pyramid power - Wikipedia")]
    s = SG.build(facts, ("pyramid",), term_in, "pyramid power")
    who = [x["who"] for x in s["sides"]]
    assert len(s["sides"]) == 3
    assert any(w.startswith("Osamu Takagi et al. 2019-2021 (3 sources)") for w in who)
    assert any(w.startswith("Bovis (as told by: Pyramid power") for w in who)
    assert any("nobody is named" in w for w in who)


def test_two_voices_of_one_page_pulling_the_same_way_are_one_party():
    facts = [wiki_against("controlled"),
             F("MythBusters tested pyramid power and found no effect.", WIKI, "uncontrolled", "against", kind="page",
               owner="MythBusters", title="Pyramid power - Wikipedia")]
    s = SG.build(facts, (), term_in, "pyramid power")
    assert len(s["sides"]) == 1 and s["sides"][0]["rank"] == R["controlled"]


# ---------------------------------------------------------------- objections, answers, verdicts
def test_one_group_with_no_other_shape_control_stays_open():
    s = SG.build(takagi(2) + [wiki_against()], ("razor", "blade"), term_in, "razor blade sharpness under a pyramid")
    t = [x for x in s["sides"] if x["pol"] == "for"][0]
    assert t["verdict"] == "תיקו"
    assert "one group" in kinds(t) and SHAPE in kinds(t) and "counter-source" in kinds(t)
    assert "biosensor" in t["scope"] and "sharpness" in t["scope"]          # measured one thing, asked another
    assert len(s["machloket"]) == 1 and s["closing"].startswith("המוציא מחברו עליו הראיה")
    assert "independent group" in s["closing"] and "another shape" in s["closing"]
    text = "\n".join(SG.render(s))
    for word in ("מימרא", "קושיא", "כלל ופרט", "מחלוקת", "=> תיקו"):
        assert word in text


def test_the_sources_own_sentence_answers_the_objection():
    facts = takagi(1, named=("a control point away from the object", SHAPE), missing=("temperature",))
    facts.append(F("A cube of the same volume was measured beside the pyramid.", "doi:t0", "controlled",
                   outcome="biosensor", authors=["Osamu Takagi"], named=(SHAPE,)))
    t = SG.build(facts, (), term_in, "pyramid")["sides"][0]
    ob = [o for o in t["objections"] if o["k"] == SHAPE][0]
    assert "cube of the same volume" in ob["answer"]
    assert t["verdict"] == "תיקו" and t["why"] == "open: one group only"      # that one is still open


def test_two_independent_groups_with_the_key_control_stand():
    a = F("Blades under the pyramid stayed sharper than blades under the cube (p = 0.01).", "doi:a", "controlled",
          "for", outcome="sharpness", authors=["A. Novak"], p=0.01, n=40, named=(SHAPE,))
    b = F("Edge radius grew slower under the pyramid than under the box (p = 0.02).", "doi:b", "blinded", "for",
          outcome="sharpness", authors=["B. Stone"], p=0.02, n=30, named=(SHAPE, "blind assessment"))
    s = SG.build([a, b], ("razor",), term_in, "razor blade sharpness")
    assert [x["verdict"] for x in s["sides"]] == ["מסקנא", "מסקנא"]
    assert all(any(n.startswith("תניא נמי הכי") for n in x["notes"]) for x in s["sides"])
    assert s["closing"] == "" and not s["machloket"]


def test_a_named_controlled_test_overturns_a_say_so_but_a_page_summary_does_not():
    bovis = F("Bovis claimed that a pyramid kept meat from rotting.", WIKI, "anecdote", "for", kind="page",
              owner="Bovis", outcome="preservation")
    paper = F("Meat under the pyramid spoiled as fast as meat under the cube (p = 0.6).", "doi:c", "controlled",
              "against", outcome="preservation", authors=["C. Reed"], p=0.6, n=24)
    s = SG.build([bovis, paper], (), term_in, "pyramid food preservation")
    b = [x for x in s["sides"] if x["pol"] == "for"][0]
    assert b["verdict"] == "תיובתא"
    assert [o.get("rule") for o in b["objections"] if o["k"] == "counter-source"] == ["קל וחומר"]
    assert not s["machloket"]                                   # decided, so not a standing dispute
    s = SG.build([bovis, wiki_against()], (), term_in, "pyramid food preservation")
    assert [x for x in s["sides"] if x["pol"] == "for"][0]["verdict"] == "תיקו"   # nobody is named on the page


def test_a_stronger_design_does_not_overturn_a_controlled_result_alone():
    a = takagi(1)
    b = F("In a blind test the biosensors showed no pyramid effect (p = 0.4).", "doi:d", "blinded", "against",
          outcome="biosensor", authors=["D. Hill"], p=0.4)
    s = SG.build(a + [b], (), term_in, "pyramid")
    t = [x for x in s["sides"] if x["pol"] == "for"][0]
    assert t["verdict"] == "תיקו" and len(s["machloket"]) == 1


def test_different_kinds_of_outcome_do_not_meet():
    b = F("Blades under the pyramid were no sharper than blades under a cube (p = 0.5).", "doi:e", "controlled",
          "against", outcome="sharpness", authors=["E. Marsh"], p=0.5)
    s = SG.build(takagi(1) + [b], (), term_in, "pyramid")
    assert not s["machloket"] and len(s["apart"]) == 1
    assert all("counter-source" not in kinds(x) for x in s["sides"])
    assert any(line.startswith("לא קשיא") for line in SG.render(s))


def test_a_result_that_names_no_kind_is_no_second_voice_for_a_claim_on_growth():
    """05.12.2026: the statistics of a paper on the building of the Great Pyramid 'supported' a seed experiment."""
    rubik = F("Seeds under the pyramid germinated faster than the controls.", "doi:r1", "controlled", "for",
              outcome="growth", authors=["Beverly Rubik"], year=2016, named=["control group", SHAPE])
    other = F("The measured values showed a clear difference between the two groups.", "doi:s1", "controlled", "for",
              authors=["Joonas Saarinen"], year=2025, named=["control group"])
    s = by_id(SG.build([rubik, other], ("pyramid",), term_in, "pyramid plants"))
    for side in s.values():
        assert "one group" in kinds(side) and side["verdict"] == "תיקו"
        assert not any(n.startswith("תניא נמי הכי") for n in side["notes"])
    # two groups on the same kind are still two voices
    kumar = F("Seedlings in the pyramid emerged earlier than the control seedlings.", "doi:k1", "controlled", "for",
              outcome="growth", authors=["Itagi Ravi Kumar"], year=2011, named=["control group", SHAPE])
    s = by_id(SG.build([rubik, kumar], ("pyramid",), term_in, "pyramid plants"))
    assert all(side["verdict"] == "מסקנא" for side in s.values())
    # an objection may still come from a side that names no kind
    s = by_id(SG.build([rubik, wiki_against()], ("pyramid",), term_in, "pyramid plants"))
    assert any("counter-source" in kinds(side) for side in s.values() if side["pol"] == "for")


def test_numbers_that_flip_the_conclusion_overturn_the_claim():
    f = F("The pyramid group was better, t(18) = 1.2, p < 0.05.", "doi:f", "controlled", "for", outcome="growth",
          authors=["F. Gray"], p=0.05,
          checks=["FAIL: t(18) = 1.2 gives p = 0.246; the text says p < 0.05 -- does NOT fit, and the conclusion flips"])
    side = SG.build([f], (), term_in, "plants under a pyramid")["sides"][0]
    assert side["verdict"] == "תיובתא" and "numbers" in side["why"]


def test_retracted_is_overturned():
    f = F("Seedlings grew faster under the pyramid (p = 0.01).", "doi:g", "controlled", "for", outcome="growth",
          authors=["G. Lake"], p=0.01, retracted=1)
    assert SG.build([f], (), term_in, "plants")["sides"][0]["verdict"] == "תיובתא"


def test_many_tests_by_code():
    assert SG.p_list("p = 0.03, p < 0.001 and p = 1.8 × 10−3") == [0.03, 0.001, 0.0018]
    weak = [F("Group A differed (p = 0.03); B did not (p = 0.2); C did not (p = 0.6).", "doi:h", "controlled", "for",
              outcome="growth", authors=["H. Moss"], p=0.03, named=(SHAPE,))]
    ob = [o for o in SG.build(weak, (), term_in, "plants")["sides"][0]["objections"] if o["k"] == "many tests"][0]
    assert ob["strong"] and "answer" not in ob and "0.09" in ob["text"]         # 0.03 x 3 tests
    strong = [F("Three cases differed: p = 0.0006, p = 0.003 and p = 0.004.", "doi:i", "controlled", "for",
                outcome="growth", authors=["I. Dale"], p=0.0006, named=(SHAPE,))]
    ob = [o for o in SG.build(strong, (), term_in, "plants")["sides"][0]["objections"] if o["k"] == "many tests"][0]
    assert not ob["strong"] and "survives" in ob["answer"]


def test_an_ordinary_cause_named_by_one_source_is_asked_of_every_claim_of_that_kind():
    claim = F("Meat under the pyramid lost less weight than meat under the cube (p = 0.01).", "doi:j", "controlled",
              "for", outcome="preservation", authors=["J. Park"], p=0.01, named=(SHAPE,))
    cause = F("The drying of the meat is explained by dehydration in dry air, which any open container gives.",
              "https://skeptic.example/pyramids", "theory", kind="page", outcome="preservation")
    side = SG.build([claim, cause], (), term_in, "pyramid food preservation")["sides"][0]
    ob = [o for o in side["objections"] if o["k"] == "ordinary cause"][0]
    assert ob["rule"] == "בנין אב" and "dehydration" in ob["text"] and "answer" not in ob
    claim2 = dict(claim, conf_named=[SHAPE, "humidity"])
    side = SG.build([claim2, cause], (), term_in, "pyramid food preservation")["sides"][0]
    assert "humidity" in [o for o in side["objections"] if o["k"] == "ordinary cause"][0]["answer"]


def test_nothing_to_argue_gives_no_sides():
    s = SG.build([F("Pyramid power is a belief about pyramids.", WIKI, "background", kind="page")], (), term_in, "x")
    assert s["sides"] == [] and SG.render(s)[1:] == []
