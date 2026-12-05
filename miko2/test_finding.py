# -*- coding: utf-8 -*-
"""Tests of finding.py: what a finding prints besides the board and the sugya. No network, no model."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evidence as EV  # noqa: E402
import finding as FND  # noqa: E402

R = EV.RANK
NO_SIDE = "MEASURED, TAKES NO SIDE"
COMPUTED = "COMPUTED OR PROPOSED, NOT MEASURED"
Q = "great pyramid resonance electromagnetic Balezin 2018"
TERMS = ("balezin", "2018", "great", "pyramid", "resonance", "electromagnetic")


def term_in(term, text):
    return term.lower() in (text or "").lower()


def F(claim, url, grade, pol=None, **kw):
    f = {"id": "%s|%s" % (url, claim[:40]), "claim": claim, "url": url, "kind": "paper", "grade": grade,
         "rank": R[grade], "polarity": pol, "outcome": None, "authors": [], "year": None, "title": url,
         "verified": 1, "insts": [], "funders": [], "tags": [], "conf_named": [], "conf_missing": [], "checks": []}
    f.update(kw)
    return f


def _section(text, head):
    """the lines printed under one heading (up to the next blank line)."""
    lines = text.split("\n")
    at = [i for i, line in enumerate(lines) if line.startswith(head)]
    if not at:
        return None
    out = []
    for line in lines[at[0] + 1:]:
        if not line.strip():
            break
        out.append(line)
    return out


def test_a_measured_line_that_takes_no_side_and_a_models_result_are_printed():
    """05.12.2026: the paper a question named was missing from its own finding -- the sugya has a place only for
    who says FOR and who says AGAINST."""
    facts = [
        F("Seeds under the pyramid germinated faster than the controls (p = 0.01).", "doi:rubik", "controlled", "for",
          outcome="growth", authors=["Beverly Rubik"], year=2016),
        F("Statistical tests show clustering near 14 cubits (p < 0.05).", "doi:cubits", "uncontrolled",
          authors=["Joonas Saarinen"], year=2025, p=0.05),
        F("The chamber was 3 m wide and the samples were weighed after 14 days.", "doi:other", "uncontrolled"),
        F("With numerical simulations it is found that the Great Pyramid concentrates electromagnetic energy at "
          "resonance.", "doi:balezin", "theory", authors=["Mikhail Balezin"], year=2018,
          title="Electromagnetic properties of the Great Pyramid", tags=["computed, not measured"]),
        F("We propose that a cavity may act as a resonator.", "doi:idea", "theory"),
    ]
    text, _ = FND.render(Q, facts, q_terms=TERMS, term_in=term_in)
    no_side, computed = _section(text, NO_SIDE), _section(text, COMPUTED)
    assert len(no_side) == 2 and "14 cubits" in no_side[0] + no_side[1]
    assert not any("germinated" in line for line in no_side)              # it takes a side: its place is the sugya
    assert "S1" in text and "germinated" in text
    assert len(computed) == 2 and "doi:balezin" in computed[0]            # the paper the question names comes first
    assert "computed, not measured" in computed[0]


def test_the_short_lists_are_short_and_absent_when_there_is_nothing_for_them():
    many = [F("The sample number %d weighed %d g after 14 days." % (i, 10 + i), "doi:w%d" % (i // 3), "uncontrolled")
            for i in range(30)]
    text, _ = FND.render(Q, many, q_terms=TERMS, term_in=term_in)
    lines = _section(text, NO_SIDE)
    assert len(lines) == FND.MAX_NO_SIDE + 1 and lines[-1].strip() == "(+%d more in the knowledge base)" % (30 - FND.MAX_NO_SIDE)
    urls = [line.rsplit("[", 1)[1] for line in lines[:-1]]
    assert max(urls.count(u) for u in set(urls)) == 2                     # at most two lines of one source
    assert _section(text, COMPUTED) is None
    only_sides = [F("Seeds under the pyramid germinated faster than the controls.", "doi:r", "controlled", "for",
                    outcome="growth", authors=["Beverly Rubik"])]
    text, _ = FND.render(Q, only_sides, q_terms=TERMS, term_in=term_in)
    assert _section(text, NO_SIDE) is None and _section(text, COMPUTED) is None
