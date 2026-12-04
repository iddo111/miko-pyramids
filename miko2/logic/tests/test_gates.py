# -*- coding: utf-8 -*-
"""Tests for the P1-P5 gates, including the measured Nitzhonot failure
as a permanent fixture (spec §7, lane K3 done criterion)."""
import json
import os

import pytest

from miko2.logic import (Claim, SourcePrior, contains_span, extract_provenance,
                         p1_verbatim, p2_specificity, p3_provenance,
                         p4_contradictions, p5_source_prior, verify_claim)

FIX = os.path.normpath(os.path.join(os.path.dirname(__file__), "..",
                                    "fixtures", "nitzhonot"))


def _load_case():
    with open(os.path.join(FIX, "claims.json"), encoding="utf-8") as f:
        return json.load(f)["claims"]


def _page(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


def _by_id(cid):
    for c in _load_case():
        if c["id"] == cid:
            return c
    raise KeyError(cid)


# ------------------------------------------------------- the fixture itself

def test_fixture_pages_are_real():
    """The saved pages must be the real fetched ones (char counts match the
    2026-09-25 run journal's fetch_ok events)."""
    assert len(_page("80smusic_israeli_90s_scene.txt")) == 3560
    assert len(_page("enwiki_nitzhonot.txt")) == 5386
    assert os.path.getsize(os.path.join(FIX, "grokipedia_nitzhonot.txt")) > 30000


@pytest.mark.parametrize("cid", ["astral_80smusic_paraphrase",
                                 "astral_80smusic_verbatim_span",
                                 "astral_grokipedia"])
def test_astral_projection_claim_rejected(cid):
    """THE done criterion: every Astral Projection->nitzhonot claim is
    rejected on the saved Nitzhonot pages."""
    c = _by_id(cid)
    claim = Claim(text=c["text"], entity=c["entity"],
                  attribute=c["attribute"], span=c.get("span", ""),
                  url=c["url"], source_name=c["source_name"])
    v = verify_claim(claim, _page(c["page"]))
    assert not v.accepted, "%s was ACCEPTED: %s" % (cid, v.summary())


def test_astral_projection_rejected_by_P2_specifically():
    """With a real page span (P1 passes), P2 alone must reject: the 80smusic
    page ties the duo to Goa trance, the broader class, never to nitzhonot."""
    c = _by_id("astral_80smusic_verbatim_span")
    claim = Claim(text=c["text"], entity=c["entity"], attribute=c["attribute"],
                  span=c["span"], url=c["url"], source_name=c["source_name"])
    text = _page(c["page"])
    assert p1_verbatim(claim, text).ok
    g2 = p2_specificity(claim, text)
    assert not g2.ok
    assert "broader class" in g2.reason
    assert any(h in g2.reason for h in ("goa trance", "psytrance", "trance"))


@pytest.mark.parametrize("cid", ["astral_80smusic_paraphrase",
                                 "astral_80smusic_verbatim_span",
                                 "astral_grokipedia", "barkan_enwiki",
                                 "infected_grokipedia", "yahel_hewiki",
                                 "barkan_hewiki_lead"])
def test_fixture_expectations(cid):
    c = _by_id(cid)
    claim = Claim(text=c["text"], entity=c["entity"],
                  attribute=c["attribute"], span=c.get("span", ""),
                  url=c["url"], source_name=c["source_name"])
    text = _page(c["page"])
    exp = c["expect"]
    assert p1_verbatim(claim, text).ok == exp["P1"], "P1 %s" % cid
    assert p2_specificity(claim, text).ok == exp["P2"], "P2 %s" % cid
    if "weight" in exp:
        _, w = p5_source_prior(claim)
        assert w == exp["weight"], "P5 weight %s" % cid
    if "verified" in exp:
        v = verify_claim(claim, text)
        assert v.accepted == exp["verified"], "verified %s: %s" % (cid, v.summary())


# ------------------------------------- SUPERVISOR LAW 2026-09-25 18:37
# VERIFIED = P1 (verbatim span) + P2 (specificity) + the page names a source.
# P3's full provenance chain is a BONUS on the verdict, never a gate.

def test_barkan_and_yahel_verify_on_saved_pages():
    """The supervisor's done criterion, positive side."""
    for cid in ("barkan_enwiki", "yahel_hewiki"):
        c = _by_id(cid)
        claim = Claim(text=c["text"], entity=c["entity"],
                      attribute=c["attribute"], span=c.get("span", ""),
                      url=c["url"], source_name=c["source_name"])
        v = verify_claim(claim, _page(c["page"]))
        gates = {g.gate: g.ok for g in v.gates}
        assert v.accepted, "%s not verified: %s" % (cid, v.summary())
        assert gates.get("P1") and gates.get("P2") and gates.get("P3-page")


def test_astral_still_rejected_under_new_rule():
    """The negative side must not move: every Astral Projection -> nitzhonot
    claim stays rejected (P1/P2), the relaxed P3 changes nothing for it."""
    for cid in ("astral_80smusic_paraphrase", "astral_80smusic_verbatim_span",
                "astral_grokipedia"):
        c = _by_id(cid)
        claim = Claim(text=c["text"], entity=c["entity"],
                      attribute=c["attribute"], span=c.get("span", ""),
                      url=c["url"], source_name=c["source_name"])
        v = verify_claim(claim, _page(c["page"]))
        assert not v.accepted, "%s ACCEPTED under the new rule" % cid
        assert any(g.gate in ("P1", "P2") and not g.ok for g in v.gates)


def test_p3_chain_is_bonus_not_gate():
    """A claim on a source-naming page verifies WITHOUT any in-sentence
    provenance chain; the chain result rides along as a bonus."""
    c = _by_id("barkan_enwiki")
    claim = Claim(text=c["text"], entity=c["entity"],
                  attribute=c["attribute"], span=c.get("span", ""),
                  url=c["url"])  # no source_name, no chain in the text
    v = verify_claim(claim, _page(c["page"]))
    assert v.accepted
    assert v.bonus and v.bonus[0].gate == "P3-chain" and not v.bonus[0].ok
    assert not any(g.gate == "P3-chain" for g in v.gates)  # bonus, not a gate


def test_page_without_source_cannot_verify():
    """P1+P2 pass but the page names no source -> NOT verified (the door
    maps this to unverified, not rejected)."""
    page = ("Nitzhonot is uplifing trance. "
            "The most notable artist from this genre is Eyal Barkan. "
            "That is all this page says, with zero references anywhere.")
    claim = Claim(text="Eyal Barkan was the most notable Israeli nitzhonot artist",
                  entity="Eyal Barkan", attribute="nitzhonot",
                  span="The most notable artist from this genre is Eyal Barkan",
                  url="https://sourceless.example/x")
    v = verify_claim(claim, page)
    assert not v.accepted
    assert [g.gate for g in v.rejections] == ["P3-page"]


# ------------------------------------------------------- P1 unit

def test_p1_normalization_variants():
    page = 'He said: “Nitzhonot — victories — emerged in Israel.”  Yes.'
    assert contains_span(page, 'nitzhonot - victories - emerged in israel')
    assert not contains_span(page, "emerged in Greece")


def test_p1_hebrew_niqqud_insensitive():
    assert contains_span("מִיתִיבֵי אמר רב", "מיתיבי")


def test_p1_rejects_paraphrase():
    c = _by_id("astral_80smusic_paraphrase")
    claim = Claim(text=c["text"], url=c["url"])
    assert not p1_verbatim(claim, _page(c["page"])).ok


# ------------------------------------------------------- P2 unit

def test_p2_positive_anaphora():
    c = _by_id("barkan_enwiki")
    claim = Claim(text=c["text"], entity=c["entity"],
                  attribute=c["attribute"], span=c["span"])
    g = p2_specificity(claim, _page(c["page"]))
    assert g.ok and "anaphora" in g.reason


def test_p2_entity_absent():
    c = _by_id("astral_grokipedia")
    claim = Claim(text=c["text"], entity=c["entity"], attribute=c["attribute"])
    g = p2_specificity(claim, _page(c["page"]))
    assert not g.ok and "never appears" in g.reason


def test_p2_requires_structure():
    g = p2_specificity(Claim(text="something happened"), "any page")
    assert not g.ok


# ------------------------------------------------------- P3 unit

def test_p3_gemma_chain():
    chain = extract_provenance("אמר רב יהודה אמר רב טובי")
    assert "טובי" in chain and "יהודה" in chain


def test_p3_english_attribution():
    chain = extract_provenance("According to Ynet, the album went gold.")
    assert any("Ynet" in c for c in chain)


def test_p3_unnamed_source_rejected():
    g = p3_provenance(Claim(text="Everyone knows this is true."))
    assert not g.ok


def test_p3_named_source_accepted():
    g = p3_provenance(Claim(text="X happened.", source_name="Maariv 2001"))
    assert g.ok and "Maariv 2001" in g.reason


# ------------------------------------------------------- P4 unit

def test_p4_dissent_not_average():
    a = Claim(text="c1", entity="Nitzhonot", attribute="founded in year",
              value="1997", url="https://a.example", source_name="A")
    b = Claim(text="c2", entity="Nitzhonot", attribute="founded in year",
              value="1998", url="https://b.example", source_name="B")
    dissent = p4_contradictions([a, b])
    assert len(dissent) == 1
    vals = {p["value"] for p in dissent[0]["positions"]}
    assert vals == {"1997", "1998"}  # both kept — never "1997.5"


def test_p4_agreement_is_silent():
    a = Claim(text="c1", entity="X", attribute="year", value="1998")
    b = Claim(text="c2", entity="X", attribute="year", value="1998")
    assert p4_contradictions([a, b]) == []


# ------------------------------------------------------- P5 unit

def test_p5_seed_ordering():
    p = SourcePrior()
    assert (p.prior("https://www.ynet.co.il/article/1")
            > p.prior("https://en.wikipedia.org/wiki/X")
            > p.prior("https://grokipedia.com/page/x"))


def test_p5_learns_and_saves_atomically(tmp_path):
    path = str(tmp_path / "prior.json")
    p = SourcePrior(path)
    before = p.prior("https://unknown-blog.example/post")
    p.update("https://unknown-blog.example/post", 1.0)
    p.save()
    p2 = SourcePrior(path)
    assert p2.prior("https://unknown-blog.example/post") > before
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]
