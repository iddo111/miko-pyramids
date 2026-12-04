# -*- coding: utf-8 -*-
"""logic.py -- the door's documented integration hook (K2 <-> K3).

לזכרה של עלמה ז״ל.

K2's door_search.py calls miko2/logic/logic.py::verify_claims(
question, url, title, text, claims) if it exists. K3 built the gates
(P1-P5, in this package) but not this shim -- measured 2026-09-25: the
door logged logic_layer:false on a live run while the gates sat here
green. Track SWARM-M wrote this file to close that broken window.

The package modules use relative imports, so they cannot be imported as
top-level modules; the door's sys.path trick imports THIS file as the
top-level module "logic". We therefore load the real package under an
alias with importlib and re-export what the door needs.
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_pkg():
    name = "miko2_logic_pkg"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_HERE, "__init__.py"),
        submodule_search_locations=[_HERE])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_pkg = _load_pkg()
_journal = importlib.import_module(_pkg.__name__ + ".journal")
_norm = importlib.import_module(_pkg.__name__ + ".normalize")

Claim = _pkg.Claim
SourcePrior = _pkg.SourcePrior
verify_claim = _pkg.verify_claim

# Run-scoped prior: the door replaces this with one persisted per run.
_prior = SourcePrior()

SNAP_MIN_TOKENS = 4
SNAP_THRESHOLD = 0.72


def _snap_to_verbatim(claim_text, page_text):
    """Small fleet models paraphrase even when ordered to quote (measured:
    0/31 claims verbatim across the 2026-09-25 runs, so P1 rejected
    everything and the logic layer could never function). The model
    PROPOSES, the page DISPOSES: find the page sentence the claim is a
    paraphrase of; if the token overlap is high, that REAL sentence
    becomes the claim's span. A claim with no close page sentence keeps
    its own text as the span and fails P1 honestly."""
    ct = set(_pkg.normalize(claim_text).split())
    if len(ct) < SNAP_MIN_TOKENS:
        return None, 0.0
    best, best_s = 0.0, None
    for s in _norm.sentences(page_text or ""):
        st = set(_pkg.normalize(s).split())
        if not st:
            continue
        ov = len(ct & st) / float(len(ct))
        if ov > best:
            best, best_s = ov, s
    if best_s is not None and best >= SNAP_THRESHOLD:
        return best_s, best
    return None, best


def set_prior(prior):
    global _prior
    _prior = prior


def verify_claims(question, url, title, text, claims):
    """The door's contract. Free-text bullets in; per-claim verdicts out.

    Each bullet is treated as its own supporting span after a
    snap-to-verbatim attempt (the door's prompt demands verbatim quotes;
    the snap rescues near-quotes and leaves true fabrications to P1).
    Entity/attribute structure comes from K3's heuristic.
    """
    out = []
    for c in claims:
        claim = _journal.structure_claim(c, url=url)
        if not claim.span:
            claim.span = claim.text
        snapped, score = _snap_to_verbatim(claim.text, text)
        if snapped:
            claim.span = snapped
            claim.meta["snapped"] = round(score, 3)
        try:
            if not claim.entity or not claim.attribute:
                # K3's own rule (verify_journal docstring): claims with no
                # entity/attribute structure are P2-SKIPPED, still P1-checked.
                # A verbatim span with no copula is not punished for the
                # parser's limits -- it stays unverified, never rejected.
                g1 = _pkg.p1_verbatim(claim, text or "")
                w = _prior.prior(claim.url)
                # LOOSEN 2026-10-13 (Iddo approved 16:5x): a verbatim page sentence that is ON the
                # question's topic-frame is VERIFIED even when the heuristic parser finds no
                # entity/attribute. The topic guard (verify_on_topic) is kept: it is the precision rule.
                # NIGHTLEAD 2026-10-14: with no parsed entity there is nothing else tying the sentence to the
                # subject, so it must name the subject ITSELF -- the page title may not bridge it (review
                # B2: "הסוגה ..." on a genre page; M3: "We are not the band." on a Kraftwerk page).
                on_topic = (bool(g1.ok) and _norm.verify_on_topic(question, "", c)
                            and _norm.verify_on_topic(question, "", claim.span or c))
                out.append({
                    "claim": c,
                    "ok": (True if on_topic else (None if g1.ok else False)),
                    "rejected_by": (None if g1.ok else "P1"),
                    "reason": (("P1 verbatim + on topic; P2/P3 skipped (no entity/attribute)" if on_topic
                                else "P1 ok; P2/P3 skipped (no entity/attribute); off the topic-frame")
                               if g1.ok else g1.reason),
                    "weight": w, "entity": "", "attribute": "",
                    "snapped": claim.meta.get("snapped"),
                    "contradiction_resolved": False,
                })
                continue
            v = verify_claim(claim, text or "", _prior)
            rej = v.rejections
            if rej and all(g.gate == "P3-page" for g in rej) and not _norm.verify_on_topic(question, title or "", c):
                # P1+P2 passed but the page names no source (SUPERVISOR LAW
                # 2026-09-25 18:37): not VERIFIED, but not a contradiction
                # either -- unverified, never punished like a rejection.
                ok, rejected_by = None, None
            elif rej and all(g.gate == "P3-page" for g in rej):
                # LOOSEN 2026-10-13: P1+P2 pass and on topic; a page with no reference list no longer blocks it
                ok, rejected_by = True, None
            else:
                ok = bool(v.accepted)
                rejected_by = rej[0].gate if rej else None
            reason = v.summary()
            if rejected_by is None and ok is None and rej:
                reason = ("P1+P2 pass; not verified: " + rej[0].reason
                          + " (unverified, not rejected)")
            # VERIFIED must be ON the question's topic-frame, not just share
            # one token with it. Measured 22:55: P2 is tautological on page
            # sentences (entity and attribute are slices of the sentence it
            # checks), so any parsed sentence on the page verified. The 22:55
            # guard (names_subject: a question term or an anchored anaphor)
            # still passed ONE shared token: live scar a dev question (2026-09-26,
            # replay-proven 2026-09-27 with the live tree's own code) -- the
            # stemmer read המבנה ("the building") as the question verb בנה
            # ("built"), and three English sentences carried the bare token
            # "ai", so Burj Khalifa's height, generative-AI datacenters,
            # AI-assisted dev and neuro-symbolic AI all led the answer as
            # מאומת. The stamp now needs verify_on_topic: an exact/bridged
            # subject term plus making-frame cover when the subject is a
            # generic concept-word. The door's DISPLAY gate keeps
            # names_subject, unchanged.
            if ok is True and not _norm.verify_on_topic(question, title or "", c):
                ok, rejected_by = None, None
                reason = ("P1+P2+P3 pass; not verified: the sentence is off "
                          "the question's topic-frame (no exact subject term, "
                          "or no making-frame cover for a generic subject) "
                          "(unverified, not rejected)")
            # A CLASS-MEMBERSHIP claim about the question's subject ("X is a
            # <subject> act/band/הרכב") may not verify on its own sentence
            # alone: P2's entity-attribute co-occurrence is tautological when
            # the claim's own span is the only tie on the page (review M3
            # 2026-09-26: "אסטרל פרוג'קשן הוא הרכב ניצחונות מישראל." appended
            # to the page came back VERIFIED). The page must tie the entity
            # to the subject in ANOTHER sentence.
            if ok is True:
                t = _norm.class_membership_term(question, claim.attribute or "")
                if t and not _norm.corroborated(text or "", claim.span, claim.entity, t):
                    ok, rejected_by = None, None
                    reason = ("P1+P2+P3 pass; not verified: the page ties %r to "
                              "%r only in the claim's own sentence (unverified, "
                              "not rejected)" % (claim.entity, t))
            if v.bonus and v.bonus[0].ok:
                reason += " | +bonus: " + v.bonus[0].reason
            out.append({
                "claim": c, "ok": ok,
                "rejected_by": rejected_by,
                "reason": reason,
                "weight": v.weight,
                "entity": claim.entity, "attribute": claim.attribute,
                "snapped": claim.meta.get("snapped"),
                "contradiction_resolved": False,
            })
        except Exception as e:
            out.append({"claim": c, "ok": None, "rejected_by": None,
                        "reason": "logic error: %s" % e,
                        "contradiction_resolved": False})
    return out
