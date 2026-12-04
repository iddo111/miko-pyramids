# -*- coding: utf-8 -*-
"""P1-P5 — the logic code layer, hard rules as code. stdlib only.

P1  a claim counts only if its supporting span is found verbatim
    (normalized) in the fetched page text.
P2  entity-attribute specificity: "X is <genre>" needs the page to tie X
    to <genre>, not to a broader class.
P3  provenance: SUPERVISOR LAW 2026-09-25 18:37 — the verification GATE is
    page-level: the page must name a source (references section, citation
    markers, attribution). The full in-sentence provenance chain
    (p3_provenance) stays as a BONUS on the verdict, never a gate — it was
    measured too strict for the open web (verified_claims=0 across every
    live run of 2026-09-25).
P4  contradiction check across sources -> dissent, never a silent average.
P5  source-quality prior, learned by MIKO, seeded:
    primary press/archives/APIs > wikis > AI-written aggregators.
"""
import json
import os
import re
import tempfile
from urllib.parse import urlparse

from .claims import Claim, GateResult, Verdict
from .normalize import normalize, normalize_punct_light, contains_span, sentences

# Anaphoric genre references — "this genre" etc. resolve to the attribute
# named in the PREVIOUS sentence (Eyal Barkan: "nitzhonot reached mainstream
# success... The most notable artist from this genre is Eyal Barkan").
ANAPHORA_RE = re.compile(
    r"\b(this|the|that) (genre|subgenre|style|scene)\b|"
    r"הז'אנר הזה|הסגנון הזה", re.I)

# ---------------------------------------------------------------- P2 taxonomy
# Specific term -> broader classes it must NOT be confused with. A page that
# ties the entity only to a hypernym has NOT tied it to the attribute.
HYPERNYMS = {
    "nitzhonot": ["goa trance", "psychedelic trance", "psytrance", "trance",
                  "גואה טראנס", "פסי טראנס", "פסיטראנס", "טראנס"],
}

# ---------------------------------------------------------------- P3 patterns
ATTRIBUTION_RES = [
    re.compile(r"according to ([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,3})", re.I),
    re.compile(r"(?:said|says|wrote|writes|told|states|stated|reported|reports)"
               r" (?:by |to )?([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,3})", re.I),
    re.compile(r"([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,3}) (?:said|says|wrote|"
               r"writes|told|states|stated|reported|reports)"),
    # אמר רב X אמר רב Y — the Gemara provenance chain
    re.compile(r"אמר (רב|רבי|ר\.) ([\w׳״'-]+(?: [\w׳״'-]+)?) אמר (רב|רבי|ר\.) ([\w׳״'-]+(?: [\w׳״'-]+)?)"),
    re.compile(r"אמר (רב|רבי|ר\.) ([\w׳״'-]+(?: [\w׳״'-]+)?)"),
    re.compile(r"בשם ([\w׳״'-]+(?: [\w׳״'-]+)?)"),
]

# ---------------------------------------------------------------- P5 seed tiers
TIER_PRIMARY = 1.0    # press archives, interviews, official APIs
TIER_REFERENCE = 0.6  # encyclopedias, community wikis
TIER_AGGREGATOR = 0.3  # AI-written / SEO content farms

SEED_DOMAINS = {
    # primary press / archives / structured APIs
    "ynet.co.il": TIER_PRIMARY, "maariv.co.il": TIER_PRIMARY,
    "haaretz.co.il": TIER_PRIMARY, "discogs.com": TIER_PRIMARY,
    "archive.org": TIER_PRIMARY, "web.archive.org": TIER_PRIMARY,
    "isratrance.com": TIER_PRIMARY, "sefaria.org": TIER_PRIMARY,
    # reference / community wiki
    "wikipedia.org": TIER_REFERENCE, "wikiwand.com": TIER_REFERENCE,
    "rateyourmusic.com": TIER_REFERENCE, "last.fm": TIER_REFERENCE,
    # AI-written aggregators / content farms
    "grokipedia.com": TIER_AGGREGATOR, "melodigging.com": TIER_AGGREGATOR,
}
DEFAULT_PRIOR = 0.5


def _domain(url):
    d = urlparse(url).netloc.lower()
    return d[4:] if d.startswith("www.") else d


# ------------------------------------------------------------------- P1
def p1_verbatim(claim, page_text):
    """The supporting span must be found verbatim (normalized) in the page."""
    span = claim.span or claim.text
    if contains_span(page_text, span):
        return GateResult("P1", True, "span found verbatim (normalized)")
    return GateResult("P1", False,
                      "supporting span not found in page text: %.80r" % span)


# ------------------------------------------------------------------- P2
def p2_specificity(claim, page_text):
    """The page must tie the ENTITY to the ATTRIBUTE specifically — not to a
    broader class. Co-occurrence is judged per sentence, with a one-sentence
    lookback for anaphora ("the most notable artist from this genre ...")."""
    if not claim.entity or not claim.attribute:
        return GateResult("P2", False, "claim lacks entity or attribute")
    attr = normalize(claim.attribute)
    hypers = [normalize(h) for h in HYPERNYMS.get(attr, [])]
    ent_light = normalize_punct_light(claim.entity)
    attr_light = normalize_punct_light(claim.attribute)
    sents = sentences(page_text)
    ent_idx = [i for i, s in enumerate(sents)
               if ent_light in normalize_punct_light(s)]
    if not ent_idx:
        return GateResult("P2", False,
                          "entity %r never appears in the page" % claim.entity)
    tied_hyper = []
    for i in ent_idx:
        ns = normalize_punct_light(sents[i])
        if attr_light in ns:
            return GateResult("P2", True,
                              "page ties %r to %r in one sentence"
                              % (claim.entity, claim.attribute))
        if ANAPHORA_RE.search(sents[i]) and i > 0:
            prev = normalize_punct_light(sents[i - 1])
            if attr_light in prev:
                return GateResult("P2", True,
                                  "page ties %r to %r via anaphora"
                                  % (claim.entity, claim.attribute))
        tied_hyper.extend(h for h in hypers
                          if normalize_punct_light(h) in ns)
    if tied_hyper:
        return GateResult(
            "P2", False,
            "page ties %r only to broader class %r, never to %r"
            % (claim.entity, tied_hyper[0], claim.attribute))
    return GateResult(
        "P2", False,
        "entity appears but never in a sentence with %r" % claim.attribute)


# ------------------------------------------------------------------- P3
def extract_provenance(text):
    """Attribution chain, oldest last: 'אמר רב X אמר רב Y' -> [Y, X]-style
    (the reporter is first, the origin last, like the Gemara's)."""
    chain = []
    for rx in ATTRIBUTION_RES:
        for m in rx.finditer(text):
            names = [g for g in m.groups() if g and not g.startswith(("רב", "רבי", "ר."))]
            if not names:
                names = [g for g in m.groups() if g]
            chain.extend(n.strip() for n in names if n and n.strip())
    return chain


def p3_provenance(claim):
    """A claim must be attributable: either a named source on the claim or an
    attribution chain inside its own text. Since the 18:37 supervisor law this
    is a BONUS on the verdict, not a gate (page_names_source is the gate)."""
    chain = extract_provenance(claim.text)
    if claim.source_name:
        chain = [claim.source_name] + [c for c in chain if c != claim.source_name]
    if not chain:
        return GateResult("P3-chain", False, "no named source and no attribution chain")
    return GateResult("P3-chain", True, "provenance: " + " <- ".join(chain[:4]))


# ------------------------------------------------- P3-page (the actual gate)
# A page "names a source" when it carries a references/sources section,
# footnote citation markers, or an attribution phrase. Deliberately loose:
# the gate is only "does this page stand behind its statements at all";
# HOW MUCH it is trusted is P5's weight, not this gate's business.
PAGE_SOURCE_RES = [
    re.compile(r"הערות שוליים"),                        # wikipedia references
    re.compile(r"קישורים חיצוניים"),                    # external links
    re.compile(r"^\s*references\s*$", re.I | re.M),
    re.compile(r"^\s*external links\s*$", re.I | re.M),
    re.compile(r"^\s*sources\s*$", re.I | re.M),
    re.compile(r"\[\d{1,3}\]"),                         # footnote markers [1]
    re.compile(r"לפי |על פי |כך (?:אמר|אמרה|סיפר|כתב|כתבה)|מקור\s*:"),
    re.compile(r"\baccording to\b", re.I),
]


def page_names_source(page_text):
    """SUPERVISOR LAW 2026-09-25 18:37: VERIFIED = P1 + P2 + the page names
    a source. This is the gate; p3_provenance's full chain is a bonus."""
    if not page_text:
        return GateResult("P3-page", False, "no page text")
    hits = sum(1 for rx in PAGE_SOURCE_RES if rx.search(page_text))
    prov = extract_provenance(page_text)
    if hits or prov:
        return GateResult("P3-page", True,
                          "page names a source (%d section/citation patterns, "
                          "%d attributions)" % (hits, len(prov)))
    return GateResult("P3-page", False,
                      "page names no source: no references section, no "
                      "citation markers, no attribution")


# ------------------------------------------------------------------- P4
def p4_contradictions(claims):
    """Group claims by (entity, attribute); differing values are DISSENT,
    recorded with both sources — never averaged away."""
    groups = {}
    for c in claims:
        if not (c.entity and c.attribute and c.value):
            continue
        key = (normalize(c.entity), normalize(c.attribute))
        groups.setdefault(key, []).append(c)
    dissent = []
    for (ent, attr), group in groups.items():
        by_value = {}
        for c in group:
            by_value.setdefault(normalize(c.value), []).append(c)
        if len(by_value) > 1:
            dissent.append({
                "entity": group[0].entity, "attribute": group[0].attribute,
                "positions": [
                    {"value": v[0].value,
                     "sources": [c.url for c in v],
                     "said_by": [c.source_name for c in v]}
                    for v in by_value.values()],
            })
    return dissent


# ------------------------------------------------------------------- P5
class SourcePrior:
    """Learned per-domain quality prior. Seeded with the §2 ordering
    (primary press/archives/APIs > wikis > AI aggregators). Persisted to JSON
    with an atomic write (tmp then rename — the AUTOSAVE law)."""

    def __init__(self, path=None, seed=None):
        self.path = path
        self.weights = dict(seed if seed is not None else SEED_DOMAINS)
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.weights.update(json.load(f)["weights"])

    def prior(self, url):
        d = _domain(url)
        for known, w in self.weights.items():
            if d == known or d.endswith("." + known):
                return w
        return DEFAULT_PRIOR

    def update(self, url, reward, lr=0.1):
        """Multiplicative-style nudge toward observed outcome, clamped."""
        d = _domain(url)
        old = self.prior(url)
        new = min(1.0, max(0.05, old + lr * (reward - old)))
        for known in list(self.weights):
            if d == known or d.endswith("." + known):
                self.weights[known] = new
                break
        else:
            self.weights[d] = new
        return new

    def save(self, path=None):
        path = path or self.path
        if not path:
            raise ValueError("no path")
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                                   suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"weights": self.weights}, f, ensure_ascii=False,
                      indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def p5_source_prior(claim, prior=None):
    prior = prior or SourcePrior()
    w = prior.prior(claim.url)
    ok = w >= TIER_AGGREGATOR  # everything passes; the WEIGHT carries it
    return GateResult("P5", ok, "source prior %.2f for %s"
                      % (w, _domain(claim.url))), w


# ------------------------------------------------------------------- verdict
def verify_claim(claim, page_text, prior=None):
    """P1 -> P2 -> P3-page in order; P5 attaches the weight. First failure stops.
    P3's full provenance chain (P3-chain) is recorded as a BONUS on the verdict
    (SUPERVISOR LAW 2026-09-25 18:37), never as a gate."""
    gates = []
    for gate in (p1_verbatim, p2_specificity):
        g = gate(claim, page_text)
        gates.append(g)
        if not g.ok:
            g5, w = p5_source_prior(claim, prior)
            gates.append(g5)
            return Verdict(claim, False, gates, w)
    g3p = page_names_source(page_text)
    gates.append(g3p)
    g5, w = p5_source_prior(claim, prior)
    gates.append(g5)
    v = Verdict(claim, g3p.ok, gates, w)
    bonus = p3_provenance(claim)
    bonus.reason += " (bonus, not a gate)"
    v.bonus.append(bonus)
    return v


def verify_journal(journal_path, page_texts, prior=None):
    """Apply the gates to every claim in a dig.py run journal.
    `page_texts` maps url -> fetched text (the saved pages). Claims whose
    claim structure (entity/attribute) is unknown are P2-skipped but still
    P1-checked against their own text."""
    from .journal import claims_from_journal
    out = []
    for claim in claims_from_journal(journal_path):
        text = page_texts.get(claim.url, "")
        out.append(verify_claim(claim, text, prior))
    return out
