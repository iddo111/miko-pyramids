# -*- coding: utf-8 -*-
"""The Claim — what the logic layer judges. stdlib only.

A claim is never just a string. It carries the entity it is about, the
attribute asserted of it, who says so (provenance), and the exact span of
page text offered as support. The gates P1-P5 in gates.py consume this.
"""
from dataclasses import dataclass, field, asdict


@dataclass
class Claim:
    text: str                 # the assertion, as extracted
    entity: str = ""          # who/what it is about ("Astral Projection")
    attribute: str = ""       # what is asserted ("created nitzhonot")
    value: str = ""           # optional specific value (a date, a name)
    url: str = ""             # page it was extracted from
    source_name: str = ""     # WHO says it (named person/publication/API)
    span: str = ""            # exact quote offered as support (P1)
    first_hand: bool = None   # True = primary, False = repost/aggregate
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        known = {f for f in Claim.__dataclass_fields__}
        return Claim(**{k: v for k, v in d.items() if k in known})


@dataclass
class GateResult:
    gate: str                 # "P1".."P5"
    ok: bool
    reason: str = ""

    def __bool__(self):
        return self.ok


@dataclass
class Verdict:
    claim: Claim
    accepted: bool
    gates: list = field(default_factory=list)   # GateResult list, in order
    weight: float = 1.0                          # P5 source-quality prior
    bonus: list = field(default_factory=list)    # non-gating results (P3-chain)

    @property
    def rejections(self):
        return [g for g in self.gates if not g.ok]

    def summary(self):
        if self.accepted:
            return "ACCEPT w=%.2f" % self.weight
        return "REJECT (%s)" % "; ".join(
            "%s: %s" % (g.gate, g.reason) for g in self.rejections)
