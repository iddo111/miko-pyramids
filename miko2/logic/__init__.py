# -*- coding: utf-8 -*-
"""miko2.logic — the hard-rule logic layer (spec §2, P1-P5) + Gemara school."""
from .claims import Claim, GateResult, Verdict
from .gates import (p1_verbatim, p2_specificity, p3_provenance,
                    page_names_source,
                    p4_contradictions, p5_source_prior, verify_claim,
                    verify_journal, extract_provenance, SourcePrior,
                    HYPERNYMS, SEED_DOMAINS)
from .normalize import normalize, normalize_punct_light, contains_span

__all__ = [
    "Claim", "GateResult", "Verdict",
    "p1_verbatim", "p2_specificity", "p3_provenance", "page_names_source",
    "p4_contradictions",
    "p5_source_prior", "verify_claim", "verify_journal",
    "extract_provenance", "SourcePrior", "HYPERNYMS", "SEED_DOMAINS",
    "normalize", "normalize_punct_light", "contains_span",
]
