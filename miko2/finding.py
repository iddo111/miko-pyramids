# -*- coding: utf-8 -*-
"""finding.py -- how MIKO writes a finding once her sentences carry evidence grades (05.12.2026).

Vanilla: sorting and string formatting. Novel: nothing. Pure functions: facts in, text out, no network, no model.

The answer is still only the pages' own sentences (never a model's prose). What changes: every line says how
strong the experiment behind it is, who ran it, whether its numbers add up, and what the knowledge base holds
against it. With sugya.py present (and MIKO_SUGYA != 0) every claim is laid out as a sugya.
Rollback: delete this file (door_search falls back to the old synthesize()).
"""
import os

import evidence as EV
import kb as KBM

try:
    import sugya as SG
except Exception:                                       # the layer is optional
    SG = None

R = EV.RANK
MAX_MEASURED, MAX_SAID, MAX_PER_SOURCE = 14, 6, 3
MAX_NO_SIDE, MAX_COMPUTED = 6, 5      # lines of the two short lists under the sugya


def meta_of(f):
    return {"authors": f.get("authors") or [], "year": f.get("year"), "institutions": f.get("insts") or [],
            "funders": f.get("funders") or []}


def tag_of(f, q_terms=(), term_in=None):
    """the grade tag of one fact, with the owner and any conflict of interest."""
    t = EV.tag(f, meta_of(f), verified=None if f.get("verified") else False)
    extra = []
    if f.get("owner") and not f.get("authors"):
        extra.append("says: " + f["owner"])
    elif f.get("hearsay"):
        extra.append("nobody is named")
    extra += KBM.rule_conflict(f, q_terms, term_in)
    if extra:
        t = t[:-1] + " | " + " | ".join(extra) + "]"
    return t


def _order(facts):
    return sorted(facts, key=lambda f: (-f.get("rank", 0), 0 if f.get("verified") else 1,
                                        0 if f.get("p") is not None else 1, 0 if f.get("n") else 1, f.get("t") or ""))


def board(facts, q_terms=(), term_in=None):
    """the summary lines: how much was measured, by how many independent groups, belief, replication, clashes."""
    measured = [f for f in facts if f.get("rank", 0) >= R["uncontrolled"]]
    said = [f for f in facts if f.get("rank", 0) == R["anecdote"]]
    lines = ["EVIDENCE BOARD (grade = how strong the experiment behind a sentence is: "
             "anecdote < uncontrolled < controlled < blinded < replicated)"]
    if not measured and not said:
        lines.append("- nothing measured and no claim found in what I read: only background sentences.")
        return lines, {}
    srcs = KBM.by_source(measured)
    best_per_source = [max(fs, key=lambda f: f["rank"]) for fs in srcs.values()]
    n_for = sum(1 for f in measured if f.get("polarity") == "for")
    n_against = sum(1 for f in measured if f.get("polarity") == "against")
    top = max((f["rank"] for f in measured), default=0)
    lines.append("- measured: %d sentence(s) from %d source(s), %d independent group(s): %d for, %d against, "
                 "%d with no direction; strongest grade: %s"
                 % (len(measured), len(srcs), len(KBM.groups(best_per_source)), n_for, n_against,
                    len(measured) - n_for - n_against, EV.GRADES[top] if measured else "none"))
    lines.append("- said, not measured: %d sentence(s)" % len(said))
    # one belief per KIND of thing measured: a blade that stayed sharp says nothing about a plant that grew
    by_out = {}
    for s in KBM.studies_for_belief(facts, q_terms, term_in):
        by_out.setdefault(s.get("outcome") or "", []).append(s)
    b = {}
    if not by_out:
        lines.append("- " + EV.belief_line(None))
    for oc in sorted(by_out, key=lambda k: (-len(by_out[k]), k)):
        one = EV.belief(by_out[oc])
        if one["n_for"] or one["n_against"]:
            b[oc or "unspecified"] = one["posterior"]
        lines.append("- " + EV.belief_line(one, oc))
    for pol in ("for", "against"):                      # per KIND of thing measured, as the beliefs are
        reps = KBM.rule_replication(facts, pol, by_outcome=True)
        for oc in sorted(reps, key=lambda k: (-reps[k]["groups"], -reps[k]["sources"], k)):
            rep, tag = reps[oc], pol + (", on " + oc if oc else "")
            if rep["groups"] >= 2:
                lines.append("- replication (%s): %d independent groups measured it: %s"
                             % (tag, rep["groups"], "; ".join(rep["who"][:4])))
            elif rep["sources"] >= 2:
                lines.append("- replication (%s): %d sources but ONE group (%s): not replicated outside the group"
                             % (tag, rep["sources"], rep["who"][0]))
            else:
                lines.append("- replication (%s): one source only (%s): not replicated" % (tag, rep["who"][0]))
    said_twice = set()
    for a, c in KBM.rule_contradictions(facts, R["uncontrolled"]):         # two MEASURED results that clash
        same = a.get("outcome") and a.get("outcome") == c.get("outcome")
        line = ("- contradiction%s: %s [%s, for] against %s [%s, against]"
                % (" on " + a["outcome"] if same else "", _who(a), a["grade"], _who(c), c["grade"]))
        key = (_who(a).split(" (")[0], _who(c).split(" (")[0])              # one line per pair of GROUPS
        if key not in said_twice and len(said_twice) < 3:
            said_twice.add(key)
            lines.append(line)
    return lines, b


def _who(f):
    """the short name of a fact's source: first author and year, or the claim's owner, or the page title."""
    if f.get("authors"):
        return "%s%s" % (f["authors"][0], " (%s)" % f["year"] if f.get("year") else "")
    return f.get("owner") or (f.get("title") or "?")[:40]


def _fact_lines(f, new_ids, q_terms, term_in):
    out = ["- %s %s [%s]%s" % (f["claim"], tag_of(f, q_terms, term_in), f.get("url") or "?",
                               " (new this run)" if f.get("id") in new_ids else "")]
    cl = EV.causal_line(f)
    if cl:
        out.append("    " + cl)
    for note in (f.get("checks") or [])[:2]:
        out.append("    numbers: " + note)
    return out


def _few(facts, cap, new_ids, q_terms, term_in, per_source=2):
    """a short list: the sentences that carry most of the question's own words first (the paper the question
    names comes before a neighbour's), at most per_source of one source, cap lines in all."""
    def near(f):
        text = " ".join([f.get("claim") or "", f.get("title") or "", " ".join(f.get("authors") or []),
                         str(f.get("year") or "")])
        return sum(1 for t in (q_terms or ()) if term_in and term_in(t, text))
    out, per = [], {}
    for f in sorted(_order(facts), key=lambda f: -near(f)):          # the sort is stable: _order breaks ties
        if per.get(f.get("url"), 0) >= per_source or len(out) >= cap:
            continue
        per[f.get("url")] = per.get(f.get("url"), 0) + 1
        out.append(_fact_lines(f, new_ids, q_terms, term_in)[0])
    if len(facts) > len(out):
        out.append("  (+%d more in the knowledge base)" % (len(facts) - len(out)))
    return out


def render(question, facts, new_ids=(), q_terms=(), term_in=None, legacy_body="", kb_line=""):
    """the finding text. facts: every kept sentence on this question (this run + what the knowledge base
    already held); legacy_body: the old 'Verified / not yet verified' text for the sentences with no evidence."""
    new_ids = set(new_ids or ())
    lines, b = board(facts, q_terms, term_in)
    measured = _order([f for f in facts if f.get("rank", 0) >= R["uncontrolled"]])
    said = _order([f for f in facts if f.get("rank", 0) == R["anecdote"]])
    use_sugya = SG is not None and os.environ.get("MIKO_SUGYA", "1") != "0"
    if use_sugya and (measured or said):
        lines += [""] + SG.render(SG.build(facts, q_terms, term_in, question=question), new_ids,
                                    tag_of=lambda f: tag_of(f, q_terms, term_in))
        # the sugya lays out who says FOR and who AGAINST; a measured line that takes no side had no place in
        # it and was not printed at all (05.12.2026: the paper a question named was missing from its finding)
        no_side = [f for f in measured if f.get("polarity") not in ("for", "against")]
        if no_side:
            lines += ["", "MEASURED, TAKES NO SIDE (a result or a number that says neither for nor against):"]
            lines += _few(no_side, MAX_NO_SIDE, new_ids, q_terms, term_in)
    else:
        if measured:
            # source by source (strongest source first), a few sentences of each: one group with thirty
            # sentences must not fill the page and hide the other groups
            lines += ["", "MEASURED (strongest source first; up to %d sentences of each source):" % MAX_PER_SOURCE]
            shown = left = 0
            for url, fs in sorted(KBM.by_source(measured).items(),
                                  key=lambda kv: (-max(f["rank"] for f in kv[1]), -len(kv[1]), kv[0])):
                fs = _order(fs)
                if shown >= MAX_MEASURED:
                    left += len(fs)
                    continue
                for i, f in enumerate(fs[:MAX_PER_SOURCE]):
                    one = _fact_lines(f, new_ids, q_terms, term_in)
                    lines += one if i == 0 else [l for l in one if not l.startswith("    confounders")]
                    shown += 1
                left += max(0, len(fs) - MAX_PER_SOURCE)
            if left:
                lines.append("  (+%d more measured sentence(s) in the knowledge base)" % left)
        if said:
            lines += ["", "SAID, NOT MEASURED:"]
            for f in said[:MAX_SAID]:
                lines += _fact_lines(f, new_ids, q_terms, term_in)
            if len(said) > MAX_SAID:
                lines.append("  (+%d more in the knowledge base)" % (len(said) - MAX_SAID))
    computed = [f for f in facts if f.get("rank", 0) == R["theory"]]
    if computed:
        lines += ["", "COMPUTED OR PROPOSED, NOT MEASURED (a model, a simulation, a plan, a theory):"]
        lines += _few(computed, MAX_COMPUTED, new_ids, q_terms, term_in)
    if legacy_body:
        lines += ["", "BACKGROUND (true to the page; no experiment in the sentence):", legacy_body]
    if kb_line:
        lines += ["", kb_line]
    return "\n".join(lines), b
