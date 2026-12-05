# -*- coding: utf-8 -*-
"""sugya.py -- every claim MIKO holds on a question goes through a sugya (05.12.2026).

Vanilla: grouping, set logic, one multiplication (the correction for many tests), string formatting. Novel: nothing.
Iddo 05.12.2026 08:47: "גמרה באמצעות קוד" + "גמרא זה תלמוד".

Pure functions: facts in, lines out. No network, no model. Every rule is plain Python:
  מימרא      one side = one independent party (a group of authors, a named owner, or a page speaking for itself)
             saying one direction; its strongest sentence is the מימרא
  קושיא      from the design (nothing measured, no control), from the causal list (the key control of this kind of
             experiment is missing), from the numbers (a check by code that does not fit; many tests in one paper),
             from the knowledge base (one group only, a counter-source, a retraction, the claimant's own data)
  תירוץ      only what the sources themselves give: a sentence that names the missing control; the smallest p that
             survives the correction for the number of tests
  קל וחומר   a stronger design found the opposite
  בנין אב    an ordinary cause one source names for this kind of result is asked of every claim of that kind
  כלל ופרט   a general claim holds only for what was actually measured
  verdict    מסקנא (stands), תיובתא (overturned), תיקו (open) -- and two measured sides that clash stay a מחלוקת
             with both names; they are never merged into one line.

Rollback: delete this file, or MIKO_SUGYA=0 (finding.py then prints the plain MEASURED / SAID lists).
"""
import re

import evidence as EV
import kb as KBM

R = EV.RANK
MAX_CLAIMS, MAX_QUOTES, QUOTE_CHARS = 8, 3, 240
# the one control without which an experiment of that kind says nothing about the claim itself
KEY_CONTROLS = {
    "same-volume control of another shape": ("no control of another shape with the same volume: the result may "
                                             "belong to any enclosure, not to this shape"),
    "placebo / sham control": "no placebo or sham: expectation alone may give this result",
    "blank / empty control run": "no blank run without the object: the instrument alone may show it",
}
_ANY_CONTROL = ("control group", "a control point away from the object", "placebo / sham control",
                "blank / empty control run", "same-volume control of another shape")
_P_ANY = re.compile(r"(?<![A-Za-z])[pP]\s*(?:-?\s*values?)?\s*(?:of\s*)?(?:<=|>=|=<|<|>|=|≤|≥)\s*"
                    r"(\d*\.?\d+(?:[eE]-?\d+)?)")
# an ordinary cause a source gives for a result ("... is explained by dehydration")
_CAUSE_RE = re.compile(
    r"\b(?:due to|explained by|caused by|attributed to|attributable to|because of|accounted for by|"
    r"resulted from|nothing more than)\b[^.;]{0,80}?"
    r"\b(dehydrat\w*|evaporat\w*|dry(?:ing)? (?:air|climate)|humidit\w*|air ?flow|air circulation|ventilat\w*|"
    r"temperature|oxidat\w*|rust\w*|corros\w*|placebo|expectation|suggestion|"
    r"confirmation bias|measurement error|experimenter bias)", re.I)
# which controls of the causal list rule such a cause out (chance is not here: the statistics answer chance)
_CAUSE_KIN = (
    ("dehydrat|evaporat|dry|humidit", ("humidity", "airflow", "humidity / airflow", "evaporation", "humidity / rust")),
    ("air|ventilat", ("airflow", "humidity / airflow")),
    ("temperature", ("temperature", "temperature drift")),
    ("oxidat|rust|corros", ("humidity / rust",)),
    ("placebo|expectation|suggestion|bias", ("placebo / sham control", "blinding (expectation)", "blind assessment",
                                             "blind analysis")),
    ("measurement error", ("instrument calibration / noise", "instrument calibration", "objective sharpness measure")),
)


def _surname(name):
    return ((name or "").replace(",", " ").split() or ["?"])[-1].lower()


def _order(fs, q_terms=(), term_in=None):
    """strongest first; among equals, the sentence that names more of the question's own words."""
    def hits(f):
        if term_in is None:
            return 0
        return sum(1 for t in q_terms if term_in(t, f.get("claim") or ""))
    return sorted(fs, key=lambda f: (-f.get("rank", 0), 0 if f.get("verified") else 1, -hits(f),
                                     0 if f.get("p") is not None else 1, 0 if f.get("n") else 1,
                                     f.get("t") or "", f.get("claim") or ""))


def _short(text, n=QUOTE_CHARS):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def p_list(text):
    """every p-value written in the text, as numbers (powers of ten read as numbers)."""
    out = []
    for m in _P_ANY.finditer(EV.plain_p(text or "")):
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        if 0.0 < v <= 1.0:
            out.append(v)
    return out


# ------------------------------------------------------------------ who says what
def voices(facts):
    """a paper speaks for itself; on a web page every named owner speaks for himself and the page for the rest."""
    d = {}
    for f in facts:
        if f.get("rank", 0) < R["anecdote"]:
            continue
        if f.get("kind") != "paper" and f.get("owner"):
            key = "owner:" + _surname(f["owner"])
        else:
            key = "src:" + (f.get("url") or "?")
        d.setdefault(key, []).append(f)
    return d


def _head(key, fs):
    """one voice -> its direction and what identifies the party behind it (None when it takes no side)."""
    pol, best = KBM.source_direction(fs)
    if not pol:
        return None
    paper = best.get("kind") == "paper"
    surn = set(_surname(a) for a in (best.get("authors") or [])) if paper else set()
    if key.startswith("owner:"):
        surn = {key[6:]}
    return {"key": key, "pol": pol, "paper": paper, "surn": surn - {"?"},
            "insts": set(x.lower() for x in (best.get("insts") or [])) if paper else set(),
            "page": None if paper else best.get("url"), "facts": fs}


def _same_party(a, b):
    if a["key"] == b["key"] or (a["surn"] & b["surn"]) or (a["insts"] & b["insts"]):
        return True
    # two voices of ONE web page that pull the same way: nothing shows they are two separate tests
    return bool(a["page"] and a["page"] == b["page"] and a["pol"] == b["pol"])


def _parties(heads):
    out = []
    for h in heads:
        hit = [g for g in out if any(_same_party(h, x) for x in g)]
        merged = [h]
        for g in hit:
            merged += g
            out.remove(g)
        out.append(merged)
    return out


def _mode(values):
    best, n = None, 0
    for v in values:
        if v and values.count(v) > n:
            best, n = v, values.count(v)
    return best


def _who(side):
    b, n = side["best"], side["n_sources"]
    if side["paper"]:
        au = b.get("authors") or []
        name = (au[0] + (" et al." if len(au) > 1 else "")) if au else (b.get("title") or "?")[:50]
        ys = sorted(set(f.get("year") for f in side["say"] if f.get("year")))
        when = (" %s" % ys[0] if len(ys) == 1 else " %s-%s" % (ys[0], ys[-1])) if ys else ""
        return "%s%s%s" % (name, when, " (%d sources)" % n if n > 1 else "")
    if b.get("owner") and any(h["key"].startswith("owner:") for h in side["heads"]):
        return "%s (as told by: %s)" % (b["owner"], (b.get("title") or "?")[:40])
    return "%s (nobody is named)" % (b.get("title") or b.get("url") or "?")[:50]


def sides(facts, q_terms=(), term_in=None):
    """facts -> the sides: one independent party saying one direction, strongest first."""
    heads = [h for h in (_head(k, fs) for k, fs in sorted(voices(facts).items())) if h]
    out = []
    for gi, party in enumerate(_parties(heads)):
        for pol in ("for", "against"):
            hs = [h for h in party if h["pol"] == pol]
            if not hs:
                continue
            every = [f for h in hs for f in h["facts"]]
            say = _order([f for f in every if f.get("polarity") == pol], q_terms, term_in)
            if not say:
                continue
            best = say[0]
            outcome = _mode([f.get("outcome") for f in say])
            # the controls are read from the sentences about THIS kind of outcome (a stray sentence filed under
            # another kind brings another checklist with it)
            measured = [f for f in every if f.get("rank", 0) >= R["uncontrolled"]
                        and (f.get("outcome") or outcome) == outcome]
            named = set(x for f in measured for x in (f.get("conf_named") or []))
            missing = []
            for f in measured:
                for x in f.get("conf_missing") or []:
                    if x not in named and x not in missing:
                        missing.append(x)
            side = {"party": gi, "pol": pol, "heads": hs, "best": best, "say": say, "all": every,
                    "rank": best.get("rank", 0), "grade": best.get("grade"), "outcome": outcome,
                    "paper": any(h["paper"] for h in hs),
                    "primary": any(h["paper"] or h["key"].startswith("owner:") for h in hs),
                    "n_sources": len(set(f.get("url") for f in say)), "named": named, "missing": missing}
            side["who"] = _who(side)
            out.append(side)
    out.sort(key=lambda s: (-s["rank"], -len(s["say"]), s["who"]))
    for i, s in enumerate(out):
        s["id"] = "S%d" % (i + 1)
    return out


def _meet(a, b):
    """two sides talk about the same thing: the same kind of outcome, or one of them names none."""
    return not (a["outcome"] and b["outcome"] and a["outcome"] != b["outcome"])


def _agree(a, b):
    """one side may SUPPORT the other only when both speak of the same kind of thing (or both of none): a
    result that names no kind is no second voice for a claim on growth. An objection may still come from a
    side that names none (_meet): the burden is on the claim."""
    return (a["outcome"] or None) == (b["outcome"] or None)


# ------------------------------------------------------------------ objections and answers
def _quote_naming(side, name):
    """a sentence of this side's own sources that names the control `name` (the answer the sources give)."""
    rxs = [rx for nm, rx in EV._CONF_RES.get(side["outcome"] or "", ()) + EV._CONF_GENERIC if nm == name]
    for f in _order(side["all"]):
        if any(rx.search(f.get("claim") or "") for rx in rxs):
            return f
    return None


def _many_tests(side):
    """RULE many tests: a paper that prints several p-values is asked whether its best one survives the
    correction for their number (smallest p times the number of tests). -> objection or None."""
    worst = None
    for url in sorted(set(f.get("url") for f in side["say"])):
        ps = []
        for f in side["all"]:
            if f.get("url") == url and f.get("rank", 0) >= R["uncontrolled"]:
                ps += p_list(f.get("claim")) or ([f["p"]] if f.get("p") else [])
        ps = sorted(set(ps))
        if len(ps) < 3:
            continue
        adj = min(1.0, ps[0] * len(ps))
        if worst is None or adj > worst[0]:
            worst = (adj, ps[0], len(ps))
    if worst is None:
        return None
    adj, pmin, n = worst
    ob = {"k": "many tests", "strong": adj >= 0.05, "short": "many tests, none survives the correction",
          "need": "a result that survives the correction for many tests",
          "text": "%d p-values in one source of this side (many tests): is the best one more than luck?" % n}
    if adj < 0.05:
        ob["answer"] = "by code: the smallest, p = %.2g, times %d tests = %.2g: it survives the correction" % (pmin, n, adj)
    else:
        ob["text"] = ("%d p-values in one source and the smallest is p = %.2g: times %d tests = %.2g, "
                      "not significant after the correction" % (n, pmin, n, adj))
    return ob


def ordinary_causes(facts):
    """sentences in which a source gives an ordinary cause for a result -> [(fact, cause words)]."""
    out = []
    for f in facts:
        m = _CAUSE_RE.search(f.get("claim") or "")
        if m:
            out.append((f, m.group(1).lower()))
    return out


def _objections(side, every_side, causes, q_terms, term_in):
    obs, notes = [], []
    measured = side["rank"] >= R["uncontrolled"]
    best = side["best"]
    for f in side["say"]:
        if f.get("retracted"):
            obs.append({"k": "retracted", "strong": True, "final": True, "text": "retracted by the journal",
                        "short": "retracted"})
            break
    if side["rank"] == R["anecdote"]:
        obs.append({"k": "not measured", "strong": True, "short": "not measured",
                    "text": "said, not measured: no test and no number in the sentence"})
    if side["rank"] == R["uncontrolled"]:
        ob = {"k": "no control", "strong": True, "short": "no control", "need": "a control measured beside it",
              "text": "no control: nothing was measured beside it under the same conditions"}
        if side["named"] & set(_ANY_CONTROL):
            name = sorted(side["named"] & set(_ANY_CONTROL))[0]
            q = _quote_naming(side, name)
            ob["answer"] = ("its source names one (%s)%s" % (name, ": “%s”" % _short(q["claim"], 160) if q else ""))
        obs.append(ob)
    if measured and side["pol"] == "for":
        table = [nm for nm, _ in EV._CONF_RES.get(side["outcome"] or "", ())]
        for name, text in KEY_CONTROLS.items():
            if name not in table:
                continue
            ob = {"k": name, "strong": True, "text": text, "short": "no " + name, "need": "a " + name}
            if name in side["named"]:
                q = _quote_naming(side, name)
                ob["answer"] = ("its source names one" + (": “%s”" % _short(q["claim"], 160) if q else ""))
            obs.append(ob)
    # the numbers: a check by code that does not fit
    for f in side["say"]:
        bad = [c for c in (f.get("checks") or []) if c.startswith("FAIL")]
        if bad:
            flips = "conclusion flips" in bad[0] and f is best
            obs.append({"k": "numbers", "strong": True, "final": flips, "need": "numbers that add up",
                        "short": "its own numbers overturn it" if flips else "the numbers do not add up",
                        "text": "the numbers do not add up (recomputed by code): " + bad[0][6:]})
            break
    if measured and side["pol"] == "for":
        mt = _many_tests(side)
        if mt:
            obs.append(mt)
    # the knowledge base: who else measured it, and who measured the opposite
    if measured:
        same = [t for t in every_side if t is not side and t["pol"] == side["pol"] and t["party"] != side["party"]
                and t["rank"] >= R["uncontrolled"] and _agree(side, t)]
        if same:
            notes.append("תניא נמי הכי: " + "; ".join("%s %s [%s]" % (t["id"], t["who"], t["grade"]) for t in same[:3]))
        else:
            n = side["n_sources"]
            obs.append({"k": "one group", "strong": True, "short": "one group only",
                        "need": "the same result from an independent group",
                        "text": ("one group only: %d sources, all from the same people; nobody outside measured it" % n)
                        if n > 1 else "one source only: nobody else measured it"})
    for t in every_side:
        if t is side or t["pol"] == side["pol"] or t["party"] == side["party"] or not _meet(side, t):
            continue
        if t["rank"] >= R["uncontrolled"]:
            stronger = t["rank"] > side["rank"]
            # overturned only when a NAMED party measured it with a control and this side has no control at all
            final = stronger and t["primary"] and t["rank"] >= R["controlled"] and side["rank"] < R["controlled"]
            obs.append({"k": "counter-source", "strong": t["rank"] >= side["rank"], "final": final,
                        "rule": "קל וחומר" if stronger else None,
                        "short": ("a named party measured the opposite with a control (%s)" if final
                                  else "%s measured the opposite") % t["id"],
                        "text": "%s %s measured the opposite [%s]: “%s”"
                                % (t["id"], t["who"], t["grade"], _short(t["best"].get("claim"), 160))})
        elif side["rank"] == R["anecdote"]:
            obs.append({"k": "counter-say", "strong": False, "text": "%s %s says the opposite" % (t["id"], t["who"])})
    # an ordinary cause somebody else gives for this kind of result
    if measured and side["pol"] == "for":
        mine = set(id(f) for f in side["all"])
        for f, cause in causes:
            if id(f) in mine or not side["outcome"] or (f.get("outcome") or side["outcome"]) != side["outcome"]:
                continue
            covered = [nm for pat, names in _CAUSE_KIN if re.search(pat, cause) for nm in names]
            ob = {"k": "ordinary cause", "strong": True, "rule": "בנין אב",
                  "short": "an ordinary cause is not ruled out (%s)" % cause,
                  "need": "ruling out the ordinary cause (%s)" % cause,
                  "text": "a source gives an ordinary cause for this kind of result (%s): “%s”"
                          % (cause, _short(f.get("claim"), 160))}
            hit = [nm for nm in covered if nm in side["named"]]
            if hit:
                ob["answer"] = "its source names %s" % hit[0]
            obs.append(ob)
            break
    weak = []
    for why in KBM.rule_conflict(best, q_terms, term_in):
        weak.append("נוגע בדבר: " + why)
    if measured and side["pol"] == "for":
        rest = [x for x in side["missing"] if x not in KEY_CONTROLS]
        if rest:
            weak.append("not named: " + ", ".join(rest[:6]))
        ns = [f.get("n") for f in side["say"] if f.get("n")]
        if not ns:
            weak.append("the number of samples is not given in what was read")
        elif max(ns) < 10:
            weak.append("small sample (n=%d)" % max(ns))
    if any("not peer reviewed" in (f.get("tags") or []) for f in side["say"][:3]):
        weak.append("not peer reviewed")
    if side["rank"] == R["anecdote"] and best.get("hearsay"):
        weak.append("nobody is named")
    if not side["primary"] and measured:
        weak.append("secondhand: the page does not name who ran the test")
    return obs, weak, notes


def _verdict(side):
    obs = side["objections"]
    final = [o for o in obs if o.get("final") and not o.get("answer")]
    if final:
        return "תיובתא", final[0].get("short") or final[0]["k"]
    open_ = [o for o in obs if o["strong"] and not o.get("answer")]
    if open_:
        return "תיקו", "open: " + "; ".join(o.get("short") or o["k"] for o in open_[:5])
    if side["rank"] >= R["controlled"]:
        what = " on %s" % side["outcome"] if side["outcome"] else ""
        return "מסקנא", ("an effect%s stands" if side["pol"] == "for" else "no effect%s stands") % what
    return "תיקו", "nothing measured decides it"


def build(facts, q_terms=(), term_in=None, question=""):
    """facts (knowledge-base rows on one question) -> {"sides", "machloket", "apart", "closing", "more"}."""
    ss = sides(facts, q_terms, term_in)
    causes = ordinary_causes(facts)
    q_kinds = EV.outcomes_of(question or " ".join(q_terms or ()))
    for s in ss:
        s["objections"], s["weak"], s["notes"] = _objections(s, ss, causes, q_terms, term_in)
        s["scope"] = ""
        if s["pol"] == "for" and s["rank"] >= R["uncontrolled"]:
            got = [f.get("outcome") for f in s["say"] if f.get("outcome") and f.get("rank", 0) >= R["uncontrolled"]]
            kinds = sorted(k for k in set(got) if got.count(k) * 4 >= len(got))     # a quarter of its sentences
            asked = [k for k in q_kinds if k not in kinds]
            if kinds and q_kinds and len(asked) == len(q_kinds):
                s["scope"] = ("measured on %s only; the question asks about %s: nothing here measures that"
                              % (", ".join(kinds), ", ".join(q_kinds)))
            elif kinds and not q_kinds:
                s["scope"] = "the claim is general; what was measured is %s only" % ", ".join(kinds)
            elif kinds and asked:
                s["scope"] = "measured on %s; not on %s" % (", ".join(kinds), ", ".join(asked))
        s["verdict"], s["why"] = _verdict(s)
    machloket, apart = [], []
    for a in ss:
        for b in ss:
            if a["pol"] != "for" or b["pol"] != "against" or a["party"] == b["party"]:
                continue
            if min(a["rank"], b["rank"]) < R["uncontrolled"]:
                continue
            if not _meet(a, b):
                apart.append((a, b))
            elif "תיובתא" not in (a["verdict"], b["verdict"]):
                machloket.append((a, b))
    closing = ""
    fors = [s for s in ss if s["pol"] == "for"]
    if fors and not any(s["verdict"] == "מסקנא" for s in fors):
        need = []
        for s in fors:
            for o in s["objections"]:
                if o["strong"] and not o.get("answer") and o.get("need") and o["need"] not in need:
                    need.append(o["need"])
        closing = ("המוציא מחברו עליו הראיה: no claim of an effect stands here yet"
                   + ("; what is missing: " + "; ".join(need[:5]) if need else ""))
    return {"sides": ss[:MAX_CLAIMS], "machloket": machloket[:3], "apart": apart[:3], "closing": closing,
            "more": max(0, len(ss) - MAX_CLAIMS)}


# ------------------------------------------------------------------ the page
def render(sugya, new_ids=(), tag_of=None):
    """-> lines. One block per claim: who, grade, the sentences, objections with their answers, the verdict."""
    new_ids = set(new_ids or ())
    tag_of = tag_of or (lambda f: EV.tag(f, None))
    pol_txt = {"for": "says there is an effect", "against": "says there is none"}
    lines = ["SUGYA (every claim, who says it, what is asked against it, what stands)"]
    for s in sugya["sides"]:
        lines.append("%s מימרא: %s [%s | %s%s]" % (s["id"], s["who"], s["grade"], pol_txt[s["pol"]],
                                                    " | on %s" % s["outcome"] if s["outcome"] else ""))
        for i, f in enumerate(s["say"][:MAX_QUOTES]):
            claim = f.get("claim") or ""
            lines.append("   - %s %s [%s]%s" % (claim if i == 0 else _short(claim), tag_of(f), f.get("url") or "?",
                                                " (new this run)" if f.get("id") in new_ids else ""))
        if len(s["say"]) > MAX_QUOTES:
            lines.append("     (+%d more sentence(s) of this side in the knowledge base)" % (len(s["say"]) - MAX_QUOTES))
        for o in sorted(s["objections"], key=lambda o: (0 if o["strong"] and not o.get("answer") else
                                                         1 if o["strong"] else 2)):
            lines.append("   קושיא%s: %s" % (" (%s)" % o["rule"] if o.get("rule") else "", o["text"]))
            if o.get("answer"):
                lines.append("     תירוץ: " + o["answer"])
        if s["weak"]:
            lines.append("   קושיות קלות: " + "; ".join(s["weak"]))
        for n in s["notes"]:
            lines.append("   " + n)
        if s["scope"]:
            lines.append("   כלל ופרט: " + s["scope"])
        lines.append("   => %s (%s)" % (s["verdict"], s["why"]))
    for a, b in sugya["machloket"]:
        lines.append("מחלוקת: %s %s [%s] says there is an effect; %s %s [%s] says there is none. Not settled."
                     % (a["id"], a["who"], a["grade"], b["id"], b["who"], b["grade"]))
    for a, b in sugya["apart"]:
        lines.append("לא קשיא: %s measured %s, %s measured %s: they do not meet"
                     % (a["id"], a["outcome"], b["id"], b["outcome"]))
    if sugya["more"]:
        lines.append("(+%d more claim(s) in the knowledge base)" % sugya["more"])
    if sugya["closing"]:
        lines.append(sugya["closing"])
    return lines
