# -*- coding: utf-8 -*-
"""kb.py -- MIKO's knowledge base: facts she keeps between runs, and logic rules over them (05.12.2026).

Iddo 05.12.2026 08:33: "ויש דאטאבייס, יש AI שעובד על... כמו מין דאטאבייס או לוגיקה".

Vanilla: an append-only text file of facts, loaded into an in-memory SQLite table; rules are plain Python
         over SQL rows (symbolic AI, no model).
Novel:   nothing here. What is new for MIKO: she REMEMBERS across runs who measured what with what result,
         and the rules change what she does next (which page she skips, what she asks for, what she believes).

A fact is one kept sentence with its triple:  owner --relation--> outcome = result
   owner     who measured / claimed it (the first author, or the person the sentence names)
   relation  measured (a number behind it) | reviewed (pooled trials) | claims (a say-so) | proposes | states
   outcome   what kind of thing (sharpness, preservation, growth ...), result: for / against / none
plus its evidence grade, n, p, the source and who ran / paid for it.

Files (text, so git merges them line by line):  <state>/kb/facts.jsonl   <state>/kb/visits.jsonl
Rules: contradiction, independent replication, conflict of interest, retraction, known dead road.
Honest limits: "same group" is decided by shared author names or institutions as the index spells them.

The file is never rewritten, but every kept sentence is READ AGAIN with today's rules when the base is opened
(_insert_fact, _settle_kinds): a sentence in a language she cannot grade or one that no longer carries anything
of a finding is left out, the direction is today's reading of the sentence's own words, and a paper's kind of
thing measured must be named by the paper's own kept words (or by another paper of the same people).
05.12.2026, from the first real findings: a Latin motto filed 'measured, against'; 'detected at the apex, not
detected at the control point' filed 'against'; a paper on building phases counted as a second group for
'plant growth'.
stdlib only (+ evidence.py for those readings). Rollback: delete this file and the state/kb folder.
"""
import hashlib
import json
import os
import re
import sqlite3
import time

try:
    import evidence as EV
except ImportError:                                     # the base still opens without the grader beside it
    EV = None

GRADES = ("background", "theory", "anecdote", "uncontrolled", "controlled", "blinded", "replicated")
RANK = {g: i for i, g in enumerate(GRADES)}
_FACT_COLS = ("id", "t", "qkey", "topic", "url", "title", "kind", "owner", "authors", "insts", "funders", "year",
              "wtype", "preprint", "retracted", "claim", "verified", "grade", "rank", "polarity", "outcome", "rel",
              "n", "p", "sig", "effect", "hearsay", "tags", "checks", "conf_named", "conf_missing")
_VISIT_COLS = ("t", "url", "qkey", "kind", "ok", "relevant", "n_claims", "n_verified", "n_evidence", "error", "gloss")
_JSON_COLS = ("authors", "insts", "funders", "tags", "checks", "conf_named", "conf_missing")
_COMPANY_RE = re.compile(r"\b(?:Inc|Ltd|LLC|GmbH|Corp|Corporation|Company|Pty)\b|\bCo\.|\bS\.A\.")


def state_dir():
    return os.path.join(os.path.expanduser(os.environ.get("MIKO_STATE_DIR", "~/miko-v4/state")), "kb")


def qkey(terms):
    """one question = its specific terms, sorted (so the same question asked twice has the same key)."""
    return " ".join(sorted(set(t for t in (terms or []) if t)))


def fact_id(url, claim):
    return hashlib.sha1(((url or "") + "|" + (claim or "")).encode("utf-8", "replace")).hexdigest()[:16]


def relation_of(grade, pooled=False):
    r = RANK.get(grade, 0)
    if pooled or grade == "replicated":
        return "reviewed"
    if r >= RANK["uncontrolled"]:
        return "measured"
    if grade == "anecdote":
        return "claims"
    if grade == "theory":
        return "proposes"
    return "states"


KNOWN_MIN = 3      # measured sentences on the subject that make their authors known experimenters on it


def _surnames(names):
    out = set()
    for nm in names or []:
        parts = [p for p in re.split(r"[\s,]+", (nm or "").strip()) if p]
        if parts:
            last = parts[-1].strip(".")
            if len(parts) > 1 and last.isupper() and len(last) <= 3:      # 'Takagi O' (Europe PMC): initials last
                last = parts[-2].strip(".")
            out.add(last.lower())
    return out


def _name_keys(names):
    """(surname, first initial) of each name, in any of the indexes' spellings: 'Osamu Takagi', 'O. Takagi',
    'Takagi O'. A surname alone is not a person (Bai, Wang, Li)."""
    out = set()
    for nm in names or []:
        parts = [x.strip(".") for x in re.split(r"[\s,]+", (nm or "").strip()) if x.strip(".")]
        if len(parts) < 2:
            continue
        if parts[-1].isupper() and len(parts[-1]) <= 3:
            out.add((parts[-2].lower(), parts[-1][0].lower()))
        else:
            out.add((parts[-1].lower(), parts[0][0].lower()))
    return out


class KB:
    def __init__(self, folder=None, now=None, memory_only=False):
        """memory_only: nothing is read from or written to disk (exams, a frozen run, the switch MIKO_KB=0)."""
        self.folder = None if memory_only else (folder or state_dir())
        self.now = now or time.time
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE facts (%s, PRIMARY KEY (id))" % ", ".join(_FACT_COLS))
        self.db.execute("CREATE TABLE visits (%s)" % ", ".join(_VISIT_COLS))
        self.db.execute("CREATE INDEX v_url ON visits (url)")
        self.db.execute("CREATE INDEX f_url ON facts (url)")
        self._new_facts, self._new_visits = [], []
        self.loaded = {"facts": 0, "visits": 0, "bad_lines": 0, "left_out": 0, "turned": 0, "kinds_dropped": 0,
                       "undirected": 0, "regraded": 0}
        self._load("facts.jsonl", lambda rec: self._insert_fact(rec, reread=True), "facts")
        self._load("visits.jsonl", self._insert_visit, "visits")
        self._settle_judged()
        self._settle_kinds()
        self._settle_directions()

    # ------------------------------------------------------------------ files
    def _load(self, name, insert, counter):
        if not self.folder:
            return
        p = os.path.join(self.folder, name)
        if not os.path.exists(p):
            return
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith(("<<<<<<<", "=======", ">>>>>>>")):
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    self.loaded["bad_lines"] += 1
                    continue
                if insert(rec):
                    self.loaded[counter] += 1

    def _insert_fact(self, f, reread=False):
        if not f.get("id"):
            f["id"] = fact_id(f.get("url"), f.get("claim"))
        f.setdefault("rank", RANK.get(f.get("grade"), 0))
        if reread and EV is not None and (f.get("rank") or 0) >= RANK["anecdote"]:
            claim = f.get("claim") or ""                # read again with today's rules (see the module's header)
            if not EV.readable(claim) or not EV.still_evidence(claim):
                self.loaded["left_out"] += 1
                return False
            now = EV.polarity_of(claim)
            if f.get("polarity") in ("for", "against") and now in ("for", "against") and now != f["polarity"]:
                f["polarity"] = now
                self.loaded["turned"] += 1
            why = EV.not_a_measurement(claim)
            if why and why != EV.OUTLINE_TAG and f["rank"] < RANK["uncontrolled"]:
                why = None                              # a say-so about a model or a plan stays a say-so
            if why == EV.OUTLINE_TAG and not EV.features(claim).get("theory"):
                self.loaded["left_out"] += 1            # "this book examines ...": nothing is found, nothing proposed
                return False
            if why:                                     # an outline, a model's numbers or a plan, kept as evidence
                f.update(grade="theory", rank=RANK["theory"], rel=relation_of("theory"), polarity=None,
                         tags=[x for x in (f.get("tags") or []) if x != why] + [why])
                self.loaded["regraded"] += 1
        row = [json.dumps(f.get(c) or [], ensure_ascii=False) if c in _JSON_COLS else f.get(c) for c in _FACT_COLS]
        try:
            self.db.execute("INSERT INTO facts VALUES (%s)" % ",".join("?" * len(_FACT_COLS)), row)
            return True
        except sqlite3.IntegrityError:
            return False                                # known already

    def _settle_judged(self):
        """the judge's LATEST word on a paper for a question wins: a paper once let in and later judged off that
        same question gives the question no facts (05.12.2026: a book on public bureaucracies, let in by the
        first judge, stood 'against, on preservation')."""
        off = self.db.execute(
            "SELECT url, qkey, MAX(t) AS t FROM visits WHERE kind = 'work' AND relevant = 0 GROUP BY url, qkey").fetchall()
        for r in off:
            later = self.db.execute("SELECT COUNT(*) FROM visits WHERE url = ? AND qkey = ? AND kind = 'work' "
                                    "AND ok = 1 AND relevant != 0 AND t > ?", (r["url"], r["qkey"], r["t"])).fetchone()[0]
            if not later:
                self.loaded["left_out"] += self.retract(r["url"], r["qkey"])

    def retract(self, url, key):
        """the judge now says this paper is off this question: its facts under the question are no longer used.
        (The visit line he writes is what makes it last: the facts file is never rewritten.) -> facts dropped."""
        return self.db.execute("DELETE FROM facts WHERE url = ? AND qkey = ? AND kind = 'paper'", (url, key or "")).rowcount

    def _settle_kinds(self):
        """a PAPER's kind of thing measured must be named by the paper's own kept words (its sentences, its
        title) or by another paper of the same people that names it. A kind taken from one stray word of an
        abstract is dropped: the paper then stands under no kind and is no second group for anybody's claim."""
        if EV is None:
            return
        src = {}
        for r in self.db.execute("SELECT * FROM facts WHERE kind = 'paper' AND outcome IS NOT NULL AND outcome != ''"):
            f = self._fact(r)
            src.setdefault((f["url"], f["outcome"]), []).append(f)
        named = {k: EV.names_kind(k[1], " ".join("%s %s" % (f.get("claim") or "", f.get("title") or "") for f in fs))
                 for k, fs in src.items()}
        for (url, kind), fs in src.items():
            if named[(url, kind)] or any(named[k2] and k2[1] == kind and k2[0] != url and same_group(fs[0], fs2[0])
                                         for k2, fs2 in src.items()):
                continue
            self.db.execute("UPDATE facts SET outcome = NULL WHERE url = ? AND outcome = ?", (url, kind))
            self.loaded["kinds_dropped"] += len(fs)

    def _settle_directions(self):
        """a measured sentence that stands under no kind keeps its direction only when its own words give one
        (the grader's rule EV.number_alone_has_a_side, applied to what was kept before the rule)."""
        if EV is None:
            return
        rows = self.db.execute("SELECT id, claim FROM facts WHERE rank >= ? AND polarity IN ('for', 'against') "
                               "AND (outcome IS NULL OR outcome = '')", (RANK["uncontrolled"],)).fetchall()
        for r in rows:
            if not EV.number_alone_has_a_side(r["claim"], EV.outcome_of(r["claim"])):
                self.db.execute("UPDATE facts SET polarity = NULL WHERE id = ?", (r["id"],))
                self.loaded["undirected"] += 1

    def _insert_visit(self, v):
        self.db.execute("INSERT INTO visits VALUES (%s)" % ",".join("?" * len(_VISIT_COLS)),
                        [v.get(c) for c in _VISIT_COLS])
        return True

    def save(self):
        """append what this run learned (text lines; nothing already written is ever changed)."""
        if not self.folder or not (self._new_facts or self._new_visits):
            n = len(self._new_facts)
            self._new_facts, self._new_visits = [], []
            return n if self.folder else 0
        os.makedirs(self.folder, exist_ok=True)
        for name, rows in (("facts.jsonl", self._new_facts), ("visits.jsonl", self._new_visits)):
            if rows:
                with open(os.path.join(self.folder, name), "a", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        n = len(self._new_facts)
        self._new_facts, self._new_visits = [], []
        return n

    # ------------------------------------------------------------------ writing
    def add_fact(self, f):
        """True when the fact is new to her."""
        f = dict(f)
        f["id"] = fact_id(f.get("url"), f.get("claim"))
        f.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.now())))
        f["rank"] = RANK.get(f.get("grade"), 0)
        f.setdefault("rel", relation_of(f.get("grade")))
        if self._insert_fact(dict(f)):
            self._new_facts.append({k: v for k, v in f.items() if v not in (None, [], "")})
            return True
        return False

    def add_visit(self, **v):
        v.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.now())))
        self._insert_visit(v)
        self._new_visits.append({k: x for k, x in v.items() if x not in (None, "")})

    # ------------------------------------------------------------------ reading
    @staticmethod
    def _fact(row):
        d = dict(row)
        for c in _JSON_COLS:
            try:
                d[c] = json.loads(d[c]) if d.get(c) else []
            except (TypeError, ValueError):
                d[c] = []
        if d.get("sig") is not None:                    # the table keeps 0 / 1: give back False / True
            d["sig"] = bool(d["sig"])                   # ("sig is False" was never true: 'p<0.18' for p = 0.18)
        return d

    def _since(self, days):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.now() - days * 86400.0))

    def count(self):
        return (self.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
                self.db.execute("SELECT COUNT(DISTINCT url) FROM facts").fetchone()[0])

    def facts_of(self, url):
        return [self._fact(r) for r in self.db.execute("SELECT * FROM facts WHERE url = ? ORDER BY rank DESC", (url,))]

    def facts_by_id(self, ids):
        """facts by their ids: a sentence first kept under ANOTHER question is still what this run read."""
        ids, out = list(dict.fromkeys(ids or ())), []
        for i in range(0, len(ids), 400):
            part = ids[i:i + 400]
            out += [self._fact(r) for r in self.db.execute(
                "SELECT * FROM facts WHERE id IN (%s) ORDER BY rank DESC, t DESC" % ",".join("?" * len(part)), part)]
        return out

    def facts_of_question(self, key):
        """every fact kept under this same question (this run's and earlier runs')."""
        if not key:
            return []
        return [self._fact(r) for r in self.db.execute("SELECT * FROM facts WHERE qkey = ? ORDER BY rank DESC, t DESC",
                                                       (key,))]

    def facts_about(self, terms, term_in, min_hits=2, limit=400):
        """facts whose sentence or source title carries at least min_hits of the question's specific terms.
        term_in(term, text) -> bool is the caller's own word matcher (one meaning of 'on topic' everywhere)."""
        terms = list(terms or [])
        need = min(min_hits, max(len(terms), 1))
        out = []
        for r in self.db.execute("SELECT * FROM facts ORDER BY rank DESC, t DESC"):
            blob = "%s %s" % (r["claim"] or "", r["title"] or "")
            if sum(1 for t in terms if term_in(t, blob)) >= need:
                out.append(self._fact(r))
                if len(out) >= limit:
                    break
        return out

    # ------------------------------------------------------------------ rules that change what she does
    def known_experimenter(self, work, head_terms, term_in, need=KNOWN_MIN):
        """RULE (חזקה): this paper, or papers that share an author with it (surname and first initial), already
        gave her `need` verified MEASURED sentences under a named kind of outcome, each one (or its title) naming
        the head of the question. Then the paper is on the question without asking the small model (05.12.2026:
        it said NO to four of five papers of one series of experiments and YES to the fifth). One or two such
        sentences are not enough: a stray sentence of a book on bureaucracies was once kept as a measurement.
        -> the strongest of those facts, or None."""
        mine, url = _name_keys(work.get("authors")), work.get("url")
        held = []
        for r in self.db.execute("SELECT * FROM facts WHERE kind = 'paper' AND verified = 1 AND rank >= ? AND "
                                 "outcome IS NOT NULL AND outcome != '' ORDER BY rank DESC, t DESC",
                                 (RANK["uncontrolled"],)):
            f = self._fact(r)
            if f["url"] != url and not (mine & _name_keys(f.get("authors"))):
                continue
            blob = "%s %s" % (f.get("claim") or "", f.get("title") or "")
            if any(term_in(t, blob) for t in head_terms or ()):
                held.append(f)
                if len(held) >= need:
                    return held[0]
        return None

    def known_dead(self, url, days=7.0, need=2):
        """RULE dead road: the fetch failed `need` times in the last `days` days and never worked -> do not try."""
        rows = self.db.execute("SELECT ok, error FROM visits WHERE url = ? AND t >= ? AND kind != 'work'",
                               (url, self._since(days))).fetchall()
        fails = [r for r in rows if not r["ok"]]
        if len(fails) >= need and len(fails) == len(rows):
            return "failed %d times in %g days (%s)" % (len(fails), days, (fails[-1]["error"] or "")[:60])
        return None

    def judged_off_topic(self, url, key, days=14.0):
        """RULE: a paper already judged off this question is not judged (or read) again."""
        r = self.db.execute("SELECT COUNT(*) FROM visits WHERE url = ? AND qkey = ? AND relevant = 0 AND t >= ?",
                            (url, key, self._since(days))).fetchone()
        return r[0] > 0

    def read_before(self, url, key, hours=20.0):
        """RULE no double work: this source was read for this same question in the last `hours` hours.
        Returns the visit row (dict) or None."""
        r = self.db.execute("SELECT * FROM visits WHERE url = ? AND qkey = ? AND ok = 1 AND relevant != 0 AND t >= ? "
                            "ORDER BY t DESC LIMIT 1", (url, key, self._since(hours / 24.0))).fetchone()
        return dict(r) if r else None

    def owners_for(self, facts, min_rank=RANK["anecdote"], limit=4):
        """the people behind the directional claims (for follow-up questions: who else tested what X claims?)."""
        seen, out = set(), []
        for f in facts:
            if f.get("rank", 0) < min_rank or f.get("polarity") not in ("for", "against"):
                continue
            names = ([f["owner"]] if f.get("owner") else []) + list(f.get("authors") or [])[:1]
            for nm in names:
                sn = ((nm or "").split() or [""])[-1]
                if len(sn) >= 4 and sn.lower() not in seen:
                    seen.add(sn.lower())
                    out.append(sn)
        return out[:limit]


# ---------------------------------------------------------------------- rules (plain Python over fact rows)
def same_group(a, b):
    """two facts come from the same people: the same source, a shared author, or a shared institution."""
    if a.get("url") and a.get("url") == b.get("url"):
        return True
    if _surnames(a.get("authors")) & _surnames(b.get("authors")):
        return True
    ia, ib = set(x.lower() for x in a.get("insts") or []), set(x.lower() for x in b.get("insts") or [])
    return bool(ia & ib)


def groups(facts):
    """facts -> independent groups (union of everything that shares a source, an author or an institution)."""
    out = []
    for f in facts:
        hit = [g for g in out if any(same_group(f, x) for x in g)]
        merged = [f]
        for g in hit:
            merged += g
            out.remove(g)
        out.append(merged)
    return out


def source_direction(facts):
    """the direction ONE source takes: at its best evidence grade, the side most of its sentences are on.
    Returns (polarity or None, best fact)."""
    dirs = [f for f in facts if f.get("polarity") in ("for", "against") and f.get("rank", 0) >= RANK["anecdote"]]
    if not dirs:
        return None, None
    top = max(f["rank"] for f in dirs)
    best = [f for f in dirs if f["rank"] == top]
    n_for = sum(1 for f in best if f["polarity"] == "for")
    n_against = len(best) - n_for
    if n_for == n_against:
        return None, None                               # the source pulls both ways at its best grade
    pol = "for" if n_for > n_against else "against"
    return pol, next(f for f in best if f["polarity"] == pol)


def by_source(facts):
    d = {}
    for f in facts:
        d.setdefault(f.get("url"), []).append(f)
    return d


def source_outcome(facts, best=None):
    """the kind of thing ONE source measured. A paper is one study: the kind most of its sentences name
    (one stray word in one sentence does not change what the study is about). A web page talks about many
    things: only the sentence's own kind counts."""
    own = (best or {}).get("outcome")
    if not facts or any(f.get("kind") != "paper" for f in facts):
        return own
    vals = [f.get("outcome") for f in facts if f.get("outcome")]
    top, n = own, 0
    for v in sorted(set(vals)):
        if vals.count(v) > n:
            top, n = v, vals.count(v)
    return top


def rule_conflict(fact, question_terms=(), term_in=None):
    """RULE conflict of interest: reasons to trust this fact less because of who is behind it."""
    why = []
    au, fu = _surnames(fact.get("authors")), [x.lower() for x in fact.get("funders") or []]
    if any(s in f for s in au for f in fu if len(s) >= 4):
        why.append("an author is also the funder")
    names = list(fact.get("authors") or []) + ([fact["owner"]] if fact.get("owner") else [])
    if term_in is not None:
        for nm in names:
            sn = ((nm or "").split() or [""])[-1]
            if len(sn) >= 4 and any(term_in(t, sn) for t in question_terms if len(t) >= 4):
                why.append("the claimant's own data (%s)" % sn)
                break
    for x in list(fact.get("insts") or []) + list(fact.get("funders") or []):
        if _COMPANY_RE.search(x or ""):
            why.append("company-linked (%s)" % x[:40])
            break
    return why


def rule_contradictions(facts, min_rank=RANK["anecdote"]):
    """RULE contradiction: two sources, the same outcome, opposite results. Strongest pairs first."""
    src = by_source(facts)
    sides = []
    for url, fs in src.items():
        pol, best = source_direction(fs)
        if pol and best["rank"] >= min_rank:
            sides.append((pol, dict(best, outcome=source_outcome(fs, best))))
    out = []
    for pa, a in sides:
        if pa != "for":
            continue
        for pb, b in sides:
            if pb != "against" or same_group(a, b):
                continue
            if a.get("outcome") and b.get("outcome") and a["outcome"] != b["outcome"]:
                continue
            out.append((a, b))
    out.sort(key=lambda ab: -(ab[0]["rank"] + ab[1]["rank"]))
    return out


def _replication(bests):
    gs = groups(bests)
    who = []
    for g in gs:
        b = max(g, key=lambda f: f["rank"])
        who.append((b.get("authors") or [b.get("owner") or (b.get("title") or "?")[:40]])[0])
    return {"groups": len(gs), "sources": len(bests), "who": who}


def rule_replication(facts, polarity="for", min_rank=RANK["uncontrolled"], by_outcome=False):
    """RULE independent replication: how many INDEPENDENT groups measured the same direction.
    Returns {"groups": n, "sources": m, "who": [first author / title of each group]}.
    by_outcome=True: one such record per KIND of thing measured ({kind or "": record}) -- a rat's blood and a
    cucumber's gas are two claims, and a group that measured one has not repeated the other."""
    src = by_source(facts)
    bests = {}
    for url, fs in src.items():
        pol, best = source_direction(fs)
        if pol == polarity and best["rank"] >= min_rank:
            bests.setdefault((source_outcome(fs, best) or "") if by_outcome else "", []).append(best)
    if by_outcome:
        return {oc: _replication(bs) for oc, bs in bests.items()}
    return _replication(bests.get("", []))


def studies_for_belief(facts, question_terms=(), term_in=None):
    """one entry per INDEPENDENT group and direction (its strongest source); a second source of the same group
    counts once more at a quarter weight ('the same people repeated it'), never as a new study."""
    src = by_source(facts)
    bests = []
    for url, fs in src.items():
        pol, best = source_direction(fs)
        if pol:
            bests.append(dict(best, polarity=pol, outcome=source_outcome(fs, best)))
    out = []
    for g in groups(bests):
        for pol in ("for", "against"):
            side = sorted((f for f in g if f["polarity"] == pol), key=lambda f: -f["rank"])
            if not side:
                continue
            b = side[0]
            label = "%s%s" % ((b.get("authors") or [b.get("owner") or (b.get("title") or "?")[:30]])[0],
                              " %s" % b["year"] if b.get("year") else "")
            st = {"grade": b["grade"], "polarity": pol, "n": b.get("n"), "preprint": bool(b.get("preprint")),
                  "retracted": bool(b.get("retracted")), "label": label, "url": b.get("url"),
                  "outcome": b.get("outcome") or "", "coi": bool(rule_conflict(b, question_terms, term_in))}
            out.append(st)
            if len(side) > 1:
                out.append(dict(st, same_group=True, w=0.5, label=label + " (same group again)"))
    return out
