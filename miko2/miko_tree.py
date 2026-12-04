# -*- coding: utf-8 -*-
"""miko_tree.py -- MIKO's search run through the etzmind Tree of Life (miko-v3-stage, phase B, 15.11.2026).

Vanilla: Beta trust tables, log-odds pooling of witnesses, isotonic calibration, early stopping (etzmind.stats) /
Novel: the ten-sefirot control structure (etzmind.tree) wired over MIKO's crawler (door_search.py).

    keter    [inner]  what is asked: clean_question, asked_types, language, kind
    chochmah [inner]  what the mind already knows: door_begin (mind, brain, LLM probe), seed-source / domain trust
                      for this kind (TrustTable arms seed:<src>, dom:<domain>), suggest_entities when the LLM lives
    binah    [inner]  the query plan: seeds (subject terms, cross-language bridge); station: >= 1 seed names the
                      subject and no tier-0 seed is off-subject, else or-chozer -> reformulate
    chesed   [middle] crawl + extract = candidate claims (outer vessel: reformulated / wider seeds, deeper links)
    gevurah  [middle] restrict: logic verdicts, the injection guard, husk by relevance (klipot ledger)
    tiferet  [middle] the claim court: typed answers clustered, pooled over independent domains (stats.pool_logodds)
    netzach  [middle] early stop inside the crawl when the top answer reaches p_goal; the kit climbs a vessel
    hod      [middle] how sure, said plainly (calibrated, never above the evidence)
    yesod    [middle] the closed loop without a grader (per-arm self-grades) -> mind_store commit + kit ledger
    malchut  [inner]  the spoken answer; LLM summary only from kept claims, station checks every name/number

Env: MIKO_TREE=1 (door_search.run_door comes here), ETZMIND_PATH (folder that holds etzmind/),
MIKO_STATE_DIR (mind folder; the tree lives in <state>/etz), MIKO_FRESH_BRAIN=1 (explore=False, born fresh, no
writes), MIKO_FROZEN_MIND=1 (explore=False, reads the warmed mind, no writes), MIKO_VESSEL (inner|middle|outer;
default: the kit chooses and climbs), MIKO_P_GOAL (0.8), MIKO_ENERGY_BACKEND (standin-eran3).
Rollback: unset MIKO_TREE (door_search runs the phase-A path, unchanged).
"""
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _etz():
    p = os.path.expanduser(os.environ.get("ETZMIND_PATH", "~/david-minds-stage"))
    if p not in sys.path:
        sys.path.insert(0, p)
    import etzmind  # noqa: PLC0415
    return etzmind


def _door():
    import door_search  # noqa: PLC0415  (the module eval_locked reloads; always the live one)
    return door_search


# ------------------------------------------------------------------ energy (measured once, 15.11 12:37)
# eran3 GPU board power.draw (nvidia-smi from the PC): idle 52.2-52.6 W, during a qwen3-14b generation via the
# stand-in relay 55.3-57.1 W (6 samples). Board only: eran3's CPU/RAM/rest of the box are NOT in this number.
STANDIN_ERAN3 = {"watts_busy": 56.5, "watts_idle": 52.4, "source": "measured",
                 "at": "2026-11-15 12:37 eran3 nvidia-smi power.draw, GPU board only"}
LOCAL_WATTS = {"cpu_w_per_core": 10.0, "source": "estimated", "gpu": False,
               "at": "eran4 CPU, default per-core estimate (not measured); GPU belongs to another job"}

KIND_OF_TYPE = {"person": "who", "year": "when", "place": "where", "number": "how-many"}
_WHAT_RE = re.compile(r"(?:^|\s)(?:מה\s+(?:זה|זו|הוא|היא)|מהו|מהי|מהם|מהן|what\s+(?:is|are|was|were))\b", re.I)
_TREES = {}


def _env_flag(n):
    return os.environ.get(n, "") not in ("", "0", "false", "no")


def state_dir():
    from mind_store import default_state_dir  # noqa: PLC0415
    return default_state_dir()


def _david_wrap(t):
    """MIKO v4: every sefirah stage is a brain of the David body: it has a life counter and a SILENCE switch.
    A silenced brain says nothing; the others go on (David 3: a sefirah is real only if silencing it moves a number)."""
    if os.environ.get("MIKO_DAVID") != "1":
        return
    for s, lst in t._stages.items():
        for i, (fn, need) in enumerate(lst):
            def w(ctx, _fn=fn, _s=s):
                b = _door()._david(None)
                if b is not None:
                    if b.silenced(_s):
                        b.count(_s, silenced=1)
                        return None
                    b.count(_s, life=1)
                return _fn(ctx)
            w.__name__ = getattr(fn, "__name__", "stage")
            lst[i] = (w, need)


def get_tree(home):
    etz = _etz()
    t = _TREES.get(home)
    if t is None:
        meter = etz.Meter(local_watts=dict(LOCAL_WATTS),
                          backends={"standin-eran3": dict(STANDIN_ERAN3)})
        t = etz.Tree("miko", home=home, meter=meter, p_goal=float(os.environ.get("MIKO_P_GOAL", "0.8")),
                     max_returns=2)
        # the door runs ONE answer per process: with the kit's default save_every=5 the counters and the kit
        # trust of answers 1-4 died with their process (measured 15.11: two runs -> progress "answers": 1)
        t.save_every = 1
        _register(t)
        _david_wrap(t)
        _TREES[home] = t
    try:
        # door_search re-registers its own SIGTERM handler on every (re)import: put the kit's save-then-chain
        # handler back on top so a kill saves the tree AND the run state (keep.install_signals chains).
        from etzmind import keep as _k  # noqa: PLC0415
        _k.install_signals()
    except Exception:
        pass
    return t


# ------------------------------------------------------------------ small helpers
def reg_domain(url):
    D = _door()
    host = D.domain_of(url) or ""
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in ("co", "org", "ac", "gov", "net", "muni", "k12") and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _norm_sent(s):
    return re.sub(r"\W+", "", (s or "").lower())


_PERSON_LAT = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:[A-Z]\.\s*)?(?:de |van |von )?[A-Z][a-z]+){1,2})\b(?!\s+[A-Z][a-z])")
_PERSON_HE = re.compile(r"(?:על[ -]ידי|ע\"י|ע״י|בידי)\s+(?:ה?(?:מהנדס|פיזיקאי|מדען|חוקר|ממציא|כימאי|מתמטיקאי)\S*\s+)?"
                        r"([א-ת'׳\"״-]{2,}(?:\s+[א-ת'׳\"״-]{2,})?)")
# a Hebrew name has no capital: it follows a role noun ("הסופר הרוסי לב טולסטוי", "הפיזיקאי ג'ון ברדין")
HE_ROLE = (r"(?:ה|של\s+ה|על[ -]ידי\s+ה)(?:סופר|סופרת|משורר|משוררת|צייר|ציירת|מלחין|מלחינה|מדען|מדענית|פיזיקאי|"
           r"פיזיקאית|ממציא|ממציאה|מהנדס|מהנדסת|כימאי|כימאית|ביולוג|ביולוגית|רופא|רופאה|פילוסוף|מתמטיקאי|"
           r"מתמטיקאית|זמר|זמרת|במאי|במאית|מחזאי|מחזאית|פסל|אדריכל|מנהיג|מייסד|מייסדת|נשיא|ראש הממשלה|"
           r"חוקר|חוקרת|אסטרונום|מגלה ארצות|קומפוזיטור|נווט|מצביא|קיסר|מלך|מלכה)")
_PERSON_ROLE = re.compile(HE_ROLE + r"\s+(?:ה[א-ת]+(?:י|ית|ים)\s+)?(?:ה[א-ת]+(?:י|ית)\s+)?"
                          r"([א-ת'׳\"״-]{2,}(?:\s+[א-ת'׳\"״-]{2,})?(?:\s+[א-ת'׳\"״-]{2,})?)")
_YEAR = re.compile(r"(?<!\d)(1[0-9]\d{2}|20\d{2})(?!\d)")
_NUM = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)(?![\d])")
_HE_NUM = {"אחד": 1, "אחת": 1, "שניים": 2, "שתיים": 2, "שני": 2, "שתי": 2, "שלושה": 3, "שלוש": 3, "ארבעה": 4,
           "ארבע": 4, "חמישה": 5, "חמש": 5, "שישה": 6, "שש": 6, "שבעה": 7, "שבע": 7, "שמונה": 8, "תשעה": 9,
           "תשע": 9, "עשרה": 10, "עשר": 10, "עשרים": 20, "שלושים": 30, "ארבעים": 40, "חמישים": 50, "מאה": 100}
_HE_NUM_RE = re.compile(r"(^|[\s\"'(־-])((?:" + "|".join(sorted(_HE_NUM, key=len, reverse=True)) + r"))(?=$|[\s,.;:)])")
_PLACE_LAT = re.compile(r"\b(?:in|at|near)\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
_PLACE_HE = re.compile(r"(?:בעיר|במדינת|בכפר|בקיבוץ|במחוז|ממוקם ב|ממוקמת ב|שוכן ב|שוכנת ב|נמצא ב|נמצאת ב)[-־]?\s*([א-ת'׳\"״-]{2,})")
_NOT_NAME = {"The", "In", "On", "At", "By", "For", "From", "During", "After", "Before", "Bell", "Nobel"}


def typed_values(claim, kind_type):
    """[(key, shown)] of the typed answers this sentence gives (deterministic, normalised keys)."""
    out = []
    if kind_type == "year":
        for m in _YEAR.finditer(claim):
            out.append((m.group(1), m.group(1)))
    elif kind_type == "number":
        for m in _NUM.finditer(claim):
            v = m.group(1).replace(",", "")
            if _YEAR.fullmatch(v) and len(v) == 4:
                continue                      # a year is not the count
            if re.search(r"[A-Za-z]$", claim[:m.start()]) or re.match(r"[A-Za-z]", claim[m.end():]):
                continue                      # 'X0', 'MP3': part of a name, not a count
            out.append((v, m.group(1)))
        for m in _HE_NUM_RE.finditer(claim):   # Hebrew writes small counts in words: "שמונה כוכבי לכת"
            out.append((str(_HE_NUM[m.group(2)]), m.group(2)))
    elif kind_type == "person":
        for m in _PERSON_LAT.finditer(claim):
            g = m.group(1)
            if g.split()[0] in _NOT_NAME:
                continue
            if re.search(r"[A-Z][a-z]+\s+$", claim[:m.start()]):
                continue
            out.append((g.split()[-1].lower(), g))
        for m in _PERSON_ROLE.finditer(claim):
            g = m.group(1).strip("\"״")
            words = g.split()
            # stop at a verb/preposition word: keep at most the name words before it
            cut = []
            for w in words:
                if w in ("שכתב", "אשר", "כתב", "צייר", "הלחין", "בשנת", "ב-", "על", "את", "של", "שנולד", "נולד"):
                    break
                cut.append(w)
            if cut:
                out.append((cut[-1].lstrip("ו"), " ".join(cut)))
        for m in _PERSON_HE.finditer(claim):
            g = m.group(1).strip("\"״")
            out.append((g.split()[-1], g))
    elif kind_type == "place":
        for m in _PLACE_LAT.finditer(claim):
            out.append((m.group(1).lower(), m.group(1)))
        for m in _PLACE_HE.finditer(claim):
            out.append((m.group(1), m.group(1)))
    seen, res = set(), []
    for k, v in out:
        if k not in seen:
            seen.add(k)
            res.append((k, v))
    return res


def _trust_table(ctx):
    return ctx.get("_etz_table")


def _rel(ctx, domain, verified):
    """A witness's reliability: the domain's trust LOWER bound in this kind (learned), floored by what the logic
    layer said about this very sentence (verified 0.6, unverified 0.55). A newborn domain therefore counts a little
    for, never against, what it states."""
    floor = 0.6 if verified else 0.55
    tt = _trust_table(ctx)
    if tt is None:
        return floor
    return max(floor, min(0.95, tt.lower("dom:" + domain, ctx.get("kind", "general"))))


def court(ctx, claims):
    """tiferet's court. claims: [{"claim","url","verified"}]. -> {type: [rows best first]}, p_top."""
    etz = _etz()
    types = ctx.get("types") or []
    # mirror detection: the same sentence on two registrable domains is ONE witness (the first group)
    groups_of = {}
    first_group = {}
    for c in claims:
        d = reg_domain(c["url"])
        k = _norm_sent(c["claim"])
        if len(k) >= 30:
            first_group.setdefault(k, d)
            groups_of[id(c)] = first_group[k]
        else:
            groups_of[id(c)] = d
    res = {}
    p_parts = []
    for T in types:
        vals = {}                                   # key -> {"shown","groups":{grp: rel}, "claims":[...]}
        stated = {}                                 # grp -> set(keys) it states
        for c in claims:
            g = groups_of[id(c)]
            d = reg_domain(c["url"])
            for key, shown in typed_values(c["claim"], T):
                if T == "number" and not shown[:1].isdigit() and not _num_anchored(ctx, c["claim"], shown):
                    continue        # a number WORD ('שני', 'אחד') counts only next to the counted noun
                v = vals.setdefault(key, {"shown": shown, "groups": {}, "claims": [], "verified": False})
                r = _rel(ctx, d, c.get("verified"))
                v["groups"][g] = max(v["groups"].get(g, 0.0), r)
                v["claims"].append(c)
                v["verified"] = v["verified"] or bool(c.get("verified"))
                stated.setdefault(g, set()).add(key)
        rows = []
        for key, v in vals.items():
            wit = [(True, r, g) for g, r in v["groups"].items()]
            # a group that states another value of this type and never this one is a witness against it
            for g, keys in stated.items():
                if key not in keys and g not in v["groups"]:
                    rel = max(vals[k]["groups"].get(g, 0.55) for k in keys)
                    wit.append((False, rel, g))
            p = etz.stats.pool_logodds(wit, prior=0.5)
            best = sorted(v["claims"], key=lambda c: (0 if c.get("verified") else 1, len(c["claim"])))[0]
            shaped = any(_answer_shaped(ctx, c) or (T == "number" and _num_anchored(ctx, c["claim"], v["shown"]))
                         for c in v["claims"])
            rows.append({"key": key, "shown": v["shown"], "p": round(p, 4), "groups": sorted(v["groups"]),
                         "n_groups": len(v["groups"]), "verified": v["verified"], "claim": best["claim"],
                         "url": best["url"], "shaped": shaped,
                         "cov": max(_coverage(ctx, c["claim"]) for c in v["claims"])})
        # p first (rounded: with untrained trust most p are 0.55-0.6 and tie), then an answer-shaped sentence
        # (the question's verb frame + the value), then verified, then more groups
        # (15.11 check on 5 training questions: a stray count from a statistics sentence led a how-many answer)
        if T == "number":
            rows.sort(key=lambda r: (not r["shaped"], -r["cov"], -round(r["p"], 2), not r["verified"],
                                     -r["n_groups"], r["key"]))
        else:
            rows.sort(key=lambda r: (-round(r["p"], 1), not r["shaped"], -r["cov"], not r["verified"],
                                     -r["n_groups"], r["key"]))
        res[T] = rows
        p_parts.append(rows[0]["p"] if rows else 0.0)
    if not types:
        # what-is / open: the pooled support of the best verified sentence's groups
        ver = [c for c in claims if c.get("verified")]
        wit = {}
        for c in ver:
            g = groups_of[id(c)]
            wit[g] = max(wit.get(g, 0.0), _rel(ctx, reg_domain(c["url"]), True))
        p_parts.append(etz.stats.pool_logodds([(True, r, g) for g, r in wit.items()], prior=0.5) if wit else 0.3)
    return res, (min(p_parts) if p_parts else 0.0)


def _coverage(ctx, claim):
    """Share of the question's strong terms the sentence names (bridged): how much of the QUESTION it answers."""
    try:
        D = _door()
        terms = [t for t in D._q_terms(ctx.get("q") or "") if not D._is_weak(t)]
        if not terms:
            return 0.0
        forms = D._sent_forms(claim)
        return sum(1 for t in terms if D._term_in_x(t, forms)) / float(len(terms))
    except Exception:
        return 0.0


def _num_anchored(ctx, claim, shown):
    """A count is anchored when the question's counted noun follows it within two words
    ('שמונה כוכבי לכת' for 'כמה כוכבי לכת ...')."""
    try:
        D = _door()
        terms = D._subject_terms(ctx.get("q") or "")
        i = claim.find(shown)
        if i < 0:
            return False
        after = " ".join(claim[i + len(shown):].split()[:2])
        forms = D._sent_forms(after)
        return any(D._term_in_x(t, forms) for t in terms)
    except Exception:
        return False


def _answer_shaped(ctx, c):
    try:
        D = _door()
        q = ctx.get("q") or ctx.get("question") or ""
        return bool(D._answers_question(q, c.get("title") or "", c["claim"]))
    except Exception:
        return False


def machloket(rows):
    """Two strong clusters that disagree: both >= 0.5, from different groups, never stated together."""
    if len(rows) < 2:
        return None
    a, b = rows[0], rows[1]
    if a["p"] >= 0.5 and b["p"] >= 0.5 and not (set(a["groups"]) & set(b["groups"])):
        return a, b
    return None


def _claims_of(D):
    out = []
    for url, info in D["state"]["claims_by_url"].items():
        ver = set(info.get("verified") or [])
        for c in info.get("claims") or []:
            out.append({"claim": c, "url": url, "verified": c in ver, "rejected": False,
                        "guard": info.get("guard", "clean"), "title": info.get("title") or "",
                        "depth": info.get("depth")})
        for c in info.get("rejected") or []:
            out.append({"claim": c, "url": url, "verified": False, "rejected": True,
                        "guard": info.get("guard", "clean"), "title": info.get("title") or "",
                        "depth": info.get("depth")})
    return out


# ------------------------------------------------------------------ the stages
def _register(tree):

    @tree.stage("keter", "inner")
    def keter_ask(ctx):
        D = _door()
        raw = ctx.get("raw_question") or ctx["question"]
        q = D.clean_question(raw)
        types = D.asked_types(q)
        ctx["q"] = q
        ctx["types"] = types
        ctx["lang"] = "he" if re.search(r"[א-ת]", q) else "en"
        if types:
            ctx["kind"] = KIND_OF_TYPE[types[0]]
        elif _WHAT_RE.search(q):
            ctx["kind"] = "what-is"
        else:
            ctx["kind"] = "open"

    @tree.stage("chochmah", "inner")
    def chochmah_recall(ctx):
        D = _door()
        if ctx.get("door") is None:
            o = ctx["opts"]
            Dh = D.door_begin(ctx.get("raw_question") or ctx["question"], o["max_pages"], o["max_minutes"],
                              o["k_links"], brain=None, fresh_brain=o["fresh"],
                              keep_run_brain=o["keep_run_brain"], gather=False)
            ctx["door"] = Dh
            if o["frozen"]:
                # frozen twin: read the warmed mind, write nothing (no mind commit, the live ranker on a copy)
                D._STATE["mind"] = None
                try:
                    import live_rank as LR  # noqa: PLC0415
                    src = os.path.join(state_dir(), "live_rank.json")
                    dst = os.path.join(Dh["run_dir"], "live_rank.json")
                    if os.path.exists(src):
                        shutil.copyfile(src, dst)
                    LR.set_state_path(dst)
                except Exception as e:
                    ctx.klipa("chochmah", "exception", "frozen live_rank copy: %s" % e)
            etz = _etz()
            adds = {}
            if not o["fresh"]:
                try:
                    from mind_store import MindStore  # noqa: PLC0415
                    m = D._STATE.get("mind")
                    adds = (m[0].base.get("adds") if m else MindStore().load()[0].get("adds")) or {}
                except Exception as e:
                    ctx.klipa("chochmah", "exception", "mind adds: %s" % e)
            tt = etz.stats.TrustTable(seed=None)
            tt.t = {k: [float(v[0]), float(v[1])] for k, v in (adds.get("etz_t") or {}).items()}
            ctx["_etz_table"] = tt
            ctx["_etz_t0"] = json.loads(json.dumps(tt.t))
            ctx["_gain0"] = json.loads(json.dumps(adds.get("gain") or {}))
            # gain_per_round per climb, from measured runs (prior until 3 observations):
            #   inner -> middle: the first crawl (p after the middle crawl; inner has no evidence, p 0)
            #   middle -> outer: (p_outer - p_middle) / (1 - p_middle)
            gm = (adds.get("gain") or {}).get("middle")
            g = (adds.get("gain") or {}).get("round")
            ctx["gain_mid"] = max(0.01, min(0.99, gm[0] / gm[1])) if gm and gm[1] >= 3 else 0.5
            ctx["gain_round"] = max(0.01, min(0.9, g[0] / g[1])) if g and g[1] >= 3 else 0.15
            ctx["gain_source"] = ("middle: %s; outer: %s" % (
                "measured over %d runs" % int(gm[1]) if gm and gm[1] >= 3 else "prior 0.5",
                "measured over %d climbs" % int(g[1]) if g and g[1] >= 3 else "kit default 0.15"))
        if ctx.get("entities") is None:
            if D.live_endpoints():
                ents, err = D.suggest_entities(ctx["q"])
                ctx["entities"] = ents
                if ents:
                    ctx.arm("seed:entities")
            else:
                ctx["entities"] = []
        tt = ctx["_etz_table"]
        arms = ["seed:ddg", "seed:wiki-search", "seed:entities", "seed:scholar"]
        ctx["seed_order"] = [a.split(":", 1)[1] for a in
                             tt.rank(arms, ctx["kind"], explore=bool(ctx.get("explore", True)))]

    @tree.stage("binah", "inner")
    def binah_plan(ctx):
        D = _door()
        Dh = ctx["door"]
        q = ctx["q"]
        ret = ctx.get("returned") or {}
        want_new = ctx.get("seeds") is None or (ret.get("station") == "binah" and not ctx.get("_reformed"))
        if not want_new:
            return
        q_search = q
        if ret.get("station") == "binah":
            ctx["_reformed"] = True
            new_q = None
            if D.live_endpoints():
                new_q, _ = D.reformulate_query(q)
            if not new_q:                            # non-LLM reformulation: the subject terms alone
                new_q = " ".join(D._subject_terms(q)) or q
            q_search = new_q
            ctx["reformulated"] = new_q
            D.log_event(Dh["run_dir"], "binah_reformulate", new_query=new_q)
        seeds = D.gather_seeds(q_search, Dh["run_dir"], entities=ctx.get("entities"),
                               sources=ctx.get("seed_order"))
        subj = D._subject_terms(q)

        def rel(s):
            blob = (s.get("title", "") + " " + s["url"])
            hit = any(D._term_in_x(t, D._sent_forms(blob)) for t in subj)
            src = _src_arm(s)
            tm = ctx["_etz_table"].mean("seed:" + src, ctx["kind"])
            return (2 - s.get("tier", 1)) + (1.0 if hit else 0.0) + tm
        kept = tree.husk(ctx, "gevurah", seeds, rel, q=0.2, min_keep=min(4, len(seeds)))
        ctx["seeds"] = kept
        ctx["plan"] = {"subject": subj, "bridge": {k: sorted(v) for k, v in D._RUN_BRIDGE.items()},
                       "query": q_search, "n_seeds": len(kept), "n_husked": len(seeds) - len(kept)}
        Dh["state"]["seed_queue"] = []
        D._door_seed_queue(q, Dh["run_dir"], Dh["brain"], Dh["state"], kept)

    @tree.station("binah")
    def binah_station(ctx):
        D = _door()
        seeds = ctx.get("seeds") or []
        subj = D._subject_terms(ctx["q"])
        if not seeds:
            return False, 0.0, "no seed at all"

        def names(s):
            return any(D._term_in_x(t, D._sent_forms(s.get("title", "") + " " + s["url"])) for t in subj)
        if not any(names(s) for s in seeds):
            return False, 0.1, "no seed names the subject (%s)" % ", ".join(subj[:4])
        bad = [s for s in seeds if s.get("tier") == 0 and not names(s)
               and not str(s.get("ws_how", "")).startswith("langlink:")]
        if bad:
            return False, 0.2, "tier-0 seed off the subject: %s" % bad[0].get("title", "")[:60]
        return True, None, "plan ok"

    @tree.stage("chesed", "middle")
    def chesed_crawl(ctx):
        D = _door()
        Dh = ctx["door"]
        st = Dh["state"]
        mp = st["max_pages"]
        reserve = max(1, mp // 3) if mp >= 3 else 0
        if ctx["vessel"] == "outer":
            cap = mp
            Dh["depth_cap"] = D.DEPTH_CAP + 1
            if not ctx.get("_outer_seeded"):              # wider seeds: a reformulated query, its DDG hits first
                ctx["_outer_seeded"] = True
                new_q = None
                if D.live_endpoints():
                    new_q, _ = D.reformulate_query(ctx["q"])
                new_q = new_q or " ".join(D._subject_terms(ctx["q"]) + ["history"])
                fresh, _ = D.ddg_seeds(new_q, n=6)
                ws, _ = D.wiki_search_seeds(new_q, D.question_allows_hebrew(ctx["q"]))
                for r in list(ws) + list(fresh):
                    if D.normalize_url(r["url"]) not in st["visited"]:
                        st["seed_queue"].insert(0, D._seed_item(r["url"], "outer: %s" % new_q, new_q,
                                                                r.get("title") or "", True))
                D.log_event(Dh["run_dir"], "outer_vessel", query=new_q, added=len(ws) + len(fresh))
                ctx["p_before_outer"] = ctx.get("p_top", 0.0)
        else:
            # keep pages for the outer vessel only when the MEASURED outer gain says a climb can pay
            # (measured 15.11 training: 3 climbs, gain 0.0 -> the reserve was never spent, B read 1.7 of 3 pages)
            if ctx.get("gain_round", 0.15) < 0.02:
                reserve = 0
            cap = mp - reserve
        goal = tree.p_goal
        traj = ctx.setdefault("p_traj", [])

        def stop_fn(Dx):
            res, p = court(ctx, [c for c in _claims_of(Dx) if not c["rejected"]])
            traj.append(round(p, 4))
            if p >= goal:
                return "p=%.3f >= goal %.2f after %d page(s)" % (p, goal, len(Dx["state"]["pages_read"]))
            return None
        before = len(st["pages_read"])
        why = D.door_crawl(Dh, page_cap=cap, stop_fn=stop_fn)
        ctx["stopped_by"] = why
        ctx.setdefault("crawl", []).append({"vessel": ctx["vessel"], "cap": cap, "pages": len(st["pages_read"]) - before,
                                            "stopped_by": why})
        if str(why).startswith("netzach"):
            ctx["early_stop"] = True
        for c in _claims_of(Dh):
            ctx.candidate(c)
        for p in st["pages_read"]:
            ctx.arm("dom:" + reg_domain(p["url"]))

    @tree.stage("gevurah", "middle")
    def gevurah_restrict(ctx):
        D = _door()
        live = []
        for c in ctx.get("candidates") or []:
            if c["rejected"]:
                ctx.reject(c, "logic rejected")
            elif c.get("guard") == "injection":
                ctx.reject(c, "injection guard")
            else:
                live.append(c)
        q = ctx["q"]

        def score(c):
            s = 2.0 if c["verified"] else 0.0
            s += 1.0 if D._answers_question(q, c["title"], c["claim"]) else 0.0
            s += 1.0 if any(D.claim_has_type(c["claim"], T) for T in ctx.get("types") or []) else 0.0
            s += 1.0 if D._names_subject_x(q, c["title"], c["claim"]) else 0.0
            return s
        kept = tree.husk(ctx, "gevurah", live, score, q=0.2, min_keep=min(5, len(live)))
        kid = set(id(c) for c in kept)
        for c in live:
            if id(c) not in kid:
                ctx.reject(c, "husk: low relevance")

    @tree.stage("tiferet", "middle")
    def tiferet_court(ctx):
        kept = list(ctx.get("candidates") or [])
        res, p = court(ctx, kept)
        ctx["court"] = res
        ctx["p_top"] = p
        ctx["machloket"] = {T: [r["shown"] for r in m] for T, rows in res.items()
                            for m in [machloket(rows)] if m}
        if ctx.get("vessel") == "middle":
            ctx["p_after_middle"] = p

    @tree.station("tiferet")
    def tiferet_station(ctx):
        Dh = ctx["door"]
        st = Dh["state"]
        if ctx.get("vessel") == "inner":
            return True, None, "inner vessel: no crawl yet, the court has nothing to rule on"
        if not ctx.get("candidates") and len(st["pages_read"]) < st["max_pages"] \
                and time.time() < Dh["deadline"] and (st["seed_queue"] or st["dig_stack"]):
            return False, 0.0, "no candidate claim yet and the budget is not spent"
        return True, ctx.get("p_top"), "court %.3f" % (ctx.get("p_top") or 0.0)

    @tree.stage("netzach", "inner")
    def netzach_gain(ctx):
        """The kit's climb asks worth_another_round with tree.gain_per_round: give it the MEASURED gain of the
        climb that would come next from this vessel."""
        tree.gain_per_round = ctx.get("gain_mid", 0.5) if ctx.get("vessel") == "inner"             else ctx.get("gain_round", 0.15)

    @tree.stage("netzach", "middle")
    def netzach_decide(ctx):
        st = ctx["door"]["state"]
        ctx["netzach"] = {"p": ctx.get("p_top"), "goal": tree.p_goal, "pages": len(st["pages_read"]),
                          "max_pages": st["max_pages"], "early_stop": bool(ctx.get("early_stop")),
                          "gain_per_round": tree.gain_per_round, "gain_source": ctx.get("gain_source")}
        if ctx["vessel"] == "outer" and ctx.get("p_before_outer") is not None:
            pb = ctx["p_before_outer"]
            if pb < 1.0:
                ctx["gain_measured_round"] = (float(ctx.get("p_top") or 0.0) - pb) / (1.0 - pb)

    @tree.stage("hod", "middle")
    def hod_say(ctx):
        p = float(ctx.get("p_top") or 0.0)
        ctx["confidence"] = p                       # raw; the kit calibrates it after the igul
        cal = tree.calibrator.apply(p)
        shown = min(p, cal)                         # never more certain than the evidence
        ctx["conf_shown"] = shown
        if shown >= 0.85:
            ctx["hod"] = ("בטוח מאוד", "very sure")
        elif shown >= 0.6:
            ctx["hod"] = ("די בטוח", "fairly sure")
        else:
            ctx["hod"] = ("לא בטוח", "not sure")

    @tree.stage("yesod", "middle")
    def yesod_selfgrade(ctx):
        """The closed loop without a grader. A domain that gave a logic-verified claim whose typed answer a SECOND
        independent group agrees with -> 1; verified but alone -> 0.5; a page with no claim, off topic or only
        rejected claims -> 0. A seed source gets the mean of the pages it seeded."""
        Dh = ctx["door"]
        st = Dh["state"]
        agreed = set()
        for T, rows in (ctx.get("court") or {}).items():
            for r in rows[:1]:
                if r["n_groups"] >= 2:
                    agreed |= set(r["groups"])
        kept = ctx.get("candidates") or []
        ver_dom = set(reg_domain(c["url"]) for c in kept if c["verified"])
        grades, by_src = [], {}
        for p in st["pages_read"]:
            d = reg_domain(p["url"])
            info = st["claims_by_url"].get(p["url"]) or {}
            if not (info.get("claims")):
                o = 0.0
            elif d in ver_dom and (d in agreed or not ctx.get("types")):
                o = 1.0
            elif d in ver_dom:
                o = 0.5
            else:
                o = 0.25
            grades.append(("dom:" + d, o))
            src = _src_of_reason(p.get("reason", ""))
            if src:
                by_src.setdefault(src, []).append(o)
        for src, os_ in by_src.items():
            grades.append(("seed:" + src, sum(os_) / len(os_)))
        ctx["self_grades"] = grades

    @tree.stage("malchut", "inner")
    def malchut_speak(ctx):
        D = _door()
        Dh = ctx.get("door")
        if Dh is None or not ctx.get("candidates"):
            return                                    # nothing to say: the kit says "I do not know" honestly
        q = ctx["q"]
        he = ctx.get("lang") == "he"
        lines = []
        court_res = ctx.get("court") or {}
        tops = []
        for T in ctx.get("types") or []:
            rows = court_res.get(T) or []
            if rows:
                tops.append((T, rows[0]))
        if tops:
            vals = "; ".join(r["shown"] for _, r in tops)
            best = tops[0][1]
            tag = ("מאומת" if best["verified"] else "לא אומת") if he else ("verified" if best["verified"] else "NOT verified")
            lines.append(("התשובה: %s" if he else "Answer: %s") % vals)
            lines.append("- %s [%s] (%s)" % (best["claim"], best["url"], tag))
            for _, r in tops[1:]:
                if r["claim"] != best["claim"]:
                    lines.append("- %s [%s] (%s)" % (r["claim"], r["url"], ("מאומת" if r["verified"] else "לא אומת")
                                                     if he else ("verified" if r["verified"] else "NOT verified")))
        elif ctx.get("types"):
            names = ", ".join(D._TYPE_HE[t] if he else t for t in ctx["types"])
            lines.append(("לא מצאתי בדפים שקראתי משפט שנוקב ב%s." % names) if he else
                         "None of the pages I read names a %s." % names)
        for T, pair in (ctx.get("machloket") or {}).items():
            lines.append(("מחלוקת בין המקורות: %s מול %s" if he else "The sources disagree: %s vs %s")
                         % (pair[0], pair[1]))
        body = D.synthesize(q, Dh["state"]["claims_by_url"])
        if not tops:
            # what-is / open: no typed value to lead with -> the body's own lead (its best sentences) comes first
            # the body's two best SENTENCES first (its header lines end with ':' and would push them down)
            blines = body.split("\n")
            lead_ix = [i for i, l in enumerate(blines) if l.startswith("- ")][:2]
            lines = [blines[i] for i in lead_ix] + lines
            body = "\n".join(l for i, l in enumerate(blines) if i not in lead_ix)
        hw = ctx.get("hod") or ("לא בטוח", "not sure")
        lines.append("ודאות: %s (%.0f%%) / confidence: %s" % (hw[0], 100.0 * float(ctx.get("conf_shown") or 0.0), hw[1]))
        summary = None
        ret = ctx.get("returned") or {}
        if D.live_endpoints() and he and ret.get("station") != "malchut" and not ctx.get("_no_summary"):
            summary = _llm_summary(ctx, D)
            if summary:
                ctx.arm("llm:summary")
        if ret.get("station") == "malchut":
            ctx["_no_summary"] = True
            ctx["summary_dropped"] = ret.get("why")
        ctx["summary"] = summary
        text = "\n".join(lines)
        if summary:
            text += "\n\nבקצרה (נכתב רק מהמשפטים שנשמרו):\n" + summary
        ctx["answer"] = text + "\n\n" + body

    @tree.station("malchut")
    def malchut_station(ctx):
        s = ctx.get("summary")
        if not s:
            return True, None, "no summary"
        if re.search(r"[؀-ۿЀ-ӿ一-鿿]", s):
            return False, None, "summary carries letters of another script (model glitch)"
        kept_text = " ".join(c["claim"] for c in ctx.get("candidates") or [])
        bad = [t for t in summary_tokens(s) if t not in kept_text]
        if bad:
            return False, None, "summary names what no kept claim says: %s" % ", ".join(bad[:5])
        return True, None, "summary grounded"


def summary_tokens(s):
    """Every number, Latin word with a capital and transliterated Hebrew name (with geresh) in the summary."""
    toks = set(re.findall(r"\d+", s))
    toks |= set(re.findall(r"\b[A-Z][a-zA-Z]+\b", s))
    toks |= set(w.strip(".,;:()\"") for w in re.findall(r"[א-ת]+['׳][א-ת]+", s))
    return sorted(t for t in toks if t)


def _llm_summary(ctx, D):
    kept = [c["claim"] for c in sorted(ctx.get("candidates") or [], key=lambda c: 0 if c["verified"] else 1)][:8]
    if not kept:
        return None
    sys_p = ("סכם בעברית ב-2 עד 3 משפטים את התשובה לשאלה, אך ורק מתוך המשפטים שלמטה. אל תוסיף שום שם, מספר או "
             "עובדה שאינם כתובים בהם. בלי כותרות ובלי רשימות.")
    user = "שאלה: %s\nמשפטים:\n%s" % (ctx["q"], "\n".join("- " + k for k in kept))
    try:
        _, _, out = D.call_fleet([{"role": "system", "content": sys_p}, {"role": "user", "content": user}],
                                 max_tokens=220, temperature=0.1, timeout=60, where="malchut_summary")
        out = (out or "").strip()
        return out or None
    except Exception as e:
        ctx.klipa("malchut", "exception", "summary: %s" % e)
        return None


def _src_arm(seed):
    s = seed.get("source", "")
    if s.startswith("ddg"):
        return "ddg"
    if s.startswith("wiki-search"):
        return "wiki-search"
    if s.startswith("wikipedia-guess"):
        return "entities"
    if s.startswith("semanticscholar"):
        return "scholar"
    return "other"


def _src_of_reason(reason):
    r = reason or ""
    if not r.startswith("seed: "):
        return None
    return _src_arm({"source": r[6:]})


# ------------------------------------------------------------------ the entry point
def answer(question, max_pages=5, max_minutes=3.0, k_links=4, bonus=0.0, fresh_brain=None, keep_run_brain=None):
    D = _door()
    fresh = _env_flag("MIKO_FRESH_BRAIN") if fresh_brain is None else bool(fresh_brain)
    frozen = _env_flag("MIKO_FROZEN_MIND") and not fresh
    explore = not (fresh or frozen)
    home = (os.path.join(tempfile.gettempdir(), "miko-etz-fresh-%d" % os.getuid()) if fresh
            else os.path.join(state_dir(), "etz"))
    tree = get_tree(home)
    D._ENERGY["hook"] = lambda name, sec, where: tree.meter.remote(
        os.environ.get("MIKO_ENERGY_BACKEND", "standin-eran3"), sec)
    vessel = os.environ.get("MIKO_VESSEL") or None
    t0 = time.time()
    ctx = tree.run(question, vessel=vessel, explore=explore, raw_question=question,
                   opts={"max_pages": max_pages, "max_minutes": max_minutes, "k_links": k_links,
                         "fresh": fresh, "frozen": frozen,
                         "keep_run_brain": bool(keep_run_brain) if keep_run_brain is not None
                         else _env_flag("MIKO_KEEP_RUN_BRAIN")})
    D._ENERGY["hook"] = None
    Dh = ctx.get("door")
    joules = float(ctx.get("joules") or 0.0)
    jm = float(ctx.get("joules_measured") or 0.0)
    if Dh is None:                                 # the tree failed before the door opened: still answer honestly
        return {"question": question, "synthesis": ctx.get("answer"), "run_dir": None, "pages": [],
                "pages_read": 0, "elapsed_sec": round(time.time() - t0, 1), "brain": "none",
                "stopped_by": "tree", "etz_run": ctx.get("run")}
    # yesod, after the last igul: the self-grades go into the persistent TrustTable (merged under the mind lock)
    if explore and D._STATE.get("mind"):
        tt = ctx["_etz_table"]
        for arm, o in ctx.get("self_grades") or []:
            tt.update(arm, ctx.get("kind", "general"), o)
        gain = json.loads(json.dumps(ctx.get("_gain0") or {}))
        mids = [c for c in (ctx.get("crawl") or []) if c.get("vessel") == "middle"]
        if mids and ctx.get("p_after_middle") is not None:
            g = gain.setdefault("middle", [0.0, 0.0])
            g[0] += float(ctx["p_after_middle"])
            g[1] += 1.0
        if ctx.get("gain_measured_round") is not None:
            g = gain.setdefault("round", [0.0, 0.0])
            g[0] += float(ctx["gain_measured_round"])
            g[1] += 1.0
        traj = ctx.get("p_traj") or []
        for a, b in zip(traj, traj[1:]):
            if a < 1.0:
                g = gain.setdefault("page", [0.0, 0.0])
                g[0] += (b - a) / (1.0 - a)
                g[1] += 1.0
        D._STATE["mind_adds"] = {"etz_t": tt.t, "gain": gain}
        # the mind's base for the delta merge is what chochmah read
        m = D._STATE["mind"][0]
        m.base.setdefault("adds", {})
        m.base["adds"] = {"etz_t": ctx["_etz_t0"], "gain": ctx.get("_gain0") or {}}
    footer = ("\n\nאנרגיה לתשובה: %.0f J (%.0f J נמדד — LLM מרוחק, לוח GPU של eran3; השאר הערכת CPU) / "
              "energy per answer: %.0f J (%.0f J measured, rest CPU estimate)" % (joules, jm, joules, jm))
    synthesis = (ctx.get("answer") or "") + footer
    extra = {"etz_run": ctx.get("run"), "etz_kind": ctx.get("kind"), "etz_vessel": ctx.get("vessel"),
             "etz_rounds": ctx.get("round"), "etz_returns": ctx.get("returns"), "etz_climbs": ctx.get("climbs"),
             "etz_verdict": ctx.get("verdict"), "confidence_raw": ctx.get("confidence_raw"),
             "confidence": ctx.get("confidence"), "conf_shown": ctx.get("conf_shown"),
             "early_stop": bool(ctx.get("early_stop")), "crawl": ctx.get("crawl"),
             "p_traj": ctx.get("p_traj"), "court": ctx.get("court"), "machloket": ctx.get("machloket"),
             "joules": round(joules, 1), "joules_measured": round(jm, 1), "joules_source": ctx.get("joules_source"),
             "summary": ctx.get("summary"), "summary_dropped": ctx.get("summary_dropped"),
             "explore": explore, "frozen": frozen, "plan": ctx.get("plan"),
             "klipot_n": len(ctx.get("klipot") or []), "self_grades": ctx.get("self_grades")}
    D.log_event(Dh["run_dir"], "etz", **{k: v for k, v in extra.items() if k not in ("court",)})
    rep = D.door_finish(Dh, bonus, synthesis=synthesis, extra=extra)
    return rep


def feedback(run_id, outcome, source="exam"):
    """The graded closed loop (exam answer_hit, a user thumb). Refused by the kit for explore=False runs."""
    home = os.path.join(state_dir(), "etz")
    return get_tree(home).feedback(run_id, outcome, source)
