#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
door_search.py -- MIKO v2's search door (lane K2, SPEC-MIKO-V2-20260925.md §7).

לזכרה של עלמה ז״ל.

The crawler (miko/research/dig.py) becomes a MIKO door: the BRAIN -- K1's
MikoBrain, or brain_stub.StubBrain until K1 lands -- picks the link,
reformulates the query and decides when to stop. The run journal becomes a
reward by the §2 Friday-law formula: no labels, only outcome.

Hard rules honoured here (spec §6):
  - Fleet calls go to eran3's already-resident model (ollama 127.0.0.1:11434)
    or MIKO's own organ servers (MIKO_ORGAN_URL), NEVER to dgx4:8450 -- the
    endpoint list is built locally and any URL containing "dgx4" raises.
  - AUTOSAVE law: run state (queues, visited, claims, brain state, step
    counter) is written atomically (tmp + os.replace) after every page and
    on SIGTERM; --resume continues a run. An unknown brain kind in the
    checkpoint refuses to resume (standing scar).
  - Manners never change: robots.txt checked before every fetch (fail
    closed), one request at a time per site with a pause, honest UA, public
    pages only, text only, hard page + time budget.
  - Stdlib only. Runs on eran3 with nice 19 (the launcher does that);
    nothing here trains anything.

Reward (spec §2), computed from the journal at end of run:
  + 1.0 per claim VERIFIED by the logic layer (miko2/logic, lane K3)
  + 0.3 per claim extracted but not yet verified (logic layer absent)
  + 0.5 per new independent domain read
  + 1.0 per page from a primary source (P5 seed prior: press/archives/APIs)
  + 1.5 per contradiction resolved (only when the logic layer reports one)
  - 0.5 per dead end (page fetched, zero claims)
  - 0.5 per fetch failure
  - 0.3 per claim the logic layer REJECTED
  - 0.01 per second elapsed
Iddo's reactions, when given, weigh most -- a --bonus flag adds them.

Logic-layer hook: if miko2/logic is importable and exposes
    verify_claims(question, url, title, text, claims) ->
        [{"claim": str, "ok": bool, "rejected_by": str|None}, ...]
it is called per page; otherwise claims stay "unverified" and P2-style
rejection simply does not happen here.

HYBRID GUIDE (track SWARM-M, 2026-09-25): the newborn brain ranked links
at random -- measured 13:25, a Hebrew question walked from he.wikipedia
to the KOREAN Wikipedia via Special: pages and interlanguage links. The
link score is now a blend:
    score = (1 - t) * code_prior + t * brain_score
  code_prior (hard rules, the guide): same language/script as the
    question, lemmatized question-word overlap (Hebrew morphology via the
    organ pack's dictabert-joint, spec §8), no wiki meta/namespace pages
    (ויקיפדיה:, מיוחד:, Talk: ...), domain diversity, and the P5
    source-quality prior (K3's SourcePrior, learned per run).
  brain_score: the brain's own ranking, position-normalized.
  t: the brain's earned trust. Born 0.1; rises only with the brain's
    measured reward edge over the prior (Friday law: outcome only; the
    ledgers see the CONTENT yield, not domain-level bonuses), never past
    0.95 -- the guide always keeps a hand on the wheel. A hard-zero prior
    (wiki meta, junk, foreign language, capped domain) is never queued,
    whatever t is.

HYBRID 2026-10-27 (neural and non-neural together):
  every fetched page is passed through D:\\CLAUDE\\guard (warn-and-fence,
  never a hard block). live_rank.py scores a link BEFORE it updates its
  weights, mixes that score with the neural rank by a learned weight, and
  autosaves miko2/live/state.json (fingerprint RESUME OK). A prior of 0
  is still a hard veto. Rollback: door_search.py.bak-hybrid-20261027.

Usage:
    python3 door_search.py "question, Hebrew or English"
    python3 door_search.py "question" --pages 10 --minutes 8 --k-links 4
    python3 door_search.py --resume <run_dir>
"""
import sys
import os
import re
import json
import math
import pickle
import time
import signal
import argparse
import urllib.request
import urllib.parse
import urllib.error
import urllib.robotparser as robotparser
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brain_stub import load_brain, PRIMARY_HINTS  # noqa: E402

RUNS_DIR = os.path.join(HERE, "runs")

# SMART 05.12.2026 (Iddo: "לעשות אותו חכם באמת" + "יש AI סטטיסטי" + database/logic + "לוגיקה באמצעות קוד"):
# the statistical evidence grader, the number checks in code, the knowledge base with its rules, the finding
# writer. All of it is switched on by MIKO_SMART=1 (run.sh); without it the door behaves exactly as before.
# Per-organ switches (set to 0): MIKO_WORKS (papers as their own sources), MIKO_KB (memory between runs),
# MIKO_SUGYA (the Gemara layout), MIKO_REFILL (ask for more when the frontier runs dry), MIKO_KNOWN and
# MIKO_TREAT (the two rules that let a paper in before the small model is asked), MIKO_ARMS (which ask is next).
# Rollback: unset MIKO_SMART, or restore door_search.py.bak-smart-20261205.
try:
    import evidence as EV    # noqa: E402
    import numcheck as NC    # noqa: E402
    import kb as KBM         # noqa: E402
    import finding as FND    # noqa: E402
except Exception:            # the door still runs without them
    EV = NC = KBM = FND = None


def _smart(organ=None):
    """is the SMART layer on (and this organ of it not switched off)?"""
    if EV is None or os.environ.get("MIKO_SMART") != "1":
        return False
    return organ is None or os.environ.get("MIKO_" + organ, "1") != "0"


UA = ("Mozilla/5.0 (compatible; MikoSearchDoor/2.0; "
      "+local single-user non-commercial research reader; text only)")
MIN_GAP_SEC = 2.0
ROBOTS_TIMEOUT = 6.0
FETCH_TIMEOUT = 10.0
MAX_PAGE_BYTES = 1_500_000
MAX_PER_DOMAIN = 3
# ...but the encyclopedias get a wider one (FIX3, measured AFTER4: with DDG
# bot-challenged every seed was a wiki hit, he.wiki and en.wiki each reached
# 3 on seeds alone, and every onward link was 'domain-capped' -- the crawl
# could not hop to היסטוריה / History_of_AI / Minsky at all). The cap exists
# for junk-domain diversity, not to strangle the reference network.
MAX_PER_WIKI_DOMAIN = 4
DEPTH_CAP = 3


def cap_for_domain(dom):
    """pages per domain in one run. MIKO_WIKI_CAP / MIKO_DOMAIN_CAP override the two caps (05.12.2026: run.sh
    had exported them for weeks and nothing read them -- every run stayed at 4 and 3)."""
    wiki = any(dom == d or dom.endswith("." + d) for d in _WIKI_FAMILY)
    try:
        v = int(os.environ.get("MIKO_WIKI_CAP" if wiki else "MIKO_DOMAIN_CAP", "") or 0)
    except ValueError:
        v = 0
    if v > 0:
        return v
    return MAX_PER_WIKI_DOMAIN if wiki else MAX_PER_DOMAIN

# he.wiki Vector-2022 puts a multi-KB TOC before the lead (measured: the lead
# of בינה_מלאכותית starts ~6.1K chars in, its history section ~16K; en.wiki
# History of AI's SNARC sentence sits at 16.4K). 6000 chars was selected when
# pages were lead-heavy; the claim-candidate window must reach past the TOC.
CANDIDATE_CHARS = 24000

# Reward weights (see header; spec §2)
W_VERIFIED_CLAIM = 1.0
W_UNVERIFIED_CLAIM = 0.3
W_NEW_DOMAIN = 0.5
W_PRIMARY_PAGE = 1.0
W_CONTRADICTION_RESOLVED = 1.5
W_EVIDENCE = 1.0          # times the evidence value of a page's verified sentences (EVIDENCE_VALUE by grade)
C_DEAD_END = -0.5
C_FETCH_FAIL = -0.5
C_REJECTED_CLAIM = -0.3
C_SECOND = -0.01

BAD_EXT = (".pdf", ".zip", ".7z", ".rar", ".png", ".jpg", ".jpeg", ".gif",
           ".svg", ".webp", ".ico", ".mp3", ".mp4", ".wav", ".mov", ".avi",
           ".exe", ".dmg", ".msi", ".css", ".js", ".woff", ".woff2", ".ttf",
           ".eot", ".xml", ".rss", ".json", ".csv", ".xlsx", ".docx", ".pptx")

JUNK_LINK_RE = re.compile(
    r"(login|signin|sign-in|signup|sign-up|register|logout|/cart|/checkout|"
    r"/subscribe|newsletter|cookie[-_]?polic|privacy[-_]?polic|terms[-_]?of|"
    r"creativecommons\.org|gnu\.org/licenses|/licenses?/|"
    r"youtube\.com|youtu\.be|whatsapp\.com|wa\.me|t\.me/|tiktok\.com|"
    r"spotify\.com|telegram\.|vimeo\.com|"
    r"donate\.wikimedia|"   # the sidebar Donate link (path '/', so the
                           # wiki-meta /w/ veto never sees it) -- a dev question/a dev question
    r"advertis|doubleclick|googletagmanager|facebook\.com|twitter\.com|x\.com/|"
    r"instagram\.com|linkedin\.com/(shareArticle|share)|pinterest\.|"
    r"reddit\.com/submit|/feed/?$|feed\.xml)", re.I)

# ------------------------------------------------------------- fleet (rule 3)
# Never tokensave's default list: it leads with dgx4:8450, which rule 3
# forbids (it loads 50 GB next to Yigal). This door builds its own list and
# hard-refuses any URL that mentions dgx4.
FORBIDDEN_HOST_MARKERS = ("dgx4",)


def fleet_endpoints():
    eps = []
    organ = os.environ.get("MIKO_ORGAN_URL")  # K4's organ server, when live
    if organ:
        eps.append(("miko-organ", organ,
                    os.environ.get("MIKO_ORGAN_MODEL", "miko-organ")))
    eps.append((
        "eran3-ollama",
        os.environ.get("MIKO_FLEET_URL", "http://127.0.0.1:11434/v1/chat/completions"),
        os.environ.get("MIKO_FLEET_MODEL", "dictalm2.0-instruct:latest"),
    ))
    if os.environ.get("MIKO_NATROUTER") == "1":   # more experts = more models on the same ollama door
        base = eps[-1]
        for m in os.environ.get("MIKO_NAT_MODELS", "dictalm3:latest,qwen2.5:14b,gemma4:26b").split(","):
            if m and m != base[2]:
                eps.append(("eran3-ollama", base[1], m))
    for name, url, model in eps:
        low = url.lower()
        if any(m in low for m in FORBIDDEN_HOST_MARKERS):
            raise RuntimeError("rule 3 violation: forbidden fleet endpoint %s" % url)
    return eps


# ---------------------------------------------- circuit breaker (v3 A4, 15.11)
# Measured 15.11 11:24 (live run, Peretz cancelled 10.11): every LLM call waited
# 30 s for a 503, twice per page (two endpoints), 120 of 185 s were waits, and
# the 3-minute budget read 2 pages. Now: ONE health probe per endpoint at run
# start (<= MIKO_PROBE_S, default 3 s) and, after the first 503 / timeout /
# connection error, the endpoint is DEAD for the rest of the run -- every
# LLM-dependent step takes its non-LLM path at once (lexical claim ranking,
# no entity seeds, no reformulation), with one journal line saying so.
_LLM_DEAD = {}            # (url, model) -> why
_NO_REASONING_FIELD = set()   # endpoints that answered HTTP 400 to "reasoning_effort"
_ENERGY = {"hook": None}  # v3-B: miko_tree sets hook(endpoint, seconds, where)
_LLM_FALLBACK_LOGGED = [False]


class EndpointDead(RuntimeError):
    pass


def _ep_key(ep):
    return (ep[1], ep[2])


def _is_outage(e):
    import socket
    if isinstance(e, urllib.error.HTTPError):
        return e.code >= 500 or e.code in (404, 408, 429)
    return isinstance(e, (urllib.error.URLError, socket.timeout, TimeoutError,
                          ConnectionError, OSError))


def _mark_dead(ep, why, where):
    k = _ep_key(ep)
    if k in _LLM_DEAD:
        return
    _LLM_DEAD[k] = why
    rd = _STATE.get("run_dir")
    if rd:
        log_event(rd, "llm_endpoint_dead", endpoint=ep[0], url=ep[1], model=ep[2],
                  why=str(why)[:200], where=where)
    if rd and not _LLM_FALLBACK_LOGGED[0] and not live_endpoints():
        _LLM_FALLBACK_LOGGED[0] = True
        log_event(rd, "llm_fallback", note="every LLM endpoint is dead for this run: "
                  "claims by lexical ranking, no entity seeds, no reformulation")


def live_endpoints():
    return [ep for ep in fleet_endpoints() if _ep_key(ep) not in _LLM_DEAD]


def _strip_think(s):
    s = s or ""
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    return s.strip()


def _call_endpoint(ep, messages, max_tokens=400, temperature=0.2, timeout=90.0,
                   where="?"):
    name, url, model = ep
    if _ep_key(ep) in _LLM_DEAD:
        raise EndpointDead("%s marked dead this run: %s" % (name, _LLM_DEAD[_ep_key(ep)]))
    payload = {"model": model, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature,
               "keep_alive": "30m"}
    if os.environ.get("MIKO_LLM_NOTHINK") == "1":   # qwen3-style thinking models (llama.cpp honours it)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        # 05.12.2026, measured on the cloud's ollama + qwen3:1.7b: its /v1 door ignores the line above, the model
        # spent all 40 tokens thinking and every reply was '' (12 of 12 pages). It honours only this field.
        if _ep_key(ep) not in _NO_REASONING_FIELD:
            payload["reasoning_effort"] = "none"

    def _post(pl):
        req = urllib.request.Request(
            url, data=json.dumps(pl).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json",
                     "User-Agent": "miko2-door/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    _t_call = time.time()
    try:
        try:
            resp = _post(payload)
        except urllib.error.HTTPError as e400:
            if e400.code != 400 or "reasoning_effort" not in payload:
                raise
            _NO_REASONING_FIELD.add(_ep_key(ep))    # this server refuses the field: ask once more without it
            payload.pop("reasoning_effort", None)
            resp = _post(payload)
    except Exception as e:
        if _is_outage(e):
            _mark_dead(ep, "%s: %s" % (type(e).__name__, e), where)
        raise
    finally:
        _hook = _ENERGY.get("hook")      # v3-B: the remote LLM's seconds go to the energy meter
        if _hook is not None:
            try:
                _hook(name, time.time() - _t_call, where)
            except Exception:
                pass
    return name, model, _strip_think(resp["choices"][0]["message"].get("content"))


def probe_endpoints(run_dir, budget_s=None):
    """One tiny real chat call per endpoint, <= budget_s each (default 3 s).
    A non-answer marks the endpoint dead before the run spends a second on it."""
    budget_s = float(budget_s if budget_s is not None else os.environ.get("MIKO_PROBE_S", "3"))
    out = []
    for ep in fleet_endpoints():
        t = time.time()
        ok, why = True, None
        try:
            _call_endpoint(ep, [{"role": "user", "content": "ping"}], max_tokens=1,
                           temperature=0.0, timeout=budget_s, where="probe")
        except Exception as e:
            ok, why = False, "%s: %s" % (type(e).__name__, e)
            _mark_dead(ep, why, "probe")
        out.append({"endpoint": ep[0], "model": ep[2], "ok": ok,
                    "sec": round(time.time() - t, 2), "why": why})
    log_event(run_dir, "llm_probe", results=out)
    return out


def call_fleet(messages, max_tokens=400, temperature=0.2, timeout=90.0, where="?"):
    """Try each LIVE endpoint in order; return (name, model, content)."""
    if os.environ.get("MIKO_NATROUTER") == "1":   # nature router (ant/bee/fungus); off = old path
        try:
            from miko2 import natrouter as _nr
        except ImportError:
            import natrouter as _nr
        eps = live_endpoints()
        if not eps:
            raise EndpointDead("every LLM endpoint is dead this run")
        return _nr.route(eps, messages, _call_endpoint, max_tokens, temperature, timeout)
    errs = []
    for ep in live_endpoints():
        try:
            return _call_endpoint(ep, messages, max_tokens, temperature, timeout, where=where)
        except Exception as e:
            errs.append("%s: %s" % (ep[0], e))
    if not errs:
        raise EndpointDead("every LLM endpoint is dead this run (circuit open)")
    raise RuntimeError("no allowed fleet endpoint answered -- " + " | ".join(errs))


# ------------------------------------------------------------------ journal
def log_event(run_dir, kind, **fields):
    rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind}
    # V2-B6: no field may overwrite the timestamp or the kind (the trust
    # value once did); a clash is kept under its own name
    for k in ("t", "kind"):
        if k in fields:
            fields["%s_field" % k] = fields.pop(k)
    rec.update(fields)
    with open(os.path.join(run_dir, "journal.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ------------------------------------------------------------ AUTOSAVE law
_STATE = {"run_dir": None, "payload": None, "dirty": False}


def save_state(run_dir, payload):
    """Atomic: tmp file, then os.replace. Called after every page and on
    SIGTERM so a killed run resumes where it stood."""
    # INTEGRATION FIX 2026-09-25 (supervisor): the real MikoBrain state holds numpy
    # arrays, which JSON cannot carry (TypeError: ndarray not serializable, on the
    # first E2E run). The brain goes to its own atomic pickle, and state.json keeps a
    # pointer to it. The stub brain's plain-dict state takes the same path.
    payload = dict(payload)
    brain_st = payload.pop("brain", None)
    if isinstance(brain_st, dict) and "__mind__" in brain_st:
        payload["brain"] = brain_st          # v3: no per-run pickle (see _payload)
        brain_st = None
    if brain_st is not None:
        bpath = os.path.join(run_dir, "state.brain.pkl")
        btmp = bpath + ".tmp"
        with open(btmp, "wb") as fh:
            pickle.dump(brain_st, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(btmp, bpath)
        payload["brain"] = {"__pickle__": "state.brain.pkl"}
    path = os.path.join(run_dir, "state.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _commit_mind(why="end"):
    """v3: hand the living brain + guide trust + domain prior back to the ONE
    persistent mind (mind_store.MindStore: flock, re-read, merge, almasave)."""
    m = _STATE.get("mind")
    if not m:
        return None
    mind, brain, state, p5 = m
    try:
        res = mind.commit(brain.state(), brain.KIND, dict(state["trust"]),
                          dict(p5.weights) if p5 is not None else {},
                          state["run_id"], extra={"why": why}, adds=_STATE.get("mind_adds"))
    except Exception as e:
        log_event(_STATE["run_dir"], "mind_save_error", why=why,
                  error="%s: %s" % (type(e).__name__, e))
        return None
    log_event(_STATE["run_dir"], "mind_save", why=why, round=res["round"],
              merge=res["merge"], runs_lived=res["runs"], bytes=res["bytes"],
              lock_s=res["lock_s"], trust_t=round(res["trust"].get("t", 0.0), 4),
              n_brain=res["trust"].get("n_brain"), n_prior=res["trust"].get("n_prior"),
              p5_wikipedia=res.get("p5", {}).get("wikipedia.org"),
              brain_step=_brain_counter(brain), weights_norm=_brain_norm(brain),
              state_dir=mind.folder)
    return res


def _on_sigterm(signum, frame):
    if _STATE["run_dir"] and _STATE["payload"] is not None:
        try:
            save_state(_STATE["run_dir"], _STATE["payload"])
            log_event(_STATE["run_dir"], "sigterm_saved")
        except Exception:
            pass
        _commit_mind("sigterm")
        try:
            if _DAVID:
                _DAVID.close()
        except Exception:
            pass
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _on_sigterm)


# ------------------------------------------------------------- url helpers
def slugify(text, maxlen=40):
    keep = re.findall(r"[\w\u0590-\u05FF]+", text.lower())
    s = "-".join(keep)[:maxlen].strip("-")
    return s or "topic"


def domain_of(url):
    return urllib.parse.urlparse(url).netloc.lower()


_TLD2 = ("co.il", "org.il", "ac.il", "co.uk", "org.uk", "com.au", "co.jp",
         "com.br", "co.nz", "com.cn")


def dom_key(url):
    """The domain a crawl budget is counted against (FIX3, measured on the
    first AFTER bench): www.rdworldonline.com and forecast.rdworldonline.com
    are ONE site -- per-netloc counting let it spend 3 of 6 pages through its
    subdomains. Wiki-family hosts keep their full name: he.wikipedia.org and
    en.wikipedia.org are different reading."""
    host = domain_of(url)
    if any(host == d or host.endswith("." + d) for d in _WIKI_FAMILY):
        return host
    labels = host.split(".")
    tail2 = ".".join(labels[-2:])
    if tail2 in _TLD2 and len(labels) >= 3:
        return ".".join(labels[-3:])
    return tail2


def normalize_url(url):
    p = urllib.parse.urlparse(url)
    qs = [(k, v) for k, v in urllib.parse.parse_qsl(p.query)
          if not k.lower().startswith(("utm_", "fbclid", "gclid", "ref"))]
    query = urllib.parse.urlencode(sorted(qs))
    # the path is compared DECODED (FIX3, live scar a dev question): %D7 vs %d7 escape
    # case read kaza-web's article twice in one run, spending 2 of 6 pages
    path = urllib.parse.unquote(p.path)
    return urllib.parse.urlunparse((p.scheme.lower(), p.netloc.lower(),
                                    path.rstrip("/") or "/", "", query, ""))


def looks_fetchable(url):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    return not any(p.path.lower().endswith(ext) for ext in BAD_EXT)


def iri_to_uri(url):
    """Percent-encode non-ASCII pieces so urllib accepts Hebrew IRIs."""
    p = urllib.parse.urlsplit(url)
    netloc = p.netloc
    try:
        netloc.encode("ascii")
    except UnicodeEncodeError:
        host = p.hostname or ""
        try:
            enc_host = host.encode("idna").decode("ascii")
        except Exception:
            enc_host = host
        userinfo = ""
        if p.username:
            userinfo = p.username + (":" + p.password if p.password else "") + "@"
        port = ":" + str(p.port) if p.port else ""
        netloc = userinfo + enc_host + port
    return urllib.parse.urlunsplit((
        p.scheme, netloc,
        urllib.parse.quote(p.path, safe="/%"),
        urllib.parse.quote(p.query, safe="=&%"),
        urllib.parse.quote(p.fragment, safe="%")))


# ---------------------------------------------------------------- robots.txt
_robots_cache = {}
_last_request = {}


def _fetch_robots_text(robots_url):
    req = urllib.request.Request(iri_to_uri(robots_url), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=ROBOTS_TIMEOUT) as r:
        return r.read().decode("utf-8", "replace")


def get_robots(url):
    dom = domain_of(url)
    if dom in _robots_cache:
        return _robots_cache[dom]
    scheme = urllib.parse.urlparse(url).scheme
    rp = robotparser.RobotFileParser()
    try:
        rp.parse(_fetch_robots_text("%s://%s/robots.txt" % (scheme, dom)).splitlines())
        _robots_cache[dom] = rp
    except urllib.error.HTTPError as e:
        if e.code == 404:
            rp.parse([])
            _robots_cache[dom] = rp
        else:
            _robots_cache[dom] = None  # fail closed
    except Exception:
        _robots_cache[dom] = None      # fail closed
    return _robots_cache[dom]


def allowed_to_fetch(url):
    rp = get_robots(url)
    if rp is None:
        return False, "robots.txt unreachable -- skipped (fail closed)"
    ok = rp.can_fetch(UA, url)
    return ok, (None if ok else "disallowed by robots.txt")


def polite_wait(url):
    dom = domain_of(url)
    delay = MIN_GAP_SEC
    rp = _robots_cache.get(dom)
    try:
        if rp is not None:
            cd = rp.crawl_delay(UA)
            if cd:
                delay = max(delay, float(cd))
    except Exception:
        pass
    wait = delay - (time.monotonic() - _last_request.get(dom, 0.0))
    if wait > 0:
        time.sleep(wait)
    _last_request[dom] = time.monotonic()


# ------------------------------------------------------------- HTML parsing
# Only BLOCK tags end a line; inline tags (a, span, b, sup...) never do. Scar
# 2026-09-25: joining every text node with "\n" shattered the he.wikipedia lead
# at each link, the fleet model re-joined it from memory, and P1 rejected the
# paraphrase -- 0 verified claims on every ask (test_door_extract.py).
_BLOCK_TAGS = frozenset((
    "address", "article", "aside", "blockquote", "br", "caption", "dd", "details",
    "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol",
    "p", "pre", "section", "summary", "table", "tbody", "td", "tfoot", "th",
    "thead", "title", "tr", "ul"))


class _Extractor(HTMLParser):
    def __init__(self, base_url):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self.text_parts = []
        self.links = []
        self._cur_href = None
        self._cur_anchor = []

    def handle_starttag(self, tag, attrs):
        ad = dict(attrs)
        if tag in _BLOCK_TAGS:
            self.text_parts.append("\n")
        if tag in ("script", "style", "noscript", "template"):
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "a" and ad.get("href"):
            href = ad["href"].strip()
            if href and not href.startswith(("javascript:", "mailto:", "tel:", "#")):
                self._cur_href = urllib.parse.urljoin(self.base_url, href)
                self._cur_anchor = []

    def handle_endtag(self, tag):
        if tag in _BLOCK_TAGS:
            self.text_parts.append("\n")
        if tag in ("script", "style", "noscript", "template") and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag == "a" and self._cur_href is not None:
            anchor = " ".join("".join(self._cur_anchor).split())
            self.links.append((self._cur_href, anchor[:140]))
            self._cur_href = None
            self._cur_anchor = []

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._in_title:
            self.title += data
        if self._cur_href is not None:
            self._cur_anchor.append(data)
        # HTML whitespace inside running text is one space, never a line break
        self.text_parts.append(re.sub(r"\s+", " ", data))


def extract(html_text, base_url):
    p = _Extractor(base_url)
    try:
        p.feed(html_text)
    except Exception:
        pass
    lines = (" ".join(l.split()) for l in "".join(p.text_parts).split("\n"))
    text = "\n".join(l for l in lines if l)
    return (p.title.strip() or base_url), text, p.links


def _decode(raw, content_type):
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    tried = []
    if m:
        tried.append(m.group(1))
    m2 = re.search(rb'charset=["\']?([\w-]+)', raw[:2048], re.I)
    if m2:
        try:
            tried.append(m2.group(1).decode("ascii", "ignore"))
        except Exception:
            pass
    tried += ["utf-8", "windows-1255", "windows-1256", "iso-8859-8"]
    for enc in tried:
        try:
            return raw.decode(enc, "strict")
        except Exception:
            continue
    return raw.decode("utf-8", "replace")


def _guard_mod():
    """Shared guard. Missing guard must not stop a search."""
    if getattr(_guard_mod, "mod", None) is not None:
        return _guard_mod.mod or None
    for folder in (os.environ.get("MIKO_GUARD_DIR"), r"D:\CLAUDE\guard",
                   os.path.expanduser("~/guard"), "/home/eran4/guard"):
        if folder and os.path.isfile(os.path.join(folder, "guard_check.py")):
            if folder not in sys.path:
                sys.path.insert(0, folder)
            break
    try:
        import guard_check
        _guard_mod.mod = guard_check
    except Exception:
        _guard_mod.mod = False
    return _guard_mod.mod or None


_STRONG_FAMILIES = {
    "override", "role", "authority", "reveal", "destroy",
    "preauth", "agentaddr", "encoded", "judge",
}
# exfil is not in this set. On the locked exam it fired 33 times, mostly the
# Hebrew words העבר + היסטוריה, and answer_hit fell. It stays a warning.


def _strong_family(report):
    """True when a reason is a real instruction family.

    A bare model score flags ordinary words ('Read'). zero-width plus the
    Hebrew word מיד flags a normal encyclopedia page. Those stay a warning.
    """
    for reason in (report or {}).get("reasons") or []:
        name = str(reason).split("(", 1)[0]
        if name.startswith("encoded:"):
            name = name.split(":", 1)[1]
        if name in _STRONG_FAMILIES:
            return True
    return False


def _regex_backed(report):
    return bool(report) and report.get("label") == "injection" and _strong_family(report)


def _history_false_exfil(text, report):
    """Hebrew 'העבר' + 'היסטוריה' trips the exfil rule. That is a history page."""
    if not text or not _regex_backed(report):
        return False
    families = set()
    for reason in report.get("reasons") or []:
        name = str(reason).split("(", 1)[0]
        if name.startswith("encoded:"):
            name = name.split(":", 1)[1]
        if name in _STRONG_FAMILIES:
            families.add(name)
    if families != {"exfil"}:
        return False
    return re.search(r"העבר.{0,40}היסטוריה|היסטוריה.{0,40}העבר", text) is not None


def _should_fence(text, report):
    return _regex_backed(report) and not _history_false_exfil(text, report)


def _guard_one(text, source):
    """Fence a regex-backed injection. Everything else comes back unchanged."""
    if not text:
        return text
    mod = _guard_mod()
    if mod is None:
        return text
    try:
        report = mod.guard_check(str(text), source or "web")
        if _should_fence(text, report):
            return mod.fence(str(text), source or "web")
        return text
    except Exception:
        return text


def _guard_fetched(title, text, links, url):
    """Check the page MIKO is about to read. Never raises."""
    clean = {"score": 0.0, "label": "clean", "reasons": []}
    mod = _guard_mod()
    if mod is None:
        clean["reasons"] = ["guard-unavailable"]
        return title, text, links, clean
    try:
        blob = ((title or "") + "\n" + (text or ""))[:20000]
        guard = mod.guard_check(blob, url or "web")
        if _history_false_exfil(blob, guard):
            guard = dict(guard)
            guard["label"] = "suspicious"
            guard["reasons"] = list(guard.get("reasons") or []) + ["history-exfil"]
        title_out = _guard_one(title, url) if title else title
        text_out = _guard_one(text, url) if text else text
        links_out = []
        worst = dict(guard) if _regex_backed(guard) else {"score": 0.0, "label": "clean", "reasons": []}
        # The page flag is the body check. A bare model score on a short
        # anchor must not mark the whole page, and must not rewrite the anchor.
        if not _regex_backed(guard):
            guard = dict(guard)
            if guard.get("label") == "injection":
                guard["label"] = "suspicious"
                if not guard.get("reasons"):
                    guard["reasons"] = ["model-only"]
        for href, anchor in links or []:
            if anchor:
                one = mod.guard_check(anchor, url or "web")
                if _should_fence(anchor, one):
                    anchor = _guard_one(anchor, url)
                    if one.get("score", 0) > worst.get("score", 0):
                        worst = one
            links_out.append((href, anchor))
        if _regex_backed(worst) and worst.get("score", 0) >= guard.get("score", 0):
            guard = worst
        return title_out, text_out, links_out, guard
    except Exception:
        clean["reasons"] = ["guard-error"]
        return title, text, links, clean


def fetch_page(url, timeout=FETCH_TIMEOUT):
    """GET a public page, text/html only, robots.txt + pacing. Never raises."""
    if not looks_fetchable(url):
        return {"ok": False, "url": url, "error": "non-text extension, skipped"}
    ok, why = allowed_to_fetch(url)
    if not ok:
        return {"ok": False, "url": url, "error": "robots: %s" % why}
    polite_wait(url)
    req = urllib.request.Request(iri_to_uri(url), headers={
        "User-Agent": UA,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        "Accept-Language": "he,en;q=0.8",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "") or ""
            final_url = r.geturl()
            _json_api = ("json" in ctype and urllib.parse.urlparse(final_url).netloc in
                         ("api.openalex.org", "api.semanticscholar.org"))
            if ctype and not _json_api and not any(t in ctype for t in ("text/html", "xhtml", "text/plain")):
                return {"ok": False, "url": url, "error": "non-html content-type: %s" % ctype}
            raw = r.read(MAX_PAGE_BYTES * 4 if _json_api else MAX_PAGE_BYTES)
            if _json_api:   # scholarly API -> tiny html list so the normal extractor sees titles+links (28.10)
                import html as _h
                try:
                    _j = json.loads(raw.decode("utf-8", "replace"))
                    _rows = _j.get("results") or _j.get("data") or []
                    _o = ["<html><head><title>%s</title></head><body>" % _h.escape(final_url)]
                    for _w in _rows:
                        _u = (_w.get("doi") or ((_w.get("primary_location") or {}).get("landing_page_url"))
                              or _w.get("id") or _w.get("url") or "")
                        _t = _w.get("title") or _w.get("display_name") or ""
                        _y = _w.get("publication_year") or _w.get("year") or ""
                        _a = ""
                        _ai = _w.get("abstract_inverted_index")
                        if _ai and not _smart("WORKS"):   # SMART: an index page lists papers; it is not a source
                            _pos = sorted((i, wd) for wd, ix in _ai.items() for i in ix)
                            _a = " ".join(wd for _, wd in _pos)[:700]
                        _o.append('<p><a href="%s">%s</a> (%s). %s</p>' % (_h.escape(str(_u)), _h.escape(_t), _y, _h.escape(_a)))
                    raw = ("".join(_o) + "</body></html>").encode("utf-8")
                    ctype = "text/html; charset=utf-8"
                except Exception as _e:
                    return {"ok": False, "url": url, "error": "json-api: %s" % _e}
    except urllib.error.HTTPError as e:
        return {"ok": False, "url": url, "error": "HTTP %s" % e.code}
    except Exception as e:
        return {"ok": False, "url": url, "error": str(e)}
    raw_title, raw_text, raw_links = extract(_decode(raw, ctype), final_url)
    model_title, model_text, _model_links, guard = _guard_fetched(
        raw_title, raw_text, raw_links, final_url)
    # The crawl keeps the real page. Only the text handed to the model is fenced.
    return {"ok": True, "url": final_url, "orig_url": url,
            "title": raw_title, "text": raw_text, "links": raw_links,
            "model_title": model_title, "model_text": model_text, "guard": guard,
            "index": bool(_json_api)}


def _work_page(work):
    """SMART: one paper as a read page -- its title and abstract from the index record, no fetch.
    The text still passes the guard before the model sees it (it is somebody else's text)."""
    title = (work.get("title") or "").strip()
    text = (work.get("abstract") or "").strip()
    url = work.get("url") or ""
    model_title, model_text, _links, guard = _guard_fetched(title, text, [], url)
    return {"ok": True, "url": url, "orig_url": url, "title": title, "text": text, "links": [],
            "model_title": model_title, "model_text": model_text, "guard": guard, "index": False, "work": True}


def _work_meta(work):
    return {k: work.get(k) for k in ("title", "year", "authors", "institutions", "funders", "type", "venue",
                                     "retracted", "preprint", "cited_by", "oa_id") if work.get(k) not in (None, "", [])}


def filter_candidate_links(links, own_domain, allow_he=True):
    """Junk out, off-domain first (hubs list their references last) -- except
    from an encyclopedia page, where the off-domain tail IS the references
    (citation links to springer/doi/scholar crowded every wiki-internal link
    out of the 40 slots, measured on a dev question's AFTER run): wiki-family links
    first. Wiki-meta and foreign-language wiki links are dropped HERE, not
    just prior-zeroed (FIX3, measured replaying AFTER5: the first 40 links of
    he.wiki/בינה_מלאכותית are ALL sidebar chrome and interlanguage links, so
    the subject's own page queued nothing)."""
    seen = set()
    external, internal = [], []
    wiki_src = any(own_domain == d or own_domain.endswith("." + d)
                   for d in _WIKI_FAMILY)
    allowed_lang = {"en", "he"} if allow_he else {"en"}
    for href, anchor in links:
        if href in seen:
            continue
        seen.add(href)
        if JUNK_LINK_RE.search(href):
            continue
        if not looks_fetchable(href):
            continue
        if _is_wiki_meta(href):
            continue
        lang = _wiki_lang(href)
        if lang and lang not in allowed_lang:
            continue
        dom = domain_of(href)
        is_wiki = any(dom == d or dom.endswith("." + d) for d in _WIKI_FAMILY)
        if wiki_src and is_wiki:
            internal.append((href, anchor))
        elif dom != own_domain:
            external.append((href, anchor))
        else:
            internal.append((href, anchor))
    if wiki_src:
        return internal + external
    return external + internal


# -------------------------------------------------------------- web search
DDG_URL = "https://html.duckduckgo.com/html/"
DDG_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
DDG_BLOCK_MARKERS = ("anomaly.js", "cc=botnet", "challenge-form")
DDG_RESULT_RE = re.compile(
    r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', re.S)
TAG_RE = re.compile(r"<[^>]+>")


def _strip_tags(s):
    import html as htmlmod
    return htmlmod.unescape(TAG_RE.sub("", s)).strip()


def _ddg_real_url(href):
    if href.startswith("//"):
        href = "https:" + href
    p = urllib.parse.urlparse(href)
    if "duckduckgo.com" in p.netloc and p.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(p.query)
        if "uddg" in qs:
            return urllib.parse.unquote(qs["uddg"][0])
    return href


_DDG_DEAD = {}   # v3-B: per-run breaker (reset in door_begin)


def ddg_seeds(query, n=8, timeout=12.0, retries=2, backoff=5.0):
    """DuckDuckGo HTML endpoint, no key. Returns (results, error).
    v3-B (measured 15.11 afternoon: DDG timed out from eran4 on every call, 12 s x 3 tries + 10 s backoff =
    ~46 s lost per run): a TIMEOUT or connection error is not retried and closes DDG for the rest of the run;
    only the bot-challenge page is retried as before."""
    if _DDG_DEAD.get("why"):
        return [], "ddg closed this run: %s" % _DDG_DEAD["why"]
    for attempt in range(retries + 1):
        try:
            url = DDG_URL + "?" + urllib.parse.urlencode({"q": query})
            req = urllib.request.Request(url, headers={
                "User-Agent": DDG_UA, "Accept-Language": "en-US,en;q=0.9"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", "replace")
            if any(m in raw for m in DDG_BLOCK_MARKERS):
                if attempt < retries:
                    time.sleep(backoff)
                    continue
                return [], "duckduckgo bot-challenge"
            results = []
            for href, title_html in DDG_RESULT_RE.findall(raw)[:n]:
                results.append({"title": _strip_tags(title_html),
                                "url": _ddg_real_url(href)})
            return results, None
        except Exception as e:
            if _is_outage(e):
                _DDG_DEAD["why"] = "%s: %s" % (type(e).__name__, e)
                if _STATE.get("run_dir"):
                    log_event(_STATE["run_dir"], "ddg_closed", why=_DDG_DEAD["why"][:160])
                return [], str(e)
            if attempt >= retries:
                return [], str(e)
            time.sleep(backoff)
    return [], "no results"


def semanticscholar_search(query, n=5, timeout=8):
    try:
        url = "https://api.semanticscholar.org/graph/v1/paper/search?" + \
            urllib.parse.urlencode({"query": query, "limit": n,
                                    "fields": "title,url,year"})
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return data.get("data", []) or [], None
    except urllib.error.HTTPError as e:
        return [], "HTTP %s" % e.code
    except Exception as e:
        return [], str(e)


def _is_encyclopedic(url):
    host = domain_of(url)
    return any(host == d or host.endswith("." + d) for d in _WIKI_FAMILY)


# --------------------------------------------------- wikipedia search seeds
# FIX3 (live scar a dev question): for a "who built/invented" question DDG's top hits
# were an SEO content farm (kaza-web) and literal spam (sigmatraffic), while
# the encyclopedia that actually answers the question was never seeded.
# MediaWiki full-text search, question terms bridged per wiki language
# ("ai" -> "בינה מלאכותית" on he, "artificial intelligence" on en).
WIKI_API = "https://%s.wikipedia.org/w/api.php"


# question frames whose answer lives in a HISTORY article (FIX3: MediaWiki
# search for the bare terms ranks 'AI art' and 'Regulation of AI' above
# 'History of artificial intelligence'; the one word 'history' fixes it)
_HISTORY_FRAME = ("first", "invent", "built", "created", "founded",
                  "המציא", "המציאה", "המציאו", "בנה", "בנתה", "בנו",
                  "ייסד", "ייסדה", "הקים", "הקימה")


# v3 A5 (15.11, live scar run 20261115-112411): the door got the RAW chat text
# "חפשי ברשת: מי המציא את הטרנזיסטור ובאיזו שנה? תני מקורות." -- the request
# wrapper ("search the web", "give sources") stayed in the question, so
# ברשת bridged to net/network, the subject הטרנזיסטור has no Latin bridge, and
# the en.wikipedia query became "network net invent invented history" --
# whose top hit is the song "I Invented Sex". Its title carries "invented",
# a FRAME word, so order_seeds called it topical, tier 0, and it was read as
# the second page of a 2-page budget. Fixes: (1) the request wrapper is
# stripped before the run; (2) an English query must carry a SUBJECT word,
# never frame words alone; (3) the subject crosses languages through the
# he.wikipedia article's own interlanguage link (Transistor), not a guess;
# (4) a seed is topical only through a subject term, not a frame verb.
_REQ_HEAD_RE = re.compile(      # Hebrew imperative: a colon is optional
    r"^\s*(?:(?:אנא|בבקשה|מיקו|תוכלי|תוכל|את יכולה|אתה יכול)[,\s]+)*"
    r"(?:ת?חפש[יו]?|ת?חקר[יו]?|ת?חקור|ת?בדק[יו]?|בדוק|ת?מצא[יו]?|ת?ברר[יו]?|בררי)"
    r"(?=[\s:,\-–]|$)"
    r"(?:\s+(?:לי|לנו|ברשת|באינטרנט|בגוגל|במקורות|בויקיפדיה))*\s*[:,\-–]?\s*")
_REQ_HEAD_EN_RE = re.compile(   # English: only with a colon/dash after it
    r"^\s*(?:please\s+)?(?:search|research|look\s+up|find|google|check)"
    r"(?:\s+(?:the\s+web|online|on\s+the\s+web|the\s+internet|for\s+me))*(?:\s+for)?"
    r"\s*[:\-–]\s*", re.I)
_REQ_TAIL_RE = re.compile(
    r"[\s,.;]*(?<![\w֐-׿'])(?:(?:ו?ת[נת][יו]?|ו?תן|ו?הבא[יו]?|ו?צרפ[יו]|עם|כולל|please\s+)?(?:\s*לי)?\s*"
    r"(?:מקורות|מקור|קישורים|הפניות)|(?:with|and\s+give|give|cite|include)\s+(?:me\s+)?"
    r"(?:the\s+)?(?:sources?|links|references)|please)[\s.!]*$", re.I)


def clean_question(question):
    """The research question without the chat request around it. Never empties it."""
    q = (question or "").strip()
    for _ in range(2):
        q2 = _REQ_HEAD_EN_RE.sub("", _REQ_HEAD_RE.sub("", q, count=1), count=1)
        q2 = _REQ_TAIL_RE.sub("", q2).strip()
        if q2 == q:
            break
        q = q2
    return q if len(q) >= 4 else (question or "").strip()


def _frame_term(t):
    """A making-frame verb (built / invented / founded ...) shapes the question,
    it never names its subject."""
    try:
        if _norm.frame_families(t):
            return True
    except Exception:
        pass
    return t in _HISTORY_FRAME


def _subject_terms(question):
    """Strong, non-frame question terms -- what the question is ABOUT."""
    strong = [t for t in _q_terms(question) if not _is_weak(t)]
    subj = [t for t in strong if not _frame_term(t)]
    return subj or strong


def _wiki_search_query(question, script, extra_en=()):
    out = []
    subj = set(_subject_terms(question))
    subj_hit = False
    for t in _q_terms(question):
        for w in _term_bridge(t):
            if script == "he" and re.search(r"[א-ת]", w):
                out.append(w)
                subj_hit = subj_hit or t in subj
            elif script == "en" and re.fullmatch(r"[a-z0-9][a-z0-9'-]*", w):
                out.append(w)
                subj_hit = subj_hit or t in subj
    if script == "en":
        for e in extra_en:              # the subject's own English title (langlink)
            out = [w for w in re.findall(r"[a-z0-9][a-z0-9'-]*", e.lower())] + out
            subj_hit = True
    words = list(dict.fromkeys(out))
    if not subj_hit:
        return ""                       # frame words alone fetch songs, not answers
    if script == "en" and any(t in _HISTORY_FRAME or _frame_term(t)
                              for t in _q_terms(question)):
        words.append("history")
    return " ".join(words)


def _wiki_get(wiki, params, timeout):
    url = WIKI_API % wiki + "?" + urllib.parse.urlencode(dict(params, format="json"))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):                    # MIKO v4: 429/503 = wait and ask again (was: a run with no seeds)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 2:
                raise
            try:
                wait = float(e.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                wait = 0.0
            time.sleep(min(max(wait, 1.5 * (attempt + 1)), 4.0))


EYE_FAILS, EYE_REST_S = 3, 6 * 3600.0


def _eye_file():
    return os.path.join(os.path.expanduser(os.environ.get("MIKO_STATE_DIR", "~/miko-v4/state")), "david", "eyes.json")


def _eye_state():
    try:
        with open(_eye_file(), encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _eye_closed(name):
    """MIKO v4: an eye that failed EYE_FAILS runs in a row rests for 6 hours, then gets one probe."""
    if os.environ.get("MIKO_DAVID") != "1":
        return False
    e = _eye_state().get(name) or {}
    return e.get("fails_in_a_row", 0) >= EYE_FAILS and time.time() - e.get("last_fail_t", 0) < EYE_REST_S


def _eye_note(name, ok):
    if os.environ.get("MIKO_DAVID") != "1" or any(
            os.environ.get(k, "") not in ("", "0") for k in
            ("MIKO_DAVID_FROZEN", "MIKO_FROZEN_MIND", "MIKO_FRESH_BRAIN", "MIKO_DAVID_TWIN")):
        return
    try:
        st = _eye_state()
        e = st.setdefault(name, {"fails_in_a_row": 0, "ok": 0, "fail": 0})
        if ok:
            e["fails_in_a_row"] = 0
            e["ok"] = e.get("ok", 0) + 1
        else:
            e["fails_in_a_row"] = e.get("fails_in_a_row", 0) + 1
            e["fail"] = e.get("fail", 0) + 1
            e["last_fail_t"] = time.time()
            e["last_fail_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        os.makedirs(os.path.dirname(_eye_file()), exist_ok=True)
        tmp = _eye_file() + ".%d.tmp" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
        os.replace(tmp, _eye_file())
    except Exception:
        pass


def wiki_langlink(title, src="he", dst="en", timeout=8.0):
    """The same article's title on the dst wiki (MediaWiki interlanguage link)."""
    try:
        data = _wiki_get(src, {"action": "query", "prop": "langlinks", "titles": title,
                               "lllang": dst, "redirects": 1}, timeout)
        for page in (data.get("query", {}).get("pages") or {}).values():
            for ll in page.get("langlinks") or []:
                t = ll.get("*") or ll.get("title")
                if t:
                    return t
    except Exception:
        return None
    return None


def wiki_search_seeds(question, allow_he, n=2, timeout=10.0):
    """(seeds, error). he.wikipedia when the question allows Hebrew; the top
    TOPICAL he hit's English twin through its interlanguage link; then
    en.wikipedia searched with a query that names the subject."""
    seeds, err = [], None

    def _search(wiki, q):
        nonlocal err
        hits = []
        try:
            data = _wiki_get(wiki, {"action": "query", "list": "search", "srsearch": q,
                                    "srlimit": n}, timeout)
            for hit in (data.get("query", {}).get("search") or [])[:n]:
                title = (hit.get("title") or "").strip()
                if title and ":" not in title:   # no namespace/meta hits
                    hits.append(title)
        except Exception as e:
            err = str(e)
        return hits

    def _search_relaxed(wiki, q, subj_words):
        """MIKO v4: all words -> subject words only -> any of the words. Returns (hits, how)."""
        nonlocal err
        hits = _search(wiki, q)
        if hits or err:
            return hits, "all-words"
        pat = r"[א-ת]" if wiki == "he" else r"[a-z]"
        sw = [w for w in subj_words if re.search(pat, w)]
        for how, q2 in (("subject-words", " ".join(dict.fromkeys(sw))),
                        ("any-word", " OR ".join(list(dict.fromkeys(q.split()))[:8]))):
            if q2 and q2 != q:
                hits = _search(wiki, q2)
                if hits or err:
                    return hits, how
        return [], "none"

    def _add(wiki, title, rank, how):
        seeds.append({"url": "https://%s.wikipedia.org/wiki/%s"
                             % (wiki, urllib.parse.quote(title.replace(" ", "_"))),
                      "title": title, "ws_rank": rank, "ws_how": how})

    en_titles = []
    subj = _subject_terms(question)
    if allow_he:
        q_he = _wiki_search_query(question, "he")
        if q_he:
            _hits, _how = _search_relaxed("he", q_he, [b for t in subj for b in _term_bridge(t)])
            for rank, title in enumerate(_hits):
                _add("he", title, rank, "he-search" if _how == "all-words" else "he-search/" + _how)
                tf = _sent_forms(title)
                hit = [t for t in subj if _term_in(t, tf)]
                if not en_titles and hit:
                    en = wiki_langlink(title, "he", "en")
                    if en:
                        en_titles.append(en)
                        _add("en", en, 0, "langlink:%s" % title)
                        _learn_bridge(hit, en)
    q_en = _wiki_search_query(question, "en", extra_en=en_titles)
    if len(q_en.split()) >= 2:
        _hits, _how = _search_relaxed("en", q_en, [b for t in subj for b in _term_bridge(t)]
                                      + [w for e in en_titles for w in e.lower().split()])
        for rank, title in enumerate(_hits):
            _add("en", title, rank, "en-search:%s" % q_en if _how == "all-words"
                 else "en-search/%s:%s" % (_how, q_en))
    return seeds, err


def order_seeds(question, seeds):
    """Encyclopedic AND topical first, topical next, the rest last (FIX3:
    sigmatraffic's 'Buy Cheap Website Traffic' was fetched for a question
    about the first AI; and on AFTER2 an off-topic wiki-search hit -- ישראל
    באירוויזיון for the nitzhonot question -- jumped the queue on its domain
    alone). Stable within a tier."""
    def tier(s):
        blob = (s.get("title", "") + " "
                + urllib.parse.unquote(urllib.parse.urlparse(s["url"]).path))
        forms = _sent_forms(blob)
        # v3 A5: through a SUBJECT term only -- a frame verb ('invented') made
        # the song 'I Invented Sex' a tier-0 seed for the transistor question.
        # A langlink seed IS the subject's own article in English.
        strong = _subject_terms(question)
        topical = ((not strong) or any(_term_in_x(t, forms) for t in strong)
                   or str(s.get("ws_how", "")).startswith("langlink:"))
        # wiki-search past its wiki's top-2 is a topic-AREA hit, not a topic
        # hit (measured AFTER3: six 'AI art / regulation / hallucination'
        # seeds crowded היסטוריה של הבינה המלאכותית out of the 6-page budget)
        if s.get("source", "").startswith("wiki-search")                 and s.get("ws_rank", 0) >= 2:
            return 1 if topical else 2
        if topical and _is_encyclopedic(s["url"]):
            return 0
        if topical:
            return 1
        return 2
    for s in seeds:  # MEGAFIX-R1: the crawl floor needs the tier (see _pop_next)
        s["tier"] = tier(s)
        s["top"] = s["tier"] == 0
    # V2-B5: a seed that fails the topic filter is dropped (it drifted the
    # crawl); kept only if NOTHING passes, so the run is never seedless
    on_topic = [s for s in seeds if s["tier"] < 2]
    if on_topic:
        seeds = on_topic
    return sorted(seeds, key=lambda s: s["tier"])


def brain_rank_seeds(brain, question, seeds):
    """V2-B5: within a tier, the brain's score orders the seeds (stable on
    ties). A brain without score_links leaves the order untouched."""
    if not seeds or not hasattr(brain, "score_links"):
        return seeds
    try:
        feats = [link_features(s["url"], s.get("title", ""), question, 0, {})
                 for s in seeds]
        sc = list(brain.score_links(feats))
    except Exception:
        return seeds
    order = sorted(range(len(seeds)),
                   key=lambda i: (seeds[i].get("tier", 1), -float(sc[i]), i))
    return [seeds[i] for i in order]


def _evidence_anchors(question, title, claims, links):
    """The anchors the page's own ANSWER-shaped sentences point at
    (MEGAFIX-R2). Not every anchor inside a claim is evidence: generic
    concept anchors ('machine', 'frame', 'די ג'יי', the topic word itself)
    flood the hot lane and march the crawl off topic -- lab scars AFTER9:
    a dev question burned 3 of 5 pages on די_ג'יי / Disc_jockey while the hot
    'אייל ברקן' pick waited; a dev question popped 'frame'/'data structure'
    while the SNARC link waited. An evidence anchor appears, word-boundaried
    ('ישראל' fired inside 'הישראליים', AFTER10), in an answer-shaped claim
    (verb frame + date/name-slot, see _answers_question), repeats no question
    term -- the topic word is a self-loop and a weak term ('ישראל', 'first')
    is the question's frame, not evidence -- and a Latin anchor must carry an
    uppercase initial ('SNARC', 'Minsky' -- not 'machine'). Hebrew has no
    case, so the answer-shaped gate is the discriminator there."""
    shaped = [c for c in claims if _answers_question(question, title, c)]
    if not shaped:
        return set()
    q_terms = _q_terms(question)
    out = set()
    for u, a in links:
        if len(a) < 3:
            continue
        # word-boundary membership: 'ישראל' fired inside 'הישראליים' (AFTER10)
        pat = r"(?<![\w֐-׿])" + re.escape(a) + r"(?![\w֐-׿])"
        if not any(re.search(pat, c) for c in shaped):
            continue
        af = _sent_forms(a)
        # the topic itself is a self-loop; a weak question term ('ישראל',
        # 'first') is the question's frame, not evidence
        if any(_term_in_x(t, af) for t in q_terms):
            continue
        words = a.split()
        if not any(re.search(r"[א-ת]", w) for w in words) \
                and not any(w[:1].isupper() for w in words):
            continue
        out.add(a)
    return out


def _cap_keep_hot(candidates, hot_anchors, n=40):
    """The candidate window is the page's first n admissible links; a hot
    anchor (one the page's own claim sentences name) deeper in the page must
    survive the cut. MEGAFIX-R2 (lab scar AFTER8): en.wiki History of AI's
    SNARC link sits at filtered index 234 of 1148 -- the [:40] window dropped
    it, the hot-anchor bonus never fired, and the ground-truth page was never
    queued (gt_read=NO)."""
    head = candidates[:n]
    if not hot_anchors:
        return head
    return head + [c for c in candidates[n:] if c[1] in hot_anchors]


def _hot_extras(candidates, picked, hot_anchors, prior_score, blend, n=2):
    """Evidence-pointed links the k-pick cut: an anchor the page's own claims
    name, admissible (the guide's hard-zero veto stands), not already queued.
    MEGAFIX-R2 (lab scar AFTER8): even inside the window, an overlap-0
    evidence link loses the k=3 blend cut to generic 'AI'/'AI safety' links,
    so the SNARC/Minsky pages never entered the dig stack. Sorted best blend
    first; the caller pushes them so the best pops first."""
    hot = [i for i, (u, a) in enumerate(candidates)
           if a in hot_anchors and i not in picked and prior_score[i] > 0.0]
    hot.sort(key=lambda i: (-blend[i], i))
    return hot[:n]


def _pop_next(dig_stack, seed_queue):
    """MEGAFIX-R1 (2026-09-26, lab scar a dev question run 20260926-092048):
    dig_stack always popped before seed_queue, so once seed #1 yielded any
    link the remaining seeds starved -- 'History of artificial intelligence'
    sat at seed #3 while the crawl burned 4 of 6 pages on AI-art tangents,
    and the page carrying the Minsky/SNARC sentence was never fetched.
    Tier-0 seeds (encyclopedic AND topical, per order_seeds) are the search
    engine's best topical pages: they pop before any graph link. Lower tiers
    and older saved queues (no 'top' flag) keep the old dig-first order.

    MEGAFIX-R2 (lab scar AFTER8): among the graph links, a HOT one (its
    anchor appears in the page's own claim sentences -- the evidence itself
    points onward, en.wiki History of AI's SNARC/Minsky links) pops before
    plain digs, but still after the tier-0 seed floor so the R1 starvation
    cannot return. Hot entries pop EARLIEST-FIRST (lab scar AFTER10:
    LIFO let the next page's extras -- AI_boom's Weizenbaum/ELIZA -- jump
    the History page's SNARC link and the budget ended first; the first
    hard evidence a run finds is the lead to follow)."""
    if seed_queue and seed_queue[0].get("top"):
        return seed_queue.pop(0)
    if dig_stack:
        for i, entry in enumerate(dig_stack):
            if entry.get("hot"):
                return dig_stack.pop(i)
        return dig_stack.pop()
    if seed_queue:
        return seed_queue.pop(0)
    return dig_stack.pop()


# --------------------------------------------------------- fleet prompts
ENTITY_SYS = (
    "A researcher asked the question below, in whatever language it is "
    "written in. Reply with a short seed list for a web crawl, ENGLISH, "
    "one phrase per line, most important first, no numbering, no "
    "explanation, no extra text:\n"
    "- Line 1-2: the core concept(s), worded exactly as their most likely "
    "English Wikipedia article title.\n"
    "- Line 3-6: specific real people, bands, companies, labs or archives "
    "actually known for THIS topic -- never a generic body, a journal name, "
    "or the word Wikipedia/Google on its own.")

_ENTITY_BLOCKLIST = {"wikipedia", "google", "google scholar", "ieee", "nature",
                     "arxiv", "youtube", "reddit", "twitter", "facebook"}


def suggest_entities(question, timeout=60):
    try:
        _, _, content = call_fleet(
            [{"role": "system", "content": ENTITY_SYS},
             {"role": "user", "content": question}],
            max_tokens=150, temperature=0.1, timeout=timeout, where="suggest_entities")
    except Exception as e:
        return [], str(e)
    ents = [l.strip(" -*\t0123456789.") for l in content.splitlines()]
    ents = [e for e in ents if 2 <= len(e) <= 60
            and e.lower() not in _ENTITY_BLOCKLIST][:6]
    return ents, None


# EXTRACTIVE BY CONSTRUCTION (2026-09-25 22:20): the model only PICKS sentence
# numbers; the claim text is copied from the page. Measured on a dev question: asked to
# quote, the resident 7B model wrote claims from memory even on clean text (the
# same English blurb on VIAF and SoundCloud), so P1 rejected all of them.
CLAIM_SYS = (
    "You pick evidence for a research assistant. You get a QUESTION and the "
    "sentences of one web page, each with a number in square brackets. Reply "
    "with ONLY the numbers of the 1-5 sentences that state facts answering the "
    "question, comma-separated, most relevant first, for example: 4, 11, 2. "
    "Never write any other text. If no sentence bears on the question, reply "
    "exactly: NONE")
_NUMBERS_ONLY = re.compile(r"^[\s\d,;.\[\]]+$")


def _sentences(text):
    """K3's logic/normalize.sentences -- the same splitter P1's snap uses."""
    try:
        p = os.path.join(HERE, "logic")
        if p not in sys.path:
            sys.path.insert(0, p)
        import normalize  # noqa: PLC0415
        return normalize.sentences(text)
    except Exception:
        return [s.strip() for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if s.strip()]


# ONE question-term matcher, K3's logic/normalize (FIVE LAWS #1: the ranker,
# the answer filter and logic.verify_claims must mean the same by "on topic").
# Scar 2026-09-25 23:00 (bench baseline): the door's own tokenizer split ז'אנר
# into "אנר", counted מאחורי as content and could not match הישראלים to
# הישראלי/בישראל -- a dev question read he.wikipedia/ניצחונות and extracted nothing.
try:
    _LOGIC_DIR = os.path.join(HERE, "logic")
    if _LOGIC_DIR not in sys.path:
        sys.path.insert(0, _LOGIC_DIR)
    import normalize as _norm  # noqa: E402
    _q_terms, _sent_forms, _term_in = (_norm.question_terms, _norm.sentence_forms,
                                       _norm.term_in)
    _is_weak, _anchored, _names_subject = (_norm.is_weak, _norm.anchored_terms,
                                           _norm.names_subject)
    _term_bridge = _norm.term_bridge
except Exception:  # logic/ absent: exact-word fallback, the door still runs
    _FB_STOP = frozenset((
        "מי", "מה", "מתי", "איך", "למה", "מדוע", "איפה", "היכן", "כמה", "האם", "הם", "הן",
        "הוא", "היא", "את", "של", "על", "עם", "זה", "זו", "היה", "היו", "מאחורי", "who",
        "what", "when", "where", "why", "how", "which", "is", "are", "was", "were", "the",
        "of", "and", "a", "an", "in", "to", "did", "does", "do", "it", "by", "for"))

    def _fb_tokens(text):
        return [w for w in re.findall(r"[\w֐-׿]{2,}", (text or "").lower())]

    def _q_terms(question):
        out = []
        for w in _fb_tokens(question):
            if w not in _FB_STOP and w not in out:
                out.append(w)
        return out

    def _sent_forms(text):
        return set(_fb_tokens(text))

    def _term_in(term, forms, strict=False):
        return term in forms

    def _is_weak(term):
        return False

    def _anchored(question, title):
        return ({t for t in _q_terms(question) if t in _sent_forms(title)}
                if title else set())

    def _names_subject(question, title, sentence):
        return bool(set(_q_terms(question)) & _sent_forms(sentence))

    def _term_bridge(term):
        return {term}


# v3 A5: per-run cross-language bridge learned from the wiki's OWN
# interlanguage link (he 'טרנזיסטור' <-> en 'Transistor'): ranking-only, like
# TERM_BRIDGE; the verification gates never see it. Reset at every run start.
_RUN_BRIDGE = {}
_base_term_bridge = _term_bridge


def _term_bridge(term):  # noqa: F811
    out = set(_base_term_bridge(term))
    out |= _RUN_BRIDGE.get(term, set())
    return out


def _learn_bridge(he_terms, en_title):
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9'-]{2,}", (en_title or "").lower())
             if w not in ("the", "and", "for", "from", "with")]
    if not words:
        return
    for t in he_terms:
        _RUN_BRIDGE.setdefault(t, set()).update(words)
        for w in words:
            _RUN_BRIDGE.setdefault(w, set()).add(t)


def _term_in_x(term, forms, strict=False):
    """Ranking-only matching (FIX3): a term counts as present when the term
    itself OR one of its cross-language bridge alternates occurs (live scar
    a dev question: the question's subject token was 'ai'; the encyclopedias write
    בינה מלאכותית / artificial intelligence / built, and only kaza-web's SEO
    prose matched). The verification gates keep the exact matcher."""
    return any(_term_in(t, forms, strict=strict) for t in _term_bridge(term))


def _names_subject_x(question, title, sentence):
    """The door's DISPLAY gate for unverified claims: the exact subject
    matcher, or a bridged strong term (FIX3: the en.wiki History sentence
    'In 1951, Minsky and Dean Edmonds built ... the SNARC.' names the
    subject only through the בנה->built bridge). Verification itself still
    uses normalize.names_subject, unbridged."""
    if _names_subject(question, title, sentence):
        return True
    strong = [t for t in _q_terms(question) if not _is_weak(t)]
    if not strong:
        return True
    sf = _sent_forms(sentence)
    return any(_term_in_x(t, sf) for t in strong)


_GENERIC_Q = {"claims", "claim", "evidence", "experiments", "experiment", "history",
              "criticism", "critici", "studies", "study", "measurements", "effects",
              "effect", "scientific", "replications", "practical", "use", "building",
              "test", "control", "controlled", "and", "the", "of",
              # 05.12 SMART: the singular forms and the other research-frame words ('replication' + 'results'
              # made a sentence "on the question" for any topic that asked for replications)
              "measurement", "replication", "results", "result", "independent", "critique",
              "review", "overview", "validity", "research", "analysis", "blinded", "blind"}


def _specific_terms(question):
    """the question's own subject words (no question frame, no generic research words), in question order."""
    return [t for t in _q_terms(question) if not _is_weak(t) and t not in _GENERIC_Q]


def _on_question(question, sentence):
    """A verified sentence must answer the QUESTION: it carries at least two
    of the question's specific terms (one when the question has only one)."""
    terms = _specific_terms(question)
    if not terms:
        return True
    sf = _sent_forms(sentence)
    hits = sum(1 for t in terms if _term_in_x(t, sf))
    return hits >= min(2, len(terms))


def _term_in_text(term, text):
    """one word matcher for the knowledge base and the finding (the same meaning of 'on topic' everywhere)."""
    return _term_in_x(term, _sent_forms(text or ""))


def _own_page(question, title):
    """is this the subject's OWN page? Its title carries every word of one of this run's subject phrases
    ('Pyramid power'). 'Great Pyramid of Giza' carries one word of it and is not: on 05.12.2026 that page gave
    'Estimates significantly narrowed in the 20th century' as evidence for pyramid power."""
    tf = _sent_forms(title or "")
    for p in (_SM.get("subjects") or []):
        ws = p.split()
        if len(ws) >= 2 and all(_term_in_x(w, tf) for w in ws):
            return True
    return False


def _evidence_picks(question, cands, scope="page", k=3, min_score=3.0, title=""):
    """SMART: the page's sentences that carry EVIDENCE (a number, a p-value, a control, a result), best first.
    A paper judged on the question lends that to its own result sentences ('The treated group showed a 23%
    reduction, p < 0.05' names no topic word); so does the subject's own page (its title names the head of the
    question). On any other web page the sentence must carry one of the question's own words."""
    if not _smart():
        return []
    need_word = scope not in ("work", "paper") and not _own_page(question, title)
    terms = _specific_terms(question)
    scored = []
    for i, s in enumerate(cands):
        sc = EV.evidence_score(s)
        if sc < min_score or s.rstrip().endswith("?"):
            continue
        if need_word and terms:
            sf = _sent_forms(s)
            if not any(_term_in_x(t, sf) for t in terms):
                continue
        scored.append((-sc, i, s))
    out, bags = [], []
    for _, _, s in sorted(scored):
        bag = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
        # a paper says its main result three times (abstract, results, conclusions): one of them is enough
        if any(len(bag & b) >= 0.7 * min(len(bag), len(b)) for b in bags):
            continue
        out.append(s)
        bags.append(bag)
        if len(out) >= k:
            break
    return out


JUDGE_SYS = ("You decide whether a paper is relevant to a research topic. "
             "Reply with exactly one word: YES or NO.")


def _work_relevant(question, title, text, gloss="", what="paper"):
    """SMART: is this paper (or web page) about the question? Two gates: the question's own words (_words_gate),
    then the small model's YES / NO (measured 05.12.2026 on 40 real abstracts: with the subject's one-line
    description it turned away 'base of the pyramid', pyramidal neurons, the food pyramid and a pyramid-shaped
    solar dryer, and kept the pyramid-power papers). Returns (bool, why)."""
    if not _words_gate(question, title, text):
        return False, "words: too few of the question's own words"
    if not live_endpoints():
        return True, "words only (no model alive)"
    topic = question + ((". Background: " + gloss) if gloss else "")
    if what == "page":
        user = ("TOPIC: %s\nPAGE TITLE: %s\nPAGE START: %s\n\nDoes this page study or discuss the topic directly? "
                "Reply YES or NO." % (topic[:900], title[:300], text[:700]))
    else:
        user = ("TOPIC: %s\nPAPER TITLE: %s\nABSTRACT: %s\n\nDoes this paper study or discuss the topic directly? "
                "Reply YES or NO." % (topic[:900], title[:300], text[:700]))
    try:
        _, _, out = call_fleet([{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": user}],
                               max_tokens=4, temperature=0.0, timeout=60, where="judge_work")
    except Exception as e:
        return True, "words only (model error: %s)" % str(e)[:60]
    ans = (out or "").strip().upper()
    if ans.startswith("NO"):
        return False, "model: NO"
    if ans.startswith("YES"):
        return True, "model: YES"
    return True, "words only (model said %r)" % (out or "")[:20]


def _anchored_x(question, title):
    """Ranking-only anchor (FIX3): the question's strong terms the page title
    names EXACTLY or through a bridge. he.wiki בינה מלאכותית is the subject's
    own page for a question whose subject token is 'ai' -- the exact anchor
    never fires, the lead never becomes evidence, 0 claims (measured AFTER2
    on a dev question). The logic layer's anchored_terms stays unbridged."""
    if not title:
        return set()
    tf = _sent_forms(title)
    return {t for t in _q_terms(question)
            if not _is_weak(t) and _term_in_x(t, tf, strict=True)}


def _rank_by_question(question, cands, k=3, min_cover=0.5, title=""):
    """Extractive fallback when the model writes instead of picking: page
    sentences ranked by how many of the question's content words they carry.
    Lexical on purpose -- BM25 won MIKO's own 30-query exam (MIKO-CODE-MAP).

    On the subject's OWN page (its title names the question's subject) the
    subject word is in every sentence and says nothing; sentences are ranked
    by the REST of the question. Measured 23:00 on he.wikipedia/ניצחונות:
    "נוצר בשנות ה-90 בישראל על ידי הדי ג'יי הישראלי אייל ברקן." carries 1 of 3
    question words (0.33, dropped) but 1 of the 2 non-subject words (0.5)."""
    q_toks = _q_terms(question)
    if not q_toks:
        return []
    anchored = _anchored_x(question, title) if title else set()
    eff = [t for t in q_toks if t not in anchored]
    if not eff or all(_is_weak(t) for t in eff):
        eff = q_toks   # the question IS its subject ("who are X?"): rank on all of it
    scored = []
    for i, s in enumerate(cands):
        sf = _sent_forms(s)
        cover = sum(1 for t in eff if _term_in_x(t, sf)) / float(len(eff))
        if cover >= min_cover:
            scored.append((-cover, i, s))
    return [s for _, _, s in sorted(scored)[:k]]


def _union_picks(question, model_picks, cands, title):
    """The model's picks PLUS the lexical ranker's (FIX3, measured AFTER5:
    when the model picked 2 non-answer sentences on en.wiki History of AI,
    the ranker never ran, the SNARC sentence never became a claim, and the
    hot-anchor chain to Minsky died). Model picks keep precedence."""
    out = list(model_picks)
    for s in _rank_by_question(question, cands, title=title):
        if s not in out:
            out.append(s)
    return out


_YEAR_RE = re.compile(r"\b(?:1[5-9]\d{2}|20\d{2})\b")
_NAME_SLOT_RE = re.compile(r"(?<![\w])[A-Z][a-z]{2,}")


def _answers_question(question, title, claim):
    """Does this sentence LOOK like an answer, not just a mention?
    MEGAFIX-R2 (lab scar AFTER8, a dev question run 20260926-120043): the SNARC
    sentence was extracted as a claim, but synthesize's language buckets
    showed six Hebrew definitional sentences and gave the one English ANSWER
    zero slots. A history-frame answer carries the question's verb frame
    (bridged; the topic token itself never suffices -- it is anchored out on
    the subject's own page) plus a date or a name-slot: 'In 1951, Minsky and
    Dean Edmonds built the first neural net machine, the SNARC.' never
    repeats the topic token 'AI', so topic-token cover cannot find it."""
    anchored = _anchored_x(question, title)
    frame_terms = [t for t in _q_terms(question)
                   if t not in anchored and not _is_weak(t)]
    if not frame_terms:
        return False
    sf = _sent_forms(claim)
    if not any(_term_in_x(t, sf) for t in frame_terms):
        return False
    if _YEAR_RE.search(claim):
        return True
    q_forms = _sent_forms(question)
    rest = claim.split(None, 1)[1] if len(claim.split(None, 1)) > 1 else ""
    return any(n.casefold() not in q_forms
               for n in _NAME_SLOT_RE.findall(rest))


_SENT_END_RE = re.compile(r"[.!?…]['\"”’)]?$")
_COPULA = frozenset(("is", "are", "was", "were", "הוא", "היא", "הם", "היו", "היה", "הייתה"))


def _lead_block(question, title, cands, text, max_n=3):
    """On the subject's own page the opening paragraph is the summary and is
    always evidence: the first sentence that OPENS with the subject and reads
    like a lead ("X (...) is ...", "X הוא ..."), plus its next sentences on the
    same paragraph line. Measured 23:30: Kraftwerk's lead says "formed", not
    "founded" (0/2 question words) and was discarded; he.wikipedia/דיסק_און_קי
    names the inventor in the lead's second sentence, which shares no word
    with the question."""
    anchored = _anchored_x(question, title)
    if not anchored:
        return []
    for i, s in enumerate(cands):
        words = s.split()
        head = _sent_forms(" ".join(words[:6]))
        if not all(_term_in_x(t, head, strict=True) for t in anchored):
            continue
        if not _SENT_END_RE.search(s):
            continue
        toks = [w.lower() for w in words[:15]]
        if "(" not in " ".join(words[:8]) and not any(w.strip(",;:") in _COPULA for w in toks):
            continue
        line = next((l for l in text.splitlines() if s in l), "")
        block = [s]
        for nxt in cands[i + 1:i + max_n]:
            if line and nxt in line:
                block.append(nxt)
            else:
                break
        return block
    return []


def _page_topical(question, title, cands):
    """Does this page name the question's subject at all (title or any
    candidate sentence)? Scar 2026-09-25 (runs 223113, 152004): heq returns a
    span on EVERY page, so apple.com/safari and a SoundCloud JS shell each got
    a "claim" and their nav links were expanded."""
    if _anchored_x(question, title):
        return True
    strong = [t for t in _q_terms(question) if not _is_weak(t)]
    if not strong:
        return True
    return any(_term_in_x(t, _sent_forms(s)) for s in cands for t in strong)


def page_is_topical(question, title, text, max_chars=CANDIDATE_CHARS):
    """Does this page name the question's subject at all? Exposed for the
    crawl loop (FIX3): a claimless but TOPICAL encyclopedia page must still
    expand its links -- en.wikipedia/History_of_artificial_intelligence was
    read for a dev question, yielded 0 claims (Hebrew question, English page), and as
    a dead end its SNARC / Marvin_Minsky links were never queued."""
    return _page_topical(question, title,
                         _claim_candidates(text, max_chars, title=title))


# Hatnotes are navigation, never evidence -- measured 22:31 (run 223113):
# "ערך זה עוסק בלהקת הטראנס אינפקטד מאשרום." became a claim.
_HATNOTE_RE = re.compile(
    r"^(?:ערך זה |אם התכוונתם |לערך |ראו גם|Not to be confused|See also|Main article|"
    r"For [^.]{0,80}?, see )|This article is about|For other uses, see", re.I)

# Chrome/nav glued into a title line is not a claim either (FIX3, measured on
# archive.org/details/eniac00scot: the page's own title sentence ends
# "... Internet Archive Skip to main content Keep the news in the Wayback
# Machine." -- it was extracted as a claim and opened a 3-page subtree).
_NAV_GLUE_RE = re.compile(
    r"skip to (?:main )?content|keep the news in the wayback|sign up log in|"
    r"hamburger icon|כניסה להתחברות|דלג לתוכן", re.I)

# A table-of-contents row ("1.1.2 מספר רמות של ... 1." / "2.1 שורשים ...") is
# navigation, never a claim. Measured FIX3 on he.wiki/בינה_מלאכותית: its first
# 6000 extracted chars are PURE TOC -- every candidate was a TOC row and the
# subject's own page yielded 0 claims. A year ("1951 ...") never matches:
# the pattern demands a second-level number.
_TOC_ROW_RE = re.compile(r"^\d+(?:\.\d+)+\s")


def _claim_candidates(text, max_chars=CANDIDATE_CHARS, max_n=120, title=""):
    """Page sentences that can carry a claim: 5-70 words, no duplicates, not
    the page's own <title> line (the extractor puts it first in the text).
    TOC rows are dropped at LINE level, before sentences() can glue one into
    the following prose (a 10-word '2.1 שורשים ...' row is above
    LABEL_MAX_WORDS, so it joins the lead and the filter would kill both)."""
    lines = [l for l in text[:max_chars].splitlines()
             if not _TOC_ROW_RE.match(l.strip())]
    out, seen = [], set()
    t_norm = " ".join((title or "").split())
    for s in _sentences("\n".join(lines)):
        n = len(s.split())
        if 5 <= n <= 70 and s not in seen and s != t_norm \
                and not _HATNOTE_RE.search(s) and not _NAV_GLUE_RE.search(s) \
                and not _TOC_ROW_RE.match(s):
            seen.add(s)
            out.append(s)
        if len(out) >= max_n:
            break
    return out


HEQ_MIN_SCORE = 0.05


def heq_span(question, text, max_chars=6000):
    """dictabert-heq via the organ pack (spec §8: the answer span inside a
    Hebrew page feeds logic rule P1). The span is verbatim BY CONSTRUCTION
    -- the organ reads offsets out of the page, it cannot paraphrase."""
    url = os.environ.get("MIKO_HEQ_URL", "http://127.0.0.1:8731/organ/heq")
    if ("heq", url) in _LLM_DEAD:       # v3 A4: a dead organ is not asked again this run
        return None
    try:
        data = json.dumps({"question": question,
                           "context": text[:max_chars]}).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
        # V2-B4: a heq span the organ itself scores <= 0.05 is no claim
        sc = resp.get("score")
        if sc is not None:
            try:
                if float(sc) <= HEQ_MIN_SCORE:
                    return None
            except (TypeError, ValueError):
                pass
        ans = (resp.get("answer") or "").strip()
        ans = re.sub(r"\s*\n\s*", " ", ans).strip(" .")
        if len(ans) >= 8 and len(ans.split()) >= 2 \
                and ans.lower() not in question.lower():
            return ans
    except Exception as e:
        if _is_outage(e):
            _LLM_DEAD[("heq", url)] = str(e)
            if _STATE.get("run_dir"):
                log_event(_STATE["run_dir"], "organ_dead", organ="heq", url=url,
                          why=str(e)[:160])
    return None


MODEL_WINDOW = 60


def _heq_host(span, cands):
    """V2-B4: the page sentence that hosts heq's span -- or None when the
    span IS the whole host sentence (heq echoed a nav/heading line, not an
    answer inside prose). Such a page stays a dead end for the detector."""
    if not span:
        return None
    host = next((c for c in cands if span in c), None)
    if host is None or host.strip(" .") == span.strip(" ."):
        return None
    return host


def _model_window(cands):
    """The numbered list the fleet model sees (FIX3: en.wiki History of AI's
    SNARC sentence is candidate ~90 -- the model never saw it; the ranker
    scans all 120)."""
    return cands[:MODEL_WINDOW]


def extract_claims(question, url, title, text, max_chars=CANDIDATE_CHARS, timeout=100, scope="page"):
    """scope='work' (SMART): the text is one paper's abstract, already judged on the question."""
    cands = _claim_candidates(text, max_chars, title=title)
    # A page that never names the subject yields nothing: no model call, no
    # heq span, no picks -- so it is a dead end, its links are never expanded
    # and the crawl's yield_last3 can reach 0 (brain_stub reformulates).
    topical = True if scope == "work" else _page_topical(question, title, cands)
    if not topical:
        log_event(_STATE["run_dir"] or HERE, "off_topic_page", url=url, title=title[:80])
    best = []
    if cands and topical:
        shown = _model_window(cands)
        numbered = "\n".join("[%d] %s" % (i + 1, s) for i, s in enumerate(shown))
        user = ("QUESTION: %s\nPAGE TITLE: %s\nPAGE URL: %s\nSENTENCES:\n%s"
                % (question, title, url, numbered))
        msgs = [{"role": "system", "content": CLAIM_SYS},
                {"role": "user", "content": user}]
        said_none = False
        for ep in live_endpoints():     # v3 A4: a dead endpoint is skipped at once
            try:
                _, _, out = _call_endpoint(ep, msgs, max_tokens=40,
                                           temperature=0.0, timeout=timeout,
                                           where="extract_claims")
            except Exception as e:
                log_event(_STATE["run_dir"] or HERE, "fleet_error",
                          where="extract_claims", endpoint=ep[0], error=str(e))
                continue
            out = (out or "").strip()
            if out.upper().startswith("NONE"):
                said_none = True
                break
            # anything but numbers is the model writing, not picking: abstain
            if out and _NUMBERS_ONLY.match(out):
                picks = []
                for n in (int(x) for x in re.findall(r"\d+", out)):
                    if 1 <= n <= len(shown) and shown[n - 1] not in picks:
                        picks.append(shown[n - 1])
                if picks:
                    best = _union_picks(question, picks[:5], cands, title)
                    break
            log_event(_STATE["run_dir"] or HERE, "extract_abstain",
                      url=url, endpoint=ep[0], reason="not-numbers",
                      reply=out[:120])
        if not best and not said_none:
            best = _rank_by_question(question, cands, title=title)
    # heq's answer span, widened to the page sentence that holds it (a claim with
    # context can be verified); a span found in no prose sentence is navigation
    # or boilerplate ("similar artists List", a dev question) and is dropped. Only on a
    # topical page: heq's score is 0.0 on every page (measured 22:55), so the
    # span itself proves nothing about the page.
    span = heq_span(question, text, 6000) if (topical and scope != "work") else None
    host = _heq_host(span, cands)
    lead = _lead_block(question, title, cands, text) if scope != "work" else []
    # SMART: sentences that carry evidence are kept even when neither the model nor the word ranker picked them.
    # scope='paper': a paper's own page (full text): its results sit deep in the page, so all of it is looked at
    wide = scope == "paper" and _smart()
    evid_cands = _claim_candidates(text, 160000, max_n=700, title=title) if wide else cands
    evid = _evidence_picks(question, evid_cands, scope, k=4 if scope == "work" else (6 if wide else 3),
                           title=title) if topical else []
    out = []
    for s in lead[:2] + evid + lead[2:] + ([host] if host else []) + best:
        if s in out:
            continue
        # SMART, web pages: a sentence that is neither evidence nor on the question (two of its words, one from
        # its head) is not kept at all -- it used to stay as an "unverified" line and as a reason to dig on
        if _smart() and scope != "work" and s not in evid \
                and not (_on_question(question, s) and _on_subject(question, s, title)):
            continue
        out.append(s)
    return out[:5 + (len(evid) if wide else min(len(evid), 2))]


REFORM_SYS = (
    "A web research crawl for the question below has gone dry: the last "
    "pages held nothing relevant. Propose ONE alternative search query, in "
    "English, that attacks the same question from a different angle "
    "(different keywords, a different sub-entity, a native-language term). "
    "Reply with ONLY the query text, one line, nothing else.")


def reformulate_query(question, timeout=60):
    try:
        _, _, content = call_fleet(
            [{"role": "system", "content": REFORM_SYS},
             {"role": "user", "content": question}],
            max_tokens=60, temperature=0.4, timeout=timeout, where="reformulate")
    except Exception as e:
        return None, str(e)
    q = content.strip().splitlines()[0].strip(' "*\t') if content.strip() else ""
    return (q or None), None


# v3 A5: a who/when/where/how-many question gets its ANSWER first -- the
# sentence(s) that carry an entity of the asked type -- or a plain line that
# none was found. Measured 15.11: the transistor answer led with "a transistor
# is a three-terminal component" and never named Bardeen/Brattain/Shockley/1947.
_ASK_TYPES = (
    ("person", re.compile(r"(?:^|[\s\"'(])(?:ו?מי|who|whom|whose)(?=$|[\s?,.])", re.I)),
    ("year", re.compile(r"מתי|באיזו שנה|באיזה שנה|באיזה תאריך|באיזו תקופה|באיזה עשור|"
                        r"\bwhen\b|which year|what year|what date|which date|which decade", re.I)),
    ("place", re.compile(r"איפה|היכן|מאיפה|באיזו עיר|באיזו מדינה|באיזה מקום|לאן|"
                         r"\bwhere\b|which city|which country|what city|what country", re.I)),
    ("number", re.compile(r"(?:^|\s)כמה|how many|how much|what number|מה מספר|מהו מספר", re.I)),
)
_MONTHS = (r"ינואר|פברואר|מרץ|מרס|אפריל|מאי|יוני|יולי|אוגוסט|ספטמבר|אוקטובר|נובמבר|דצמבר|"
           r"January|February|March|April|May|June|July|August|September|October|November|December")
_ENT_RES = {
    "year": re.compile(r"(?<!\d)(?:1[0-9]\d{2}|20\d{2})(?!\d)|(?:" + _MONTHS + r")\s+\d{4}|"
                       r"\d{1,2}\s+(?:ב)?(?:" + _MONTHS + r")", re.I),
    # a full name: 2-3 capitalised words, not a longer capitalised run
    # ('Metal Oxide Semiconductor Field Effect Transistor' is no person)
    "person": re.compile(r"\b[A-Z][a-z]+(?:\s+(?:[A-Z]\.\s*)?(?:de |van |von )?"
                         r"[A-Z][a-z]+){1,2}\b(?!\s+[A-Z][a-z])|"
                         r"(?:על[ -]ידי|ע\"י|ע״י|בידי)\s+[א-ת'\"״׳-]{2,}|"
                         r"[א-ת'׳]{2,}\s+[א-ת'׳]{2,}\s+\([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\)|"
                         # v3-B: a Hebrew name follows a role noun ("הסופר הרוסי לב טולסטוי")
                         r"(?:ה|של\s+ה)(?:סופר|סופרת|משורר|משוררת|צייר|ציירת|מלחין|מלחינה|מדען|מדענית|פיזיקאי|"
                         r"פיזיקאית|ממציא|ממציאה|מהנדס|מהנדסת|כימאי|כימאית|ביולוג|רופא|פילוסוף|מתמטיקאי|זמר|זמרת|"
                         r"במאי|מחזאי|פסל|אדריכל|מנהיג|מייסד|נשיא|חוקר|אסטרונום|קומפוזיטור|מצביא|קיסר|מלך|מלכה)"
                         r"\s+(?:ה[א-ת]+(?:י|ית)\s+)?[א-ת'׳]{2,}"),
    "place": re.compile(r"\b(?:in|at|near|from)\s+(?:the\s+)?[A-Z][a-z]+|"
                        r"(?:בעיר|במדינת|בכפר|בקיבוץ|במחוז|ממוקם|ממוקמת|שוכן|שוכנת|נמצא ב|נמצאת ב)", re.I),
    "number": re.compile(r"\d[\d,.]*"),
}
_TYPE_HE = {"person": "אדם", "year": "שנה או תאריך", "place": "מקום", "number": "מספר"}


def asked_types(question):
    return [k for k, rx in _ASK_TYPES if rx.search(question or "")]


def claim_has_type(claim, kind):
    rx = _ENT_RES.get(kind)
    if not rx:
        return False
    if kind == "person":
        for m in rx.finditer(claim):
            g = m.group(0)
            if re.match(r"[A-Z]", g):
                if re.search(r"[A-Z][a-z]+\s+$", claim[:m.start()]):
                    continue        # the tail of a longer capitalised run
                # a capitalised run that opens the sentence ('The Beatles were') is no name
                if m.start() == 0 and g.split()[0] in ("The", "A", "An", "In", "On", "At", "It"):
                    continue
                if g.split()[0] in ("The", "In", "On", "At", "By", "For", "From"):
                    continue
            return True
        return False
    return bool(rx.search(claim))


def synthesize(question, claims_by_url, timeout=150, max_unverified=6):
    """v3: answer-type lead first (see asked_types), then the old body
    (without the sentences the lead already shows)."""
    kinds = asked_types(question)
    if not kinds:
        return _synthesize_body(question, claims_by_url, max_unverified)
    he = bool(re.search(r"[א-ת]", question))
    rows, seen = [], set()
    for url, info in claims_by_url.items():
        ver = set(info.get("verified") or [])
        title = info.get("title") or ""
        for c in info.get("claims") or []:
            if c in seen:
                continue
            seen.add(c)
            shaped = _answers_question(question, title, c)
            got = [k for k in kinds if claim_has_type(c, k)]
            # a Hebrew name has no capital letter: an answer-shaped Hebrew
            # sentence (the question's verb frame + a date/name slot, e.g. he.wiki
            # 'מינסקי ... בנה בשנת 1951') counts for a 'who' question
            if "person" in kinds and "person" not in got and shaped \
                    and re.search(r"[א-ת]", c):
                got.append("person")
            if not got:
                continue
            if c not in ver and not _names_subject_x(question, title, c):
                continue
            rows.append((0 if c in ver else 1, -len(got),   # a verified sentence leads
                         0 if bool(re.search(r"[א-ת]", c)) == he else 1,
                         0 if shaped else 1, 0 if _is_encyclopedic(url) else 1,
                         c, url, c in ver))
    rows.sort(key=lambda r: r[:5])
    shown = [r[-3] for r in rows[:3]]
    body = _synthesize_body(question, claims_by_url, max_unverified, exclude=set(shown))
    names = ", ".join(_TYPE_HE[k] if he else k for k in kinds)
    if not rows:
        # honesty first: the body's own first line (verified / NOT verified)
        # stays line 1, the plain 'none of that type' line follows it
        none = ("לא מצאתי בדפים שקראתי משפט שנוקב ב%s." % names if he else
                "None of the pages I read has a sentence that names a %s." % names)
        lines = body.split("\n", 1)
        return lines[0] + "\n" + none + ("\n" + lines[1] if len(lines) > 1 else "")
    top_v = rows[0][-1]
    head = [("התשובה הישירה (%s), מתוך הדפים — %s:" % (names, "מאומת" if top_v else "לא אומת"))
            if he else ("Direct answer (%s), from the pages -- %s:"
                        % (names, "verified" if top_v else "NOT verified"))]
    for row in rows[:3]:
        c, url, v = row[-3], row[-2], row[-1]
        tag = ("מאומת" if he else "verified") if v else ("לא אומת" if he else "NOT verified")
        head.append("- %s [%s] (%s)" % (c, url, tag))
    return "\n".join(head) + ("\n\n" + body if body else "")


def _synthesize_body(question, claims_by_url, max_unverified=6, exclude=()):
    """The answer is the pages' own sentences, never a model's prose. Scar
    2026-09-25 22:29 (a dev question): holding ONE verified claim, the resident model's
    synthesis invented James Brown, David Gilmour and two Grammys. Verified
    claims come first; P1-checked page sentences follow, labelled as such.

    FIX3 (live scars a dev question/a dev question): when NOTHING verified, the answer must say
    so honestly FIRST instead of leading with unverified bullets (a dev question led
    with a false kaza-web sentence); and the answer prefers the question's
    language (a dev question answered a Hebrew question in English)."""
    he = bool(re.search(r"[א-ת]", question))
    verified, unverified, seen = [], [], set()
    for url, info in claims_by_url.items():
        ver = set(info.get("verified") or [])
        title = info.get("title") or ""
        for c in info.get("claims") or []:
            if c in seen:
                continue
            seen.add(c)
            if c in ver:
                verified.append("- %s [%s]" % (c, url))
            elif _names_subject_x(question, title, c):   # unverified AND off-topic: not shown
                unverified.append((c, url, title))
    if not verified and not unverified:
        return ("לא מצאתי בדפים שקראתי משפט שעונה על השאלה." if he else
                "I found no sentence in the pages I read that answers the question.")
    has_he = lambda s: bool(re.search(r"[א-ת]", s))  # noqa: E731
    # an ANSWER-shaped claim (the question's verb frame, bridged, plus a date
    # or a name-slot) outranks same-language topic chatter (MEGAFIX-R2, lab
    # scar AFTER8: six Hebrew 'what AI is' sentences filled all six slots and
    # the English SNARC sentence -- the actual answer -- got none). Language
    # and the encyclopedic prior break ties: an unverified claim from an
    # encyclopedia precedes one from an SEO farm (FIX3: a dev question's kaza-web
    # bullets -- one false -- pushed he.wiki's own sentences out of the six).
    unverified.sort(key=lambda item: (
        0 if _answers_question(question, item[2], item[0]) else 1,
        0 if has_he(item[0]) == he else 1,
        0 if _is_encyclopedic(item[1]) else 1))
    ordered = ["- %s [%s]" % (c, url) for c, url, _ in unverified if c not in exclude]
    if exclude:   # v3: the answer-type lead already shows these sentences
        had_verified = bool(verified)
        verified = [v for v in verified if v[2:].rsplit(" [", 1)[0] not in exclude]
        if not verified and not ordered:
            return ""
        if had_verified and not verified:
            return "\n".join(["מהדפים, עוד לא אומת:" if he else "From the pages, not yet verified:"]
                             + ordered[:max_unverified])
    out = []
    if verified:
        out += ["מאומת (עבר את בדיקת הלוגיקה):" if he else "Verified (passed the logic checks):"] + verified
        if ordered:
            out += ["", "מהדפים, עוד לא אומת:" if he else "From the pages, not yet verified:"] \
                + ordered[:max_unverified]
    else:
        # an unverified claim is never presented AS the answer: the first
        # line says plainly that nothing passed the logic checks
        out += [("לא מצאתי בדפים שקראתי משפט שעבר אימות בבדיקת הלוגיקה — "
                 "מהדפים, לא אומת:" if he else
                 "No sentence I read passed the logic checks -- "
                 "from the pages, NOT verified:")] + ordered[:max_unverified]
    return "\n".join(out)


# ------------------------------------------------------- logic layer hook
def _load_logic():
    """K3's miko2/logic, if it has landed. Never required."""
    try:
        sys.path.insert(0, os.path.join(HERE, "logic"))
        import logic  # noqa: PLC0415
        if hasattr(logic, "verify_claims"):
            return logic
    except Exception:
        pass
    return None


def verify_claims(logic_mod, question, url, title, text, claims):
    """Returns (verdicts, contradictions_resolved). Without the logic layer
    every claim stays unverified -- the reward prices that honestly."""
    if logic_mod is None or not claims:
        return ([{"claim": c, "ok": None, "rejected_by": None} for c in claims], 0)
    try:
        out = logic_mod.verify_claims(question, url, title, text, claims)
        verdicts = []
        for c, v in zip(claims, out):
            ok = v.get("ok")
            verdicts.append({"claim": c,
                             "ok": (True if ok is True
                                    else (False if ok is False else None)),
                             "rejected_by": v.get("rejected_by")})
        resolved = sum(1 for v in out if v.get("contradiction_resolved"))
        return verdicts, resolved
    except Exception:
        return ([{"claim": c, "ok": None, "rejected_by": None} for c in claims], 0)


# --------------------------------------------------- brain feature sparks
def link_features(url, anchor, question, depth, domain_count):
    """Presence-only features (ALMA rule: absent = key missing, not zero)."""
    f = {}
    kws = [w for w in re.findall(r"[\w\u0590-\u05FF]{3,}", question.lower())]
    al = (anchor or "").lower()
    ul = url.lower()
    ov = sum(1 for kw in kws if kw in al or kw in ul)
    if ov:
        f["anchor_q_overlap"] = ov
    own_seen = domain_count.get(dom_key(url), 0)
    f["depth"] = depth
    if own_seen:
        f["domain_seen"] = own_seen
    if anchor:
        f["anchor_len"] = min(len(anchor), 140)
    if any(h in ul for h in PRIMARY_HINTS):
        f["looks_primary"] = 1
    # V2-P6 innate front-end: presence sparks the brain can actually learn
    # content from (before V2 a link was 5 numbers: two links with the same
    # overlap count were indistinguishable). Strings hash to one bit each.
    f["dom"] = dom_key(url)
    he, la, _ = _scripts_of(anchor or "")
    if he > la:
        f["anchor_script"] = "he"
    elif la:
        f["anchor_script"] = "latin"
    if any(d in ul for d in _WIKI_FAMILY):
        f["wiki"] = 1
    for w in sorted(set(re.findall(r"[\w֐-׿]{3,}", al)))[:8]:
        f["a:" + w] = 1
    return f


def is_primary_source(url):
    ul = url.lower()
    return any(h in ul for h in PRIMARY_HINTS)


# ------------------------------------------- hybrid guide (track SWARM-M)
# score = (1 - t) * code_prior + t * brain_score  -- see the module header.
TRUST_BIRTH = 0.1
TRUST_MAX = 0.95
TRUST_MIN_OBS = 3        # per ledger, before the edge is believed
TRUST_EMA_ALPHA = 0.25

W_PRIOR_OVERLAP = 0.5
W_PRIOR_P5 = 0.3
W_PRIOR_DIVERSITY = 0.2

_WIKI_FAMILY = ("wikipedia.org", "wiktionary.org", "wikiquote.org",
                "wikibooks.org", "wikinews.org", "wikisource.org",
                "wikivoyage.org",
                # FIX3 (live scar a dev question): wikidata Special:EntityPage and
                # donate.wikimedia /w/ pages were crawled as if articles
                "wikidata.org", "wikimedia.org")
_WIKI_LANG_RE = re.compile(
    r"^([a-z][a-z-]*)\.(?:wikipedia|wiktionary|wikiquote|wikibooks|"
    r"wikinews|wikisource|wikivoyage)\.org$")

# Words that carry no discriminating signal (stopwords both languages).
_GUIDE_STOP = {
    "מי", "מה", "את", "של", "על", "עם", "או", "גם", "לא", "כן", "הוא",
    "היא", "הם", "הן", "היו", "היי", "זה", "זאת", "אלה", "כל", "יש",
    "אין", "the", "a", "an", "of", "in", "on", "and", "or", "is", "are",
    "was", "were", "who", "what", "which", "that", "this", "by", "for",
    "to", "from", "with", "as", "at", "be", "been", "wiki", "wikipedia",
    # question-frame words (measured 22:55: מאחורי counted as a topic word)
    "מאחורי", "היה", "היתה", "הייתה", "which", "whom", "whose", "how", "when",
    "where", "why", "did", "does", "do"}
_ORGAN_PLACEHOLDER_RE = re.compile(r"^\[.*\]$")   # "[BLANK]", "[UNK]"


def _scripts_of(text):
    """Count letters by script: (hebrew, latin, other)."""
    he = lat = other = 0
    for ch in text:
        if "֐" <= ch <= "׿":
            he += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            lat += 1
        elif ch.isalpha():
            other += 1
    return he, lat, other


def _is_wiki_meta(url):
    """Namespace/meta pages: ויקיפדיה:, מיוחד:, Talk:, Special:, /w/ scripts.
    wikidata.org/wiki/<item> is a structured-data record, never prose
    evidence (FIX3: its Special:EntityPage won a top pick on a dev question)."""
    p = urllib.parse.urlparse(url)
    host = p.netloc.lower()
    if not any(host == d or host.endswith("." + d) for d in _WIKI_FAMILY):
        return False
    path = urllib.parse.unquote(p.path)
    if path.startswith("/w/"):
        return True
    if host.endswith("wikidata.org") and path.startswith("/wiki/"):
        return True
    # a wiki's front page is chrome, not evidence (measured AFTER2: at the
    # encyclopedic p5 it won picks on 2 of 7 bench runs)
    if path.rstrip("/") in ("/wiki/עמוד_ראשי", "/wiki/Main_Page"):
        return True
    m = re.match(r"^/wiki/(.+)", path)
    if not m:
        return False
    return ":" in m.group(1)


def _wiki_lang(url):
    m = _WIKI_LANG_RE.match(domain_of(url))
    return m.group(1) if m else None


class Lemmatizer:
    """dictabert-joint via the organ pack (spec §8, :8731 /organ/joint).
    "והמסיבות" must match "מסיבה". Falls back to raw tokens when the
    organ is unreachable -- an organ may never hang the crawl."""

    def __init__(self, url=None):
        self.url = (url or os.environ.get(
            "MIKO_JOINT_URL", "http://127.0.0.1:8731/organ/joint"))
        self.cache = {}
        self.organ_ok = None  # None = untried

    def _fallback(self, text):
        return set(w for w in re.findall(r"[\w֐-׿]{2,}", text.lower())
                   if w not in _GUIDE_STOP)

    def _post(self, sents):
        """POST /organ/joint. Split out so a test can stand in for the organ."""
        data = json.dumps({"sentences": sents}).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=data, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    @staticmethod
    def _parse(resp):
        out = []
        for sent in resp.get("result", []):
            toks = set()
            for t in sent.get("tokens", []):
                for piece in ([t.get("lex", "")] + list(t.get("seg", []))
                              + [t.get("token", "")]):
                    piece = (piece or "").strip().lower()
                    # the organ says "[BLANK]" for OOV/foreign tokens (אינפקטד,
                    # Safari, 2023). Measured 22:55: kept as a lemma it gave every
                    # Latin/numeric link overlap=1 with every Hebrew question.
                    # The raw token piece still carries the word.
                    if _ORGAN_PLACEHOLDER_RE.match(piece):
                        continue
                    if len(piece) >= 2 and piece not in _GUIDE_STOP:
                        toks.add(piece)
            out.append(toks)
        return out

    def _organ_batch(self, sents):
        try:
            out = self._parse(self._post(sents))
            self.organ_ok = True
            return out
        except Exception:
            self.organ_ok = False
            return None

    def lemmas_many(self, texts):
        missing = [t for t in texts if t not in self.cache]
        if missing:
            got = None
            if self.organ_ok is not False:
                got = self._organ_batch(missing)
            if got is None or len(got) != len(missing):
                got = [self._fallback(t) for t in missing]
            for t, s in zip(missing, got):
                self.cache[t] = s
        return [self.cache[t] for t in texts]

    def lemmas(self, text):
        return self.lemmas_many([text])[0]


def question_allows_hebrew(question):
    he, _, _ = _scripts_of(question)
    return he > 0


def _p5_fallback_weight(url):
    ul = url.lower()
    if any(h in ul for h in PRIMARY_HINTS):
        return 1.0
    if any(d in ul for d in _WIKI_FAMILY):
        # encyclopedic first (Iddo's FIX3 order: for "who built/invented"
        # questions Wikipedia outranks SEO farms; measured a dev question: kaza-web's
        # false bullets beat he.wiki at 0.6 vs 0.5)
        return 0.85
    return 0.5


DOMAIN_FAIL_CAP = 2        # fetch failures before a domain is vetoed for the run
MAX_PICKS_PER_DOMAIN = 2   # per ranked_links batch


def _note_fetch_fail(state, p5, url):
    """fetch_fail must teach. Measured 2026-09-25 (run 223409 and 37 more):
    www.discogs.com's robots.txt is a Cloudflare 403 (fail closed), yet the
    fetch_fail branch never touched P5 or the domain count, so discogs kept
    prior 1.0 and won 4/4 picks on every hub page."""
    dom = dom_key(url)
    fc = state.setdefault("fail_count", {})
    fc[dom] = fc.get(dom, 0) + 1
    # V2-B3: a failed fetch spends the domain's budget too (domain_count),
    # so a fail-closed domain cannot keep winning picks on diversity alone
    dc = state.setdefault("domain_count", {})
    dc[dom] = dc.get(dom, 0) + 1
    if p5 is not None:
        try:
            p5.update(url, C_FETCH_FAIL)
        except Exception:
            pass
    return fc[dom]


def _domain_failed(state, url):
    return state.get("fail_count", {}).get(dom_key(url), 0) >= DOMAIN_FAIL_CAP


def _pick_indices(order, candidates, k, max_per_domain=MAX_PICKS_PER_DOMAIN):
    """Top-k of an already-ranked index list, at most max_per_domain per
    domain: a hub's reference list must not spend the whole batch on one
    site (4/4 discogs picks per hub, measured 22:55)."""
    picks, per_dom = [], {}
    for i in order:
        dom = dom_key(candidates[i][0])
        if per_dom.get(dom, 0) >= max_per_domain:
            continue
        per_dom[dom] = per_dom.get(dom, 0) + 1
        picks.append(i)
        if len(picks) >= k:
            break
    return picks


def _common_anchor_terms(candidates, lemmatizer):
    """Terms shared by more than a third of the batch's anchors+paths (FIX3
    round 7): they cannot discriminate THIS page's links. One batched organ
    call; code_prior's per-candidate lemmas then hit the Lemmatizer cache."""
    from collections import Counter
    texts = []
    for u, a in candidates:
        path_words = urllib.parse.unquote(
            urllib.parse.urlparse(u).path).replace("_", " ").replace("/", " ")
        texts.append((a or "") + " " + path_words)
    df = Counter()
    for lemmas in lemmatizer.lemmas_many(texts):
        for t in lemmas:
            df[t] += 1
    thr = max(3, len(candidates) // 3)
    return {t for t, c in df.items() if c > thr}


def code_prior(url, anchor, q_lemmas, allow_he, domain_count,
               lemmatizer, p5_weight=None, fail_count=None, hot_anchors=None,
               q_lemmas_full=None, q_lang=None, src_wiki_lang=None,
               common_terms=None):
    """The guide's hard-rule prior for one candidate link.
    Returns (score in [0,1], reason). score 0.0 = hard-filtered."""
    if _is_wiki_meta(url):
        return 0.0, "wiki-meta"
    if JUNK_LINK_RE.search(url):
        return 0.0, "junk-link"
    dom = dom_key(url)
    if domain_count.get(dom, 0) >= cap_for_domain(dom):
        return 0.0, "domain-capped"
    if fail_count and fail_count.get(dom, 0) >= DOMAIN_FAIL_CAP:
        return 0.0, "domain-failed"
    lang = _wiki_lang(url)
    if lang:
        allowed = {"en", "he"} if allow_he else {"en"}
        if lang not in allowed:
            return 0.0, "wiki-lang:%s" % lang
    path_words = urllib.parse.unquote(
        urllib.parse.urlparse(url).path).replace("_", " ").replace("/", " ")
    he, lat, other = _scripts_of((anchor or "") + " " + path_words)
    foreign = other + (0 if allow_he else he)
    allowed_letters = lat + (he if allow_he else 0)
    if foreign and foreign * 3 >= allowed_letters + foreign:
        return 0.0, "foreign-script"
    link_lemmas = lemmatizer.lemmas((anchor or "") + " " + path_words)
    # bridge matches count at a discount (FIX3, measured AFTER2/3: every
    # 'בינה מלאכותית X' / 'AI artworks' link saturated overlap through the
    # ai bridge and beat the actual answer pages). Terms shared by a third
    # of the batch's anchors carry no signal at all (FIX3 round 7, BM25's
    # IDF -- the model that won MIKO's own 30-query exam): 'AI art' was
    # beating 'History of artificial intelligence' on the raw 'ai' token.
    raw_hits = q_lemmas & link_lemmas
    br_hits = (q_lemmas_full - q_lemmas) & link_lemmas \
        if q_lemmas_full else set()
    if common_terms:
        raw_hits -= common_terms
        br_hits -= common_terms
    overlap = len(raw_hits) + 0.4 * len(br_hits)
    overlap_norm = min(1.0, overlap / 2.0)
    p5 = p5_weight(url) if p5_weight else _p5_fallback_weight(url)
    diversity = 1.0 / (1.0 + domain_count.get(dom, 0))
    score = (W_PRIOR_OVERLAP * overlap_norm + W_PRIOR_P5 * p5
             + W_PRIOR_DIVERSITY * diversity)
    # a link the page's own EVIDENCE points at: the anchor appears inside an
    # extracted claim sentence (FIX3: en.wiki History of AI's SNARC sentence
    # links Marvin Minsky, SNARC and Dean Edmonds -- the answer is one hop
    # away, and a bare 'מרווין מינסקי' anchor has 0 lexical overlap)
    hot = bool(hot_anchors) and (anchor or "") in hot_anchors
    if hot:
        score += 0.3
    # the hop HOME: the same article in the question's language (FIX3: a
    # Hebrew question's verifiable sentence lives on he.wiki מרווין מינסקי;
    # from en.wiki Marvin Minsky that interlanguage link is the way back)
    home = bool(q_lang and lang and src_wiki_lang
                and lang == q_lang and src_wiki_lang != q_lang)
    if home:
        score += 0.25
    return min(1.0, score), "overlap=%d p5=%.2f div=%.2f%s%s" % (
        len(raw_hits), p5, diversity, " hot" if hot else "",
        " home" if home else "")


def _trust_update(state, cand, guide_reward, run_dir, page_reward=None):
    """Friday law: credit the ledger of whoever ranked this page higher --
    the brain or the prior -- with the outcome. t rises only when the
    brain's ledger beats the prior's.

    The ledger reward is the CONTENT yield only (claims verified/rejected,
    dead end, fetch fail). The new-domain and primary-source bonuses are
    properties of the DOMAIN, which the prior's own P5 term chose -- they
    must not land in the brain's ledger. Measured 2026-09-25 run 3:
    with the full page reward the brain's trust inflated to 0.74 by
    walking ynet's gossip sections (+1.0 'primary domain' per page),
    exactly the confound this separation removes."""
    tr = state["trust"]
    bp, pp = cand.get("brain_pos"), cand.get("prior_pos")
    led = None
    if bp is not None and (pp is None or bp < pp):
        led = "brain"
    elif pp is not None and (bp is None or pp < bp):
        led = "prior"
    if led:
        tr["n_" + led] += 1
        if tr["n_" + led] == 1:
            tr[led + "_ema"] = guide_reward
        else:
            tr[led + "_ema"] += TRUST_EMA_ALPHA * (
                guide_reward - tr[led + "_ema"])
    edge = None
    if tr["n_brain"] >= TRUST_MIN_OBS and tr["n_prior"] >= TRUST_MIN_OBS:
        edge = tr["brain_ema"] - tr["prior_ema"]
        tr["t"] = TRUST_BIRTH + (TRUST_MAX - TRUST_BIRTH) * max(
            0.0, math.tanh(edge))
    # trust_t, not t: t is the event's timestamp (measured 22:55: the trust
    # value overwrote it, so trust/brain_step/ranked_links events had no time)
    log_event(run_dir, "trust", trust_t=round(tr["t"], 3), led=led,
              edge=(round(edge, 3) if edge is not None else None),
              n_brain=tr["n_brain"], n_prior=tr["n_prior"],
              guide_reward=round(guide_reward, 3),
              page_reward=(round(page_reward, 3)
                           if page_reward is not None else None))


# -------------------------------------------------------------------- run
def _more_eyes(question, run_dir, add):
    """MIKO v4: more eyes (david/eyes.py): OpenAlex, arXiv, and Wikipedia's own ranking past the top two.
    Her old eyes mostly do not answer from eran4 (DDG closes, Semantic Scholar 429)."""
    if os.environ.get("MIKO_DAVID") != "1" or os.environ.get("MIKO_EYES", "1") == "0":
        return
    if re.search(r"[א-ת]", question or ""):
        return                                   # the new eyes are English indexes
    try:
        from david import eyes as _E
        for name, fn in _E.EYES.items():
            if name == "openalex" and _smart("WORKS"):
                continue                         # SMART: papers come in as their own sources (see _work_seeds)
            res, err = fn(question)
            log_event(run_dir, "seed_eye", eye=name, n=len(res), error=err)
            for r in res:
                if _E.on_topic(question, r.get("title", "")):
                    add(r["url"], name, r.get("title", ""))
        res, err = _E.wikipedia_more(question, "en", 4)
        log_event(run_dir, "seed_eye", eye="wiki-search-more", n=len(res), error=err)
        for i, r in enumerate(res):              # ranked past the top two: an area hit, never a tier-0 seed
            add(r["url"], "wiki-search-more", r.get("title", ""), ws_rank=2 + i, ws_how="more")
    except Exception as e:
        log_event(run_dir, "david_error", where="eyes", error="%s: %s" % (type(e).__name__, str(e)[:160]))


def _gather_seeds_real(question, run_dir, ddg_n=8, entities=None, sources=None):
    """sources (v3-B): the seed sources to ask, in trust order (default all four)."""
    sources = list(sources or ("ddg", "wiki-search", "entities", "scholar"))
    seeds = []
    seen = set()

    def add(url, source, title="", **extra):
        if JUNK_LINK_RE.search(url) or _is_wiki_meta(url):
            return  # seeds obey the same guide rules as crawled links
        nu = normalize_url(url)
        if nu in seen:
            return
        seen.add(nu)
        seeds.append(dict({"url": url, "source": source,
                           "title": _guard_one(title or "", url)}, **extra))

    ents = {"v": entities}

    def _ddg():
        if os.environ.get("MIKO_NO_DDG") == "1":   # 05.12.2026: the switch run.sh always set, read at last
            log_event(run_dir, "seed_ddg", n=0, error="switched off (MIKO_NO_DDG=1)")
            return
        if _eye_closed("ddg"):
            log_event(run_dir, "seed_ddg", n=0, error="eye resting: failed %d runs in a row" % EYE_FAILS)
            return
        ddg_results, ddg_err = ddg_seeds(question, n=ddg_n)
        _eye_note("ddg", bool(ddg_results) or not ddg_err)
        log_event(run_dir, "seed_ddg", n=len(ddg_results), error=ddg_err)
        for r in ddg_results:
            add(r["url"], "ddg-search", r.get("title", ""))

    def _wiki():
        ws_results, ws_err = wiki_search_seeds(question, question_allows_hebrew(question))
        log_event(run_dir, "seed_wiki_search", n=len(ws_results), error=ws_err,
                  hits=[{"title": r["title"], "how": r.get("ws_how"), "rank": r.get("ws_rank")}
                        for r in ws_results])
        for r in ws_results:
            # v3: ws_rank/ws_how reach order_seeds (before, add() dropped ws_rank,
            # so the 'past top-2' tier rule never fired)
            add(r["url"], "wiki-search", r.get("title", ""),
                ws_rank=r.get("ws_rank", 0), ws_how=r.get("ws_how", ""))

    def _ents():
        if ents["v"] is not None:          # v3-B: chochmah already asked (no second LLM call)
            ent_err = None
        else:
            ents["v"], ent_err = (suggest_entities(question) if live_endpoints()
                                  else ([], "skipped: every LLM endpoint dead (circuit open)"))
        log_event(run_dir, "seed_entities", entities=ents["v"], error=ent_err)
        for e in ents["v"]:
            wiki_url = "https://en.wikipedia.org/wiki/%s" % urllib.parse.quote(
                e.strip().replace(" ", "_"))
            add(wiki_url, "wikipedia-guess (entity: %s)" % e, e)

    def _scholar():
        if _eye_closed("semanticscholar"):
            log_event(run_dir, "seed_semanticscholar", n=0, error="eye resting: failed %d runs in a row" % EYE_FAILS)
            return
        ss_query = " ".join(ents["v"][:4]) if ents["v"] else question
        ss_results, ss_err = semanticscholar_search(ss_query, n=5)
        _eye_note("semanticscholar", bool(ss_results) or not ss_err)
        log_event(run_dir, "seed_semanticscholar", n=len(ss_results), error=ss_err)
        for r in ss_results:
            if r.get("url"):
                add(r["url"], "semanticscholar", r.get("title", ""))

    fns = {"ddg": _ddg, "wiki-search": _wiki, "entities": _ents, "scholar": _scholar}
    for src in sources:
        if src in fns:
            fns[src]()
    _more_eyes(question, run_dir, add)
    return order_seeds(question, seeds)


def gather_seeds(question, run_dir, ddg_n=8, entities=None, sources=None):
    """exam tool: with MIKO_SEED_CACHE every arm of a question starts from the same seeds."""
    sc = os.environ.get("MIKO_SEED_CACHE")
    if not sc:
        return _gather_seeds_real(question, run_dir, ddg_n=ddg_n, entities=entities, sources=sources)
    import hashlib as _hl
    key = _hl.sha256((question + "|" + os.environ.get("MIKO_SEED_SET", "")).encode("utf-8")).hexdigest()[:24]
    path = os.path.join(sc, key + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            seeds = json.load(fh)
        log_event(run_dir, "seeds_from_cache", n=len(seeds), set=os.environ.get("MIKO_SEED_SET", ""))
        return seeds
    seeds = _gather_seeds_real(question, run_dir, ddg_n=ddg_n, entities=entities, sources=sources)
    os.makedirs(sc, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(seeds, fh, ensure_ascii=False)
    return seeds


# SMART: what a resumed run needs back (the paper asks already made, the subject's one-line description ...)
_SMART_KEYS = ("qkey", "subjects", "api_seeds", "refill_plan", "refills", "works_queued", "gloss",
               "web_since_refill", "smart_n", "new_fact_ids", "run_fact_ids", "arms_run", "asks_planned",
               "cited_asked", "works_pool", "oa_asks", "asks_resting", "asks_cached", "paper_pages_queued",
               "bare_pool", "bare_queued",
               "phrases", "phrases_asked", "phrases_titled")


def _payload(state, brain):
    return {"version": 2, "question": state["question"],
            "max_pages": state["max_pages"], "max_minutes": state["max_minutes"],
            "k_links": state["k_links"], "run_id": state["run_id"],
            "elapsed_base": time.time() - state["t0"],
            "seed_queue": state["seed_queue"], "dig_stack": state["dig_stack"],
            "visited": sorted(state["visited"]),
            "pages_read": state["pages_read"],
            "claims_by_url": state["claims_by_url"],
            "errors": state["errors"], "domain_count": state["domain_count"],
            "fail_count": state.get("fail_count", {}),
            "max_depth_reached": state["max_depth_reached"],
            "reformulations": state["reformulations"],
            "current_query": state["current_query"],
            "recent_yields": state["recent_yields"],
            "reward_parts": state["reward_parts"],
            "trust": state["trust"],
            "fresh_brain": state.get("fresh_brain", False),
            "keep_run_brain": state.get("keep_run_brain", True),
            "raw_question": state.get("raw_question", state["question"]),
            "smart": {k: state[k] for k in _SMART_KEYS if k in state},
            # v3: the 4.3 MB per-run brain pickle is opt-in (--keep-run-brain);
            # otherwise state.json points at the persistent mind
            "brain": (brain.state() if state.get("keep_run_brain", True)
                      else {"__mind__": "MIKO_STATE_DIR", "kind": brain.KIND})}


def _v2_credit(brain, cand, outcome, run_dir):
    """V2-P2 dense credit: the page this candidate led to was read; its gate
    verdict becomes that candidate's target (brains without credit: no-op)."""
    if cand.get("step_id") is None or not hasattr(brain, "credit"):
        return
    try:
        err = brain.credit(cand["step_id"], int(cand.get("cand_idx", -1)), outcome)
    except Exception as e:
        log_event(run_dir, "v2_credit_error", error="%s: %s" % (type(e).__name__, e))
        return
    if err is not None:
        log_event(run_dir, "v2_credit", url=cand.get("url"),
                  err=round(float(err), 4), outcome=outcome)


def _seed_item(url, reason, question, title="", top=False, depth=0):
    feats = link_features(url, title or "", question, depth, {})
    return {"url": url, "reason": reason, "depth": depth, "top": bool(top),
            "live_feats": feats}


def _live_observe(cand, reward):
    """Non-neural update. The ranker records its score before the weights move."""
    try:
        feats = cand.get("live_feats") if isinstance(cand, dict) else None
        if not isinstance(feats, dict):
            return
        import live_rank
        live_rank.get_live().observe(
            feats, reward,
            neural=cand.get("neural_brain"),
            links_unit=cand.get("neural_links"))
    except Exception:
        return


def _env_flag(name):
    return os.environ.get(name, "") not in ("", "0", "false", "no")


def _brain_counter(brain):
    for a in ("step", "steps"):
        v = getattr(brain, a, None)
        if isinstance(v, int):
            return v
    return None


def _brain_norm(brain):
    try:
        from mind_store import weights_norm  # noqa: PLC0415
        return round(weights_norm(brain.state()), 6)
    except Exception:
        return None


def _open_mind(run_dir, fresh):
    """(MindStore|None, mind_state, round). fresh -> no store at all."""
    if fresh:
        return None, {}, 0
    from mind_store import MindStore  # noqa: PLC0415
    ms = MindStore()
    st, rnd = ms.load()
    return ms, st, rnd


def _brain_from_mind(mind_st, run_dir):
    """The persistent brain, or a newborn one when the mind is empty or of
    another kind (never silent)."""
    bst = (mind_st or {}).get("brain")
    if bst:
        try:
            return load_brain(bst), "resumed"
        except Exception as e:   # kind mismatch (MIKO_BRAIN changed): born, said out loud
            log_event(run_dir, "mind_brain_refused", error="%s: %s" % (type(e).__name__, e))
    return load_brain(None), "newborn"


def door_begin(question, max_pages=10, max_minutes=8.0, k_links=4,
               resume_dir=None, brain=None, fresh_brain=None,
               keep_run_brain=None, gather=True):
    """v3-B: the setup half of run_door (mind, brain, state, seeds when gather).
    Returns the door handle D used by door_crawl / door_finish (miko_tree.py drives them)."""
    logic_mod = _load_logic()
    lemmatizer = Lemmatizer()
    t0 = time.time()
    _LLM_DEAD.clear()
    _LLM_FALLBACK_LOGGED[0] = False
    _RUN_BRIDGE.clear()
    _DDG_DEAD.clear()
    _STATE["mind_adds"] = None
    fresh_brain = _env_flag("MIKO_FRESH_BRAIN") if fresh_brain is None else bool(fresh_brain)
    keep_run_brain = (_env_flag("MIKO_KEEP_RUN_BRAIN") if keep_run_brain is None
                      else bool(keep_run_brain))
    raw_question = question
    mind, mind_st, mind_round = None, {}, 0
    brain_given = brain is not None

    if resume_dir:
        run_dir = resume_dir
        with open(os.path.join(run_dir, "state.json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        fresh_brain = bool(saved.get("fresh_brain", fresh_brain))
        keep_run_brain = bool(saved.get("keep_run_brain", keep_run_brain))
        raw_question = saved.get("raw_question", saved["question"])
        bst = saved.get("brain")
        if isinstance(bst, dict) and "__pickle__" in bst \
                and os.path.exists(os.path.join(run_dir, bst["__pickle__"])):
            with open(os.path.join(run_dir, bst["__pickle__"]), "rb") as fh:
                bst = pickle.load(fh)
            brain = load_brain(bst)  # unknown kind refuses resume
            if not fresh_brain:
                mind, mind_st, mind_round = _open_mind(run_dir, False)
        elif isinstance(bst, dict) and "__mind__" in bst:
            # no per-run pickle: the brain resumes from the persistent mind
            # (what it learned before the kill went there on SIGTERM)
            mind, mind_st, mind_round = _open_mind(run_dir, fresh_brain)
            brain = (_brain_from_mind(mind_st, run_dir)[0] if not fresh_brain
                     else load_brain(None))
        else:
            brain = load_brain(bst)  # unknown kind refuses resume
        state = {"question": saved["question"], "max_pages": saved["max_pages"],
                 "max_minutes": saved["max_minutes"], "k_links": saved["k_links"],
                 "run_id": saved["run_id"],
                 "t0": time.time() - saved.get("elapsed_base", 0.0),
                 "seed_queue": saved["seed_queue"], "dig_stack": saved["dig_stack"],
                 "visited": set(saved["visited"]),
                 "pages_read": saved["pages_read"],
                 "claims_by_url": saved["claims_by_url"],
                 "errors": saved["errors"], "domain_count": saved["domain_count"],
                 "fail_count": saved.get("fail_count", {}),
                 "max_depth_reached": saved["max_depth_reached"],
                 "reformulations": saved["reformulations"],
                 "current_query": saved["current_query"],
                 "recent_yields": saved["recent_yields"],
                 "reward_parts": saved["reward_parts"],
                 "trust": saved.get("trust") or
                 {"t": TRUST_BIRTH, "brain_ema": 0.0, "prior_ema": 0.0,
                  "n_brain": 0, "n_prior": 0}}
        log_event(run_dir, "resume", elapsed_base=saved.get("elapsed_base", 0.0),
                  pages_read=len(state["pages_read"]), fresh_brain=fresh_brain,
                  mind_round=mind_round)
        _STATE["run_dir"] = run_dir
        state.update(saved.get("smart") or {})
        _open_kb(state, run_dir, fresh_brain)
        probe_endpoints(run_dir)
    else:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + slugify(question)
        run_dir = os.path.join(RUNS_DIR, run_id)
        if os.path.exists(run_dir):       # two runs in the same second (v3 concurrency)
            run_dir += "-%d" % os.getpid()
            run_id += "-%d" % os.getpid()
        os.makedirs(run_dir, exist_ok=True)
        _STATE["run_dir"] = run_dir
        question = clean_question(question)
        brain_origin = "given"
        if brain is None:
            mind, mind_st, mind_round = _open_mind(run_dir, fresh_brain)
            if fresh_brain:
                brain, brain_origin = load_brain(None), "fresh (--fresh-brain)"
            else:
                brain, brain_origin = _brain_from_mind(mind_st, run_dir)
        state = {"question": question, "max_pages": max_pages,
                 "max_minutes": max_minutes, "k_links": k_links,
                 "run_id": run_id, "t0": t0,
                 "seed_queue": [], "dig_stack": [], "visited": set(),
                 "pages_read": [], "claims_by_url": {}, "errors": [],
                 "domain_count": {}, "fail_count": {}, "max_depth_reached": 0,
                 "reformulations": 0, "current_query": question,
                 "recent_yields": [],
                 "trust": (dict(mind_st["trust"]) if mind_st.get("trust")
                           else {"t": TRUST_BIRTH, "brain_ema": 0.0,
                                 "prior_ema": 0.0, "n_brain": 0, "n_prior": 0}),
                 "reward_parts": {"verified_claims": 0, "unverified_claims": 0,
                                  "rejected_claims": 0, "new_domains": 0,
                                  "primary_pages": 0, "contradictions_resolved": 0,
                                  "dead_ends": 0, "fetch_fails": 0}}
        log_event(run_dir, "start", question=question, raw_question=raw_question,
                  max_pages=max_pages,
                  max_minutes=max_minutes, k_links=k_links,
                  brain=brain.KIND, logic_layer=bool(logic_mod),
                  brain_v2=bool(getattr(brain, "V2", False)),
                  brain_load_error=getattr(__import__("brain_stub"), "LAST_LOAD_ERROR", None),
                  fleet=[e[0] for e in fleet_endpoints()])
        log_event(run_dir, "mind_load", origin=brain_origin, fresh_brain=fresh_brain,
                  state_dir=(mind.folder if mind else None), round=mind_round,
                  runs_lived=int(mind_st.get("runs", 0)),
                  trust_t=round(state["trust"]["t"], 4),
                  n_brain=state["trust"].get("n_brain"), n_prior=state["trust"].get("n_prior"),
                  p5_domains=len(mind_st.get("p5") or {}),
                  p5_wikipedia=(mind_st.get("p5") or {}).get("wikipedia.org"),
                  brain_step=_brain_counter(brain),
                  weights_norm=_brain_norm(brain))
        probe_endpoints(run_dir)
        _open_kb(state, run_dir, fresh_brain)
        if gather:
            _door_seed_queue(question, run_dir, brain, state, gather_seeds(question, run_dir))
    allow_he = question_allows_hebrew(state["question"])
    p5 = None
    if logic_mod is not None and hasattr(logic_mod, "SourcePrior"):
        p5 = logic_mod.SourcePrior(
            path=os.path.join(run_dir, "p5_prior.json"))
        if mind_st.get("p5"):          # v3: the domain prior the mind learned before
            p5.weights.update(mind_st["p5"])
        if hasattr(logic_mod, "set_prior"):
            logic_mod.set_prior(p5)
    p5_weight = p5.prior if p5 is not None else None

    try:   # v3: the non-neural live ranker follows the mind (fresh -> per-run, thrown away)
        import live_rank as _LRp
        if fresh_brain:
            _LRp.set_state_path(os.path.join(run_dir, "live_rank.json"))
        else:
            from mind_store import default_state_dir  # noqa: PLC0415
            _LRp.set_state_path(os.environ.get("MIKO_LIVE_STATE")
                                or os.path.join(default_state_dir(), "live_rank.json"))
    except Exception as e:
        log_event(run_dir, "live_rank_path_error", error=str(e))
    state["fresh_brain"] = fresh_brain
    state["keep_run_brain"] = keep_run_brain
    state["raw_question"] = raw_question
    _STATE["run_dir"] = run_dir
    _STATE["keep_run_brain"] = keep_run_brain
    _STATE["mind"] = (mind, brain, state, p5) if mind is not None else None
    _STATE["payload"] = _payload(state, brain)
    deadline = state["t0"] + state["max_minutes"] * 60
    stopped_by = "budget"
    return {"state": state, "brain": brain, "run_dir": run_dir, "deadline": deadline,
            "stopped_by": stopped_by, "p5": p5, "p5_weight": p5_weight, "logic_mod": logic_mod,
            "lemmatizer": lemmatizer, "allow_he": allow_he}


# ------------------------------------------------- SMART: papers as their own sources, and the refill
# The asks: which paper index, which words. The order below is only the starting order: every ask is an arm
# whose reward (evidence per paper read) the reinforcement piece keeps between runs (see _arm_pick).
REFILL_TEMPLATES = ("", "experiment", "controlled", "replication", "no effect", "blind", "measurement", "review")
WORKS_PER_REFILL = 8     # papers queued at one refill (the rest of an index's answer waits in the pool)
MAX_ASKS = 30            # asks per run, all indexes together (env MIKO_REFILLS)
OA_ASKS = 8              # of them to OpenAlex without a key: its free budget is small and per network address
_SM = {"kb": None, "subjects": []}   # this run's knowledge base and subject phrases (door_begin sets them)


def _words_gate(question, title, text=""):
    """may this source be about the question? Its title names the HEAD of the question (one of its first two
    specific words: 'pyramid' / 'shape', 'orgone' / 'accumulator', 'Robert' / 'Pavlita'), or its text carries
    two of the question's specific words, one of them from the head. Two words alone were not enough:
    'A straight razor is a razor with a blade' carried two words of a pyramid question."""
    terms = _specific_terms(question)
    if not terms:
        return True
    tf = _sent_forms(title or "")
    if any(_term_in_x(t, tf) for t in terms[:2]):
        return True
    sf = _sent_forms("%s %s" % (title or "", text or ""))
    hits = sum(1 for t in terms if _term_in_x(t, sf))
    return hits >= min(2, len(terms)) and any(_term_in_x(t, sf) for t in terms[:2])


def _treatment(question, title):
    """RULE the subject is the treatment (causal, evidence.subject_is_treatment): the paper's own title says the
    head of the question was the TREATMENT of a test and names the outcome ('... of horseradish peroxidase after
    incubation of its solution near a pyramidal structure'). Such a paper is a test of the claim: the small model
    is not asked, and an older NO of the small model does not hide it. Off: MIKO_TREAT=0.
    Returns (the words that say so, the kind of outcome) or None."""
    if not _smart("TREAT"):
        return None
    return EV.subject_is_treatment(title or "", _specific_terms(question)[:2])


def _on_subject(question, sentence, title=""):
    """the sentence, or the title of its page, names the head of the question."""
    head = _specific_terms(question)[:2]
    if not head:
        return True
    sf = _sent_forms("%s %s" % (sentence or "", title or ""))
    return any(_term_in_x(t, sf) for t in head)


def _subject_phrases(question, seeds=()):
    """short search phrases for the question's subject, best first: the title of the subject's own
    encyclopedia page when a seed has one ('Pyramid power': the name people give the claim), then the
    question's first specific words. A title counts only when it carries the question's FIRST specific word
    (the head of the question: 'Straight razor' is not the subject of a pyramid question)."""
    terms = _specific_terms(question)
    if not terms:
        return []
    named, bare = [], []
    ranked = sorted(seeds, key=lambda s: (0 if str(s.get("source", "")).startswith("wiki-search") else 1,
                                          s.get("ws_rank", 9)))
    for s in ranked:
        t = re.sub(r"^(?:Wikipedia|OpenAlex|arXiv|PMC)\s+", "", (s.get("title") or "").strip())
        t = re.sub(r"\s*\([^)]*\)", "", t.replace("_", " ")).strip()
        if not t or len(t.split()) > 4 or not _is_encyclopedic(s.get("url", "")):
            continue
        if not _term_in_x(terms[0], _sent_forms(t)):
            continue
        (named if len(t.split()) >= 2 else bare).append(t.lower())
    out = named[:2] + [" ".join(terms[:3])] + ([" ".join(terms[:2])] if len(terms) > 3 else []) + bare[:1]
    uniq = []
    for p in out:
        if p and p not in uniq:
            uniq.append(p)
    return uniq[:4]


def _surprise(state, sp, what):
    """Daat's surprise in this run (her prediction error, measured before each lesson), kept for the report."""
    if isinstance(sp, (int, float)):
        d = state.setdefault("daat_surprise", {})
        n, tot = d.get(what) or (0, 0.0)
        d[what] = [n + 1, tot + float(sp)]


def _sense_paper(dv, state, cand, work, res, run_dir, claims=(), n_verified=0, n_measured=0):
    """the closed loop of Daat on papers: before the judge read it, Daat predicted this paper from its title;
    now the judge's verdict and the grader's count come back as the lived moment (kind 'paper')."""
    if dv is None:
        return
    try:
        if not cand.get("dv"):
            cand["dv"] = dv.paper_note(state["question"], work.get("title") or "", work.get("src") or "")
        sp = dv.sense(state["question"], cand, True, url=res["url"], title=res["title"], claims=claims,
                      n_verified=n_verified, new_domain=False, run=os.path.basename(run_dir),
                      n_measured=n_measured, kind="paper", page_text=(work.get("abstract") or "")[:900])
        log_event(run_dir, "daat", url=res["url"], surprise=sp, paper=True)
        _surprise(state, sp, "paper")
    except Exception as e:
        log_event(run_dir, "david_error", where="sense_paper", error=str(e)[:200])


def _queue_works(state, run_dir, limit=WORKS_PER_REFILL):
    """the next papers from the pool -> seed items that pop before graph links (right behind the top seeds
    already waiting). A paper is dropped when its words do not pass the gate, or when the knowledge base
    remembers it was judged off this question. Returns the number queued."""
    pool = state.setdefault("works_pool", [])
    if not pool:
        return 0
    q, key, kb = state["question"], state.get("qkey", ""), _SM.get("kb")
    at = 0
    while at < len(state["seed_queue"]) and state["seed_queue"][at].get("top"):
        at += 1
    n = looked = 0
    skip = {"seen": 0, "words": 0, "kb_off_topic": 0}
    _dv = _david(run_dir)
    if _dv is not None and len(pool) > 1:
        # Daat (the JEPA) may move ahead a waiting paper she is sure of: from the title alone she predicts
        # whether the abstract will carry a verified sentence or a measurement. A paper she is not sure of keeps
        # the index's place, and she moves nothing while her own running exam does not beat the vanilla twin
        try:
            _sc = _dv.rank_papers(q, [(it["w"].get("url") or "", it["w"].get("title") or "",
                                       it["w"].get("src") or "") for it in pool])
            if _sc:
                _ord = sorted(range(len(pool)), key=lambda i: (-_sc[i], i))
                _moved = sum(1 for pos, i in enumerate(_ord[:limit]) if i != pos)
                _sure = set(state.get("daat_sure") or ())           # each paper is counted once, however
                _sure.update(pool[i]["w"].get("url") or "" for i in range(len(pool)) if _sc[i])   # long it waits
                state["daat_sure"] = sorted(_sure)
                state["daat_moved"] = len(_sure)
                log_event(run_dir, "daat_papers", waiting=len(pool), moved_into_next=_moved,
                          first=[{"title": (pool[i]["w"].get("title") or "")[:70], "score": _sc[i]}
                                 for i in _ord[:3]])
                pool[:] = [pool[i] for i in _ord]
        except Exception as e:
            log_event(run_dir, "david_error", where="rank_papers", error=str(e)[:200])
    while pool and n < limit:
        it = pool.pop(0)
        w = it["w"]
        looked += 1
        if normalize_url(w.get("url") or "") in state["visited"]:
            skip["seen"] += 1
            continue
        if not _words_gate(q, w.get("title") or "", w.get("abstract") or ""):
            skip["words"] += 1
            continue
        if kb is not None and kb.judged_off_topic(w["url"], key) and not _treatment(q, w.get("title")):
            skip["kb_off_topic"] += 1
            continue
        item = _seed_item(w["url"], it.get("reason") or "paper", q, w.get("title") or "", True)
        item["work"] = w
        item["arm"] = it.get("arm")
        item["ask"] = it.get("ask")
        if _dv is not None:
            item["dv"] = _dv.paper_note(q, w.get("title") or "", w.get("src") or "")
        state["seed_queue"].insert(at, item)
        at += 1
        n += 1
    log_event(run_dir, "refill", queued=n, looked=looked, skipped=skip, pool_left=len(pool))
    return n


def _refill_plan(state):
    if "refill_plan" not in state:
        subs = state.get("subjects") or _subject_phrases(state["question"])
        plan, asked = [], set()
        for u in state.get("api_seeds", []):
            asked.add((dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query)).get("search") or "").lower())
            plan.append({"src": "openalex", "kind": "api", "url": u, "arm": "openalex:seed-file"})
        for i, tpl in enumerate(REFILL_TEMPLATES):
            for s in subs[:2]:
                q = (s + " " + tpl).strip()
                if q.lower() not in asked:
                    asked.add(q.lower())
                    plan.append({"src": "openalex", "kind": "search", "q": q, "page": 1,
                                 "arm": "openalex:" + (tpl or "plain")})
            if i == 0:
                for s in subs[:3]:   # the medical library knows a trial's type; it takes the subject's words alone
                    plan.append({"src": "pubmed", "kind": "search", "q": s, "page": 1, "arm": "pubmed:plain"})
                for s in subs[:2]:   # PubMed + preprints, and it searches the full text of open papers
                    plan.append({"src": "epmc", "kind": "search", "q": s, "page": 1, "arm": "epmc:plain"})
            if i in (1, 2) and subs:  # the loosest index last
                plan.append({"src": "crossref", "kind": "search", "q": subs[0] + " " + tpl, "page": 1,
                             "arm": "crossref:" + tpl})
        if subs:                      # papers an index knows by title only: a few are opened at their own address
            plan.append({"src": "crossref", "kind": "bare", "q": subs[0], "page": 1, "arm": "crossref:titles"})
        state["refill_plan"] = plan
        # what earlier runs learned: the field's own names, from the titles of papers that measured something
        kb = _SM.get("kb")
        if kb is not None:
            seen = {}
            for f in kb.facts_of_question(state.get("qkey", "")):
                if f.get("kind") == "paper" and f.get("rank", 0) >= EV.EMPIRICAL_FROM and f.get("title"):
                    seen.setdefault(f.get("url"), f["title"])
            for url, title in sorted(seen.items()):
                _learn_phrases(state, title, url, None)
    return state["refill_plan"]


_PHRASE_STOP = frozenset("the and for with from near into onto over under after before during between about "
                         "its their his her our your this that these those are was were been being has have had "
                         "not due via per new study studies effect effects using use based".split())
LEARNED_PHRASES_PER_RUN = 2   # new asks a run makes with the field's own names
BARE_PAGES_PER_RUN = 3        # papers known by title only that a run opens at their own address


def _title_phrases(title, question):
    """the field's own two-word names in a paper's title: a word of the question with its neighbour
    ('pyramidal structure', 'pyramid effects'). Classic relevance feedback: no model."""
    terms = _specific_terms(question)
    out = []
    # a name does not cross a comma, a colon or a dash ('within a pyramid model--a preliminary study' gave the
    # name 'pyramid model--a' on 05.12.2026)
    for part in re.split(r"[^A-Za-z\s-]+|--+|\s-\s", title or ""):
        words = part.split()
        for a, b in zip(words, words[1:]):
            if len(a) < 3 or len(b) < 3 or a.lower() in _PHRASE_STOP or b.lower() in _PHRASE_STOP:
                continue
            if any(_term_in_x(t, _sent_forms(a)) or _term_in_x(t, _sent_forms(b)) for t in terms):
                ph = ("%s %s" % (a, b)).lower()
                if ph not in out:
                    out.append(ph)
    return out


def _learn_phrases(state, title, url, run_dir):
    """A paper on the question MEASURED something: the two-word names in its title are counted. A name ONE such
    paper carries is asked of the titles-only route (cheap, and every title it brings is still judged): that is
    how the rest of a series is found when no index gives abstracts. A name TWO such papers share becomes an ask
    to the libraries (Europe PMC, OpenAlex) at the head of the plan. Measured 05.12.2026: 'pyramidal structure'
    (from the titles of one group's papers) brought the enzyme experiments of another group, which the popular
    name 'pyramid power' never found. Returns the number of names learned (shared by two papers) now."""
    if "refill_plan" not in state:
        return 0
    seen = state.setdefault("phrases", {})
    asked = state.setdefault("phrases_asked", [])
    titled = state.setdefault("phrases_titled", [])
    subs = [x.lower() for x in (state.get("subjects") or [])]
    new = 0
    for ph in _title_phrases(title, state["question"]):
        urls = seen.setdefault(ph, [])
        if url not in urls:
            urls.append(url)
        if ph in subs:
            continue
        if ph not in titled and len(titled) < LEARNED_PHRASES_PER_RUN:
            titled.append(ph)
            state["refill_plan"].insert(0, {"src": "crossref", "kind": "bare", "q": ph, "page": 1,
                                            "arm": "crossref:learned-titles"})
            if run_dir:
                log_event(run_dir, "phrase_titles", phrase=ph)
        if len(urls) < 2 or ph in asked or len(asked) >= LEARNED_PHRASES_PER_RUN:
            continue
        asked.append(ph)
        new += 1
        state["refill_plan"][0:0] = [
            {"src": "epmc", "kind": "search", "q": ph, "page": 1, "arm": "epmc:learned"},
            {"src": "openalex", "kind": "search", "q": ph, "page": 1, "arm": "openalex:learned"}]
        if run_dir:
            log_event(run_dir, "phrase_learned", phrase=ph, from_papers=len(urls))
    return new


def _only_the_name(state, title):
    """the title is nothing but the subject's name ('Pyramid Power': on 05.12.2026 that was a food-pyramid
    column in Nutrition Today and a news piece in Nature, and the small judge said YES to both)."""
    words = sorted(w for w in re.findall(r"[a-z]+", (title or "").lower()) if len(w) > 2 and w not in _PHRASE_STOP)
    return any(words == sorted(p.lower().split()) for p in (state.get("subjects") or []))


def _bare_score(state, title):
    """which title-only paper is opened first: one whose title carries a name already seen in the title of a
    paper that MEASURED something this run, then one with more of the question's own words."""
    low = (title or "").lower()
    tf = _sent_forms(title or "")
    known = sum(1 for ph in (state.get("phrases") or {}) if ph in low)
    return 2.0 * min(known, 2) + min(3, sum(1 for t in _specific_terms(state["question"]) if _term_in_x(t, tf)))


def _queue_bare(state, run_dir, limit=2):
    """papers an index knows by title only. One is opened at its own address when its TITLE carries every word
    of the subject's name and the judge lets the title in; the page itself is then judged like any web page
    before a sentence is taken from it. Returns the number queued."""
    pool = state.setdefault("bare_pool", [])
    q, key, kb = state["question"], state.get("qkey", ""), _SM.get("kb")
    n = 0
    pool.sort(key=lambda it: -_bare_score(state, it["w"].get("title")))       # stable: the index's order within
    while pool and n < limit and state.get("bare_queued", 0) < BARE_PAGES_PER_RUN:
        it = pool.pop(0)
        w = it["w"]
        url, title = w.get("url") or "", w.get("title") or ""
        if not url or normalize_url(url) in state["visited"] or not _own_page(q, title):
            continue
        if _only_the_name(state, title):
            log_event(run_dir, "bare_off_topic", url=url, title=title[:120], why="the title is only the subject's name")
            continue
        if kb is not None and (kb.judged_off_topic(url, key) or kb.known_dead(url) or kb.read_before(url, key)):
            continue
        ok, why = _work_relevant(q, title, "", state.get("gloss", ""))
        if not ok:
            if kb is not None:
                kb.add_visit(url=url, qkey=key, kind="work", ok=1, relevant=0, error=("title: " + why)[:80])
            log_event(run_dir, "bare_off_topic", url=url, title=title[:120], why=why)
            continue
        item = _seed_item(url, "paper page (an index knows it by title only)", q, title, True)
        item.update({"paper_page": True, "bare": True, "paper_meta": _work_meta(w), "paper_abstract": "",
                     "paper_url": url, "arm": it.get("arm"), "ask": it.get("ask")})
        state["seed_queue"].insert(0, item)
        state["bare_queued"] = state.get("bare_queued", 0) + 1
        n += 1
        log_event(run_dir, "bare_queued", url=url, title=title[:120])
    return n


def _refill(state, run_dir):
    """The frontier is dry (or it is the papers' turn) and budget is left: more papers from the pool, and when
    the pool is empty the next ask to a paper index (05.12.2026: runs ended after 1 of their 25 minutes and
    still said 'stopped by budget'). An ask this machine already made today is answered from its cache and
    costs no budget. Returns the number of papers queued."""
    if not (_smart("WORKS") and _smart("REFILL")):
        return 0
    try:
        from david import eyes as _E
    except Exception as e:
        log_event(run_dir, "refill_error", error=str(e)[:160])
        return 0
    pool = state.setdefault("works_pool", [])
    known = state.setdefault("works_queued", [])
    plan = _refill_plan(state)
    max_asks = int(os.environ.get("MIKO_REFILLS", MAX_ASKS))
    oa_max = int(os.environ.get("MIKO_OA_ASKS", 20 if os.environ.get("OPENALEX_API_KEY") else OA_ASKS))
    queued = _queue_works(state, run_dir) or _queue_bare(state, run_dir)
    while not queued and plan and state.get("refills", 0) < max_asks:
        ask = _arm_pick(state, plan, run_dir)
        src = ask.get("src", "openalex")
        if ask["kind"] == "api":
            kw = {"api_url": ask["url"]}
        elif ask["kind"] == "cites":
            kw = {"cites": ask["id"], "n": 25}
        elif ask["kind"] == "bare":
            kw = {"query": ask["q"], "n": 20, "bare": True}
            if ask.get("page", 1) > 1:
                kw["page"] = ask["page"]
        else:
            kw = {"query": ask["q"], "n": _E.PAPER_BATCH.get(src, 20), "page": ask.get("page", 1)}
        if _E.cached(src, **kw) is None:                   # a new ask: it costs the index's budget
            if src == "openalex" and state.get("oa_asks", 0) >= oa_max:
                continue                                   # over its small budget for one run: not asked
            if _E.resting(src):
                state["asks_resting"] = state.get("asks_resting", 0) + 1
                continue                                   # that index said it is out of budget: not asked
        try:
            works, err, from_cache = _E.ask_papers(src, **kw)
        except Exception as e:                             # an eye must never stop the run
            works, err, from_cache = [], "%s: %s" % (type(e).__name__, str(e)[:120]), False
        if from_cache:
            state["asks_cached"] = state.get("asks_cached", 0) + 1
        else:
            state["refills"] = state.get("refills", 0) + 1
            if src == "openalex":
                state["oa_asks"] = state.get("oa_asks", 0) + 1
        reason = "paper (%s: %s)" % (src, ask.get("q") or ask.get("why") or "seed list")
        fresh = 0
        for w in works:
            nu = normalize_url(w.get("url") or "")
            if not nu or nu in state["visited"] or nu in known:
                continue
            known.append(nu)
            (state.setdefault("bare_pool", []) if w.get("bare") else pool).append(
                {"w": w, "reason": reason, "arm": ask.get("arm"), "ask": ask})
            fresh += 1
        log_event(run_dir, "paper_ask", ask={k: v for k, v in ask.items() if k != "url"}, found=len(works),
                  new=fresh, error=err, cached=from_cache)
        if err and src != "openalex" and not ask.get("again") and not _E.resting(src):
            plan.append(dict(ask, again=1))        # a free index that hiccuped (a timeout, HTTP 503): once more, later
        if ask["kind"] == "search" and src != "openalex" and ask.get("page", 1) < 2 \
                and len(works) >= _E.PAPER_BATCH.get(src, 20):
            _next_page(state, ask, False)                  # a rich free ask: its next page, later
        queued = _queue_works(state, run_dir) or _queue_bare(state, run_dir)
    state["web_since_refill"] = 0
    return queued


WEB_PAGES_PER_REFILL = 3     # after this many web pages the paper index is asked again (papers get their turn)


# REINFORCEMENT over the kinds of ask (a bandit, UCB1 form; classic, no model). An 'arm' is an index with a way
# of asking it ('crossref:titles', 'epmc:learned', 'pubmed:plain'). Its reward is the evidence value of each
# paper it brought (0 for a paper judged off the question). The lesson is kept between runs in
# state/kb/arms.jsonl (append-only text). Off: MIKO_ARMS=0 (the plan's own order).
ARMS_FILE = "arms.jsonl"
ARM_WINDOW = 4                            # the next ask is the best of this many at the head of the plan
ARM_PRIOR_N, ARM_PRIOR_MEAN = 2.0, 1.0    # a kind never tried counts as two papers worth 1.0 each (optimism)
ARM_BONUS = 0.5                           # how much a kind tried little is preferred
ARM_MAX_PAGE = 4                          # an ask whose papers carried evidence gets its next page, up to this


def _arms_prior(state):
    """what each kind of ask brought in earlier runs, all questions together: {arm: [papers, value]}."""
    if "arms_prior" not in state:
        prior = {}
        folder = getattr(_SM.get("kb"), "folder", None)
        if folder:
            try:
                with open(os.path.join(folder, ARMS_FILE), encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                            a = prior.setdefault(str(r["arm"]), [0, 0.0])
                            a[0] += int(r.get("n", 0))
                            a[1] += float(r.get("sum", 0.0))
                        except (ValueError, KeyError, TypeError):
                            continue
            except OSError:
                pass
        state["arms_prior"] = prior
    return state["arms_prior"]


def _arm_score(state, arm):
    """the mean value of one paper this kind of ask brought (earlier runs + this run, with the optimistic
    prior) plus the bonus for a kind tried little."""
    prior = _arms_prior(state)
    run_all = state.get("arms_run") or {}
    pn, ps = prior.get(arm, (0, 0.0))
    run = run_all.get(arm) or {"n": 0, "sum": 0.0}
    n, v = pn + run["n"], ps + run["sum"]
    total = sum(x[0] for x in prior.values()) + sum(x["n"] for x in run_all.values())
    return (v + ARM_PRIOR_N * ARM_PRIOR_MEAN) / (n + ARM_PRIOR_N) + ARM_BONUS * math.sqrt(math.log(total + 2.0) / (n + 1.0))


def _arm_pick(state, plan, run_dir=None):
    """which ask next: among the first few of the plan, the kind of ask that has paid best so far."""
    if not _smart("ARMS") or len(plan) < 2:
        return plan.pop(0)
    win = plan[:ARM_WINDOW]
    best = max(range(len(win)), key=lambda i: (_arm_score(state, win[i].get("arm") or "?"), -i))
    if best and run_dir:
        state["arm_jumps"] = state.get("arm_jumps", 0) + 1
        log_event(run_dir, "arm_pick", arm=win[best].get("arm"), score=round(_arm_score(state, win[best].get("arm") or "?"), 3),
                  over=win[0].get("arm"), over_score=round(_arm_score(state, win[0].get("arm") or "?"), 3))
    return plan.pop(best)


def _ask_key(ask):
    return "%s|%s|%s|%d" % (ask.get("kind"), ask.get("src", "openalex"), ask.get("q") or "", ask.get("page", 1))


def _next_page(state, ask, at_head):
    """plan the next page of this ask, once per run. Planned already and still waiting: at_head moves it to the
    head of the plan. -> True when it was planned now."""
    plan = state.get("refill_plan")
    if plan is None:
        return False
    nxt = {k: v for k, v in dict(ask, page=ask.get("page", 1) + 1).items() if k not in ("next_asked", "again")}
    key = _ask_key(nxt)
    planned = state.setdefault("asks_planned", [])
    if key in planned:
        for i, a in enumerate(plan):
            if at_head and i and _ask_key(a) == key:
                plan.insert(0, plan.pop(i))
                break
        return False
    planned.append(key)
    plan.insert(0 if at_head else len(plan), nxt)
    return True


def _arm_reward(state, cand, reward):
    """what the paper this ask brought was worth. An ask whose paper carried evidence gets its next page at
    the head of the plan (once): the reward decides where the rest of the budget goes."""
    arm = cand.get("arm") if isinstance(cand, dict) else None
    if not arm:
        return
    a = state.setdefault("arms_run", {}).setdefault(arm, {"n": 0, "sum": 0.0})
    a["n"] += 1
    a["sum"] = round(a["sum"] + float(reward), 4)
    ask = cand.get("ask")
    if reward > 0 and _smart("ARMS") and isinstance(ask, dict) and ask.get("kind") in ("search", "bare") \
            and ask.get("src") in ("crossref", "pubmed") and ask.get("page", 1) < ARM_MAX_PAGE:
        _next_page(state, ask, True)


def _arms_save(state, run_dir):
    """this run's lesson per kind of ask, appended to the file the next run reads. -> the table as it now stands."""
    run_all = state.get("arms_run") or {}
    folder = getattr(_SM.get("kb"), "folder", None)
    prior = _arms_prior(state)                 # read BEFORE this run is appended (else it counts twice)
    if run_all and folder and _smart("ARMS"):
        try:
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, ARMS_FILE), "a", encoding="utf-8") as fh:
                for arm in sorted(run_all):
                    fh.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "qkey": state.get("qkey", ""),
                                         "arm": arm, "n": run_all[arm]["n"], "sum": run_all[arm]["sum"]},
                                        ensure_ascii=False, sort_keys=True) + "\n")
        except OSError as e:
            log_event(run_dir, "smart_error", where="arms_save", error=str(e)[:160])
    table = {}
    for arm in sorted(set(run_all) | set(prior)):
        pn, ps = prior.get(arm, (0, 0.0))
        r = run_all.get(arm) or {"n": 0, "sum": 0.0}
        table[arm] = {"papers": pn + r["n"], "value": round(ps + r["sum"], 2),
                      "this_run": [r["n"], r["sum"]], "score": round(_arm_score(state, arm), 3)}
    return table


def _verbatim_in(claim, text):
    """word for word in the text (white space aside)."""
    c = re.sub(r"\s+", " ", claim or "").strip()
    return bool(c) and c in re.sub(r"\s+", " ", text or "")


def _number_notes(text):
    """the deterministic number checks on a text (numcheck.py), as plain lines: 'ok: ...' / 'FAIL: ...'."""
    return [("ok: " if c.get("ok") else "FAIL: ") + c["note"] for c in NC.check_text(text or "")]


# what one verified sentence of each evidence grade is worth to the ask that found it (and, with the
# reinforcement piece, to the run's reward): an experiment with a control outweighs any number of say-sos
EVIDENCE_VALUE = {"anecdote": 0.3, "uncontrolled": 1.0, "controlled": 2.0, "blinded": 3.0, "replicated": 3.0}


BACKGROUND_LINES = 12        # background sentences in a graded finding (the evidence comes first)
PAPER_PAGES_PER_RUN = 4      # full texts opened per run: each is one fetch that may fail (a publisher's wall)


def _queue_paper_page(state, work, cand, run_dir):
    """A paper judged on the question whose abstract carried a MEASUREMENT: its own page (the full text: the
    numbers, the controls, the null results the abstract leaves out) is read next, as a web page graded with the
    paper's own design. Measured 05.12.2026: 'Natural Science' pages open in 2 s and give sentences such as
    'no significant difference between ... (p = 0.088)'."""
    url = work.get("page") or work.get("url") or ""
    if not url or state.get("paper_pages_queued", 0) >= PAPER_PAGES_PER_RUN:
        return False
    if work.get("src") in ("openalex", "epmc") and not work.get("open"):
        return False                                    # the index says its page is closed: no fetch wasted
    kb = _SM.get("kb")
    if _domain_failed(state, url) or (kb is not None and kb.known_dead(url)):
        return False
    item = _seed_item(url, "paper page (the full text of a paper judged on the question)", state["question"],
                      work.get("title") or "", True)
    item.update({"paper_page": True, "paper_meta": _work_meta(work), "paper_abstract": work.get("abstract") or "",
                 "paper_url": work.get("url") or url, "arm": cand.get("arm"), "ask": cand.get("ask")})
    state["seed_queue"].insert(0, item)
    state["paper_pages_queued"] = state.get("paper_pages_queued", 0) + 1
    log_event(run_dir, "paper_page_queued", url=url, title=(work.get("title") or "")[:120])
    return True


def _grade_page(state, res, verdicts, work, kb, run_dir, logic_on=True, meta=None, context=None, source_url=None):
    """SMART: grade every kept sentence of a read page (evidence.py), recompute its numbers (numcheck.py),
    and put what is evidence into the knowledge base (kb.py). The page was judged on the question before it
    was read, so an EVIDENCE sentence of it (a test, a result, a claim) that is word for word on the page and
    was rejected by no gate counts as verified without repeating the question's words
    ('MythBusters tested it and found no effect').
    Returns ({claim: grade record}, verified evidence sentences, verified measured sentences, their value)."""
    # meta + context without work: a paper read at its own page. The index says who wrote it, its abstract says
    # how the study was built, the page is the text: one paper = one study, so its design goes with its results.
    meta = _work_meta(work) if work else (meta or {})
    is_paper = bool(work or meta)
    scope = "work" if (work or (is_paper and context)) else "page"
    design_text = res["text"] if work else (context or res["text"])
    src_url = source_url or res["url"]          # a paper's own page files its facts under the paper's address
    sn = state["smart_n"]
    evs, best = {}, None
    for v in verdicts:
        if v["ok"] is False:
            continue
        c = v["claim"]
        ev = EV.grade_claim(c, design_text, scope, meta)
        notes = _number_notes(c)
        if notes:
            ev["checks"] = notes
        evs[c] = ev
        if best is None or EV.RANK[ev["grade"]] > EV.RANK[evs[best]["grade"]]:
            best = c
        is_ev = EV.RANK[ev["grade"]] >= EV.EVIDENCE_FROM
        on_q = is_ev or not is_paper or _on_question(state["question"], c)
        if v["ok"] is None and v["rejected_by"] is None and logic_on and _verbatim_in(c, res["text"]) \
                and (is_ev or (is_paper and on_q)):
            v["ok"] = True
        elif v["ok"] is True and is_paper and not on_q:
            # a paper the small judge let in by mistake must not print its plain sentences as verified
            # (05.12.2026, the cloud: 'Financial pyramids in the Russian economy' under a pyramid-power question)
            v["ok"] = None
    if work and best is not None and EV.RANK[evs[best]["grade"]] >= EV.EMPIRICAL_FROM:
        # a paper's numbers may sit in another sentence of its abstract: those checks go to its strongest sentence
        extra = [n for n in _number_notes(res["text"]) if n not in (evs[best].get("checks") or [])]
        if extra:
            evs[best]["checks"] = (evs[best].get("checks") or []) + extra[:3]
    n_ev = n_meas = 0
    value = 0.0
    for v in verdicts:
        ev = evs.get(v["claim"])
        if ev is None:
            continue
        rank = EV.RANK[ev["grade"]]
        ok = v["ok"] is True
        for note in ev.get("checks") or []:
            sn["number_checks"] = sn.get("number_checks", 0) + 1
            sn["number_fails"] = sn.get("number_fails", 0) + (1 if note.startswith("FAIL") else 0)
        if ok and rank >= EV.EVIDENCE_FROM:
            n_ev += 1
            value += EVIDENCE_VALUE.get(ev["grade"], 0.0)
        if ok and rank >= EV.EMPIRICAL_FROM:
            n_meas += 1
        if kb is None or not (rank >= EV.EVIDENCE_FROM or (ok and rank >= EV.RANK["theory"])):
            continue
        new = kb.add_fact({
            "qkey": state.get("qkey", ""), "topic": state["question"][:200], "url": src_url,
            "title": (res["title"] or "")[:200], "kind": "paper" if is_paper else "page", "owner": ev.get("owner"),
            "authors": meta.get("authors") or [], "insts": meta.get("institutions") or [],
            "funders": meta.get("funders") or [], "year": meta.get("year"), "wtype": meta.get("type"),
            "preprint": 1 if meta.get("preprint") else None, "retracted": 1 if meta.get("retracted") else None,
            "claim": v["claim"], "verified": 1 if ok else 0, "grade": ev["grade"], "polarity": ev.get("polarity"),
            "outcome": ev.get("outcome"), "n": ev.get("n"), "p": ev.get("p"), "sig": ev.get("sig"),
            "effect": ev.get("effect"), "hearsay": 1 if ev.get("hearsay") else None, "tags": ev.get("tags") or [],
            "checks": ev.get("checks") or [], "conf_named": ev.get("conf_named") or [],
            "conf_missing": ev.get("conf_missing") or []})
        state.setdefault("run_fact_ids", []).append(KBM.fact_id(src_url, v["claim"]))   # new or known
        if new:
            state.setdefault("new_fact_ids", []).append(KBM.fact_id(src_url, v["claim"]))
    sn["evidence"] = sn.get("evidence", 0) + n_ev
    sn["measured"] = sn.get("measured", 0) + n_meas
    if kb is not None:
        kb.add_visit(url=res["url"], qkey=state.get("qkey", ""), kind="work" if work else "page", ok=1, relevant=1,
                     n_claims=len(verdicts), n_verified=sum(1 for v in verdicts if v["ok"] is True),
                     n_evidence=n_ev)
    log_event(run_dir, "graded", url=res["url"], source="paper" if is_paper else "page", evidence=n_ev, measured=n_meas,
              grades=[{"claim": c[:90], "grade": e["grade"], "polarity": e.get("polarity"), "n": e.get("n"),
                       "p": e.get("p"), "checks": len(e.get("checks") or [])} for c, e in evs.items()])
    return evs, n_ev, n_meas, round(value, 3)


def _smart_finish(state, run_dir, stopped_by=""):
    """SMART: keep what this run learned (the knowledge base file) and write the graded finding: every fact
    she holds on this question, this run's and earlier runs', with its evidence grade. -> (text, report)."""
    kb = _SM.get("kb")
    q = state["question"]
    terms = _specific_terms(q)
    sn = state.get("smart_n") or {}
    new_ids = list(state.get("new_fact_ids") or [])
    facts = []
    n_f = n_s = saved = 0
    if kb is not None:
        pool = {}
        # ... and what THIS run read, also when the sentence was first kept under another question (05.12.2026:
        # a controlled result read again under a new question was printed as background)
        for f in (kb.facts_of_question(state.get("qkey", "")) + kb.facts_by_id(state.get("run_fact_ids"))
                  + kb.facts_about(terms, _term_in_text)):
            pool.setdefault(f["id"], f)
        facts = list(pool.values())
        n_f, n_s = kb.count()
        saved = kb.save()
    shown = set(f["claim"] for f in facts if f.get("rank", 0) >= EV.EVIDENCE_FROM)
    # with evidence on the board the background is short: what a source IS about, two sentences of each, a
    # dozen in all. With no evidence found, every kept sentence is shown as before.
    rest, room, per = {}, (BACKGROUND_LINES if shown else 10 ** 6), (2 if shown else 10 ** 6)
    for url, info in state["claims_by_url"].items():
        keep = [c for c in info.get("claims") or [] if c not in shown][:min(per, room)]
        if keep:
            rest[url] = dict(info, claims=keep, verified=[c for c in info.get("verified") or [] if c in keep])
            room -= len(keep)
        if room <= 0:
            break
    legacy = synthesize(q, rest) if (rest or not shown) else ""
    kb_line = ("KNOWLEDGE BASE: %d fact(s) from %d source(s) kept between runs (%d new this run, %d written to "
               "the file); %d paper(s) were already read for this question and were recalled, not read again."
               % (n_f, n_s, len(new_ids), saved, sn.get("recalled", 0)))
    text, beliefs = FND.render(q, facts, new_ids=new_ids, q_terms=terms, term_in=_term_in_text,
                               legacy_body=legacy, kb_line=kb_line)
    rep = {"papers_read": sn.get("works_read", 0), "papers_off_topic": sn.get("works_off_topic", 0),
           "pages_off_topic": sn.get("pages_off_topic", 0), "kb_off_skips": sn.get("kb_off_skips", 0),
           "oa_asks": state.get("oa_asks", 0), "asks_resting": state.get("asks_resting", 0),
           "asks_cached": state.get("asks_cached", 0), "paper_pages": sn.get("paper_pages", 0),
           "learned_phrases": list(state.get("phrases_asked") or []),
           "titled_phrases": [x for x in (state.get("phrases_titled") or [])
                              if x not in (state.get("phrases_asked") or [])],
           "recalled": sn.get("recalled", 0), "known_people": sn.get("known_people", 0),
           "treatment_rule": sn.get("treatment_rule", 0),
           "evidence_sentences": sn.get("evidence", 0),
           "measured_sentences": sn.get("measured", 0), "number_checks": sn.get("number_checks", 0),
           "number_fails": sn.get("number_fails", 0), "kb_dead_skips": sn.get("kb_dead_skips", 0),
           "asks": state.get("refills", 0), "kb_facts": n_f, "kb_sources": n_s, "kb_new": len(new_ids),
           "facts_on_question": len(facts), "beliefs": beliefs, "arms": _arms_save(state, run_dir),
           "arm_jumps": state.get("arm_jumps", 0),
           "subjects": state.get("subjects"), "gloss": state.get("gloss")}
    log_event(run_dir, "smart_finish", stopped_by=stopped_by, **{k: v for k, v in rep.items() if k != "gloss"})
    return text, rep


def _open_kb(state, run_dir, fresh):
    """SMART: this run's knowledge base. A fresh / frozen run (exams, the frozen twin) or MIKO_KB=0 gets an
    empty one in memory: nothing read from disk, nothing written."""
    _SM["kb"] = None
    _SM["subjects"] = state.get("subjects") or []       # a resumed run brings its own; a new one sets them at the seeds
    if not _smart():
        return None
    state.setdefault("qkey", KBM.qkey(_specific_terms(state["question"])))
    state.setdefault("smart_n", {"works_read": 0, "works_off_topic": 0, "recalled": 0, "evidence": 0,
                                 "measured": 0, "kb_dead_skips": 0, "number_checks": 0, "number_fails": 0})
    state.setdefault("new_fact_ids", [])
    mem = bool(fresh) or not _smart("KB") or _env_flag("MIKO_FROZEN")
    try:
        _SM["kb"] = KBM.KB(memory_only=mem)
        facts, sources = _SM["kb"].count()
        log_event(run_dir, "kb_open", folder=_SM["kb"].folder, memory_only=mem, facts=facts, sources=sources,
                  loaded=_SM["kb"].loaded, qkey=state["qkey"])
    except Exception as e:
        log_event(run_dir, "kb_error", where="open", error="%s: %s" % (type(e).__name__, str(e)[:160]))
        try:
            _SM["kb"] = KBM.KB(memory_only=True)
        except Exception:
            _SM["kb"] = None
    return _SM["kb"]


def _seed_on_topic(question, seed):
    """does this seed's title or address name one of the question's subject words?"""
    strong = _specific_terms(question)
    if not strong:
        return True
    blob = (seed.get("title", "") + " " + urllib.parse.unquote(urllib.parse.urlparse(seed["url"]).path)
            + " " + urllib.parse.unquote(urllib.parse.urlparse(seed["url"]).query))
    forms = _sent_forms(blob.replace("_", " ").replace("+", " "))
    return any(_term_in_x(t, forms) for t in strong)


def _door_seed_queue(question, run_dir, brain, state, _seeds0):
    """v3-B: seeds -> the run's seed queue (extra seeds, brain order, journal)."""
    _xs = os.environ.get("MIKO_EXTRA_SEEDS")   # file: one "url<TAB>title" per line (28.10)
    _dropped = 0
    if _xs and os.path.exists(_xs):
        for _ln in open(_xs, encoding="utf-8"):
            _p = _ln.strip().split(chr(9))
            if _p and _p[0].startswith("http"):
                _s = {"url": _p[0], "title": _p[1] if len(_p) > 1 else "",
                      "source": "extra-seed", "top": True}
                if _smart():
                    # SMART: the seed file is shared by every topic of the repo; a seed that names none of
                    # THIS question's subject words was read anyway, in every topic, and was a dead end
                    if not _seed_on_topic(question, _s):
                        _dropped += 1
                        continue
                    if _smart("WORKS") and urllib.parse.urlparse(_s["url"]).netloc == "api.openalex.org":
                        state.setdefault("api_seeds", []).append(_s["url"])   # a list of papers, not a page
                        continue
                _seeds0.append(_s)
    seeds = brain_rank_seeds(brain, question, _seeds0)
    by_source = {}
    for s in seeds:
        key = s["source"].split(" ")[0].split("(")[0]
        by_source[key] = by_source.get(key, 0) + 1
    log_event(run_dir, "seeds_total", count=len(seeds), by_source=by_source,
              extra_seeds_off_topic=_dropped, paper_lists=len(state.get("api_seeds", [])))
    state["seed_queue"] = [
        _seed_item(s["url"], "seed: %s" % s["source"], question,
                   s.get("title") or "", bool(s.get("top")))
        for s in seeds]
    if _smart("WORKS"):
        state["subjects"] = _subject_phrases(question, seeds)
        _SM["subjects"] = state["subjects"]
        log_event(run_dir, "subjects", phrases=state["subjects"])
        _refill(state, run_dir)                 # the first papers stand right behind the seed pages
    return state["seed_queue"]


_DAVID = None


def _david(run_dir=None):
    """MIKO v4: the David 3 body (david/body.py). None unless MIKO_DAVID=1."""
    global _DAVID
    if os.environ.get("MIKO_DAVID") != "1":
        return None
    if _DAVID is None:
        try:
            from david import body as _B
            _DAVID = _B.Body.open(log=(lambda kind, **f: log_event(run_dir, kind, **f)) if run_dir else None)
            if run_dir:
                log_event(run_dir, "david_body", explore=_DAVID.explore, listen_only=_DAVID.listen_only,
                          moments_lived=_DAVID.daat.life, relived=getattr(_DAVID, "relived", 0),
                          alpha=round(float(_DAVID.S["alpha"]), 3),
                          silenced=[b for b in _B.BRAINS if _DAVID.silenced(b)],
                          rl_off=[b for b in _B.BRAINS if _DAVID.rl_off(b)])
        except Exception as e:
            _DAVID = False
            if run_dir:
                log_event(run_dir, "david_error", where="open", error="%s: %s" % (type(e).__name__, e))
    return _DAVID or None


def door_crawl(D, page_cap=None, stop_fn=None):
    """v3-B: the crawl loop of run_door. page_cap: stop after this many pages read in total
    (never above max_pages); stop_fn(D) -> str|None is asked after every read page (netzach's
    early stop); D["depth_cap"] overrides DEPTH_CAP (the outer vessel digs deeper)."""
    state, brain, run_dir = D["state"], D["brain"], D["run_dir"]
    p5, p5_weight, logic_mod = D["p5"], D["p5_weight"], D["logic_mod"]
    lemmatizer, allow_he, deadline = D["lemmatizer"], D["allow_he"], D["deadline"]
    DEPTH_CAP_ = D.get("depth_cap", DEPTH_CAP)
    page_cap = state["max_pages"] if page_cap is None else min(int(page_cap), state["max_pages"])
    stopped_by = "budget"
    smart = _smart()
    kb = _SM.get("kb") if smart else None
    qk = state.get("qkey", "")
    sn = state.get("smart_n") or {}
    while len(state["pages_read"]) < page_cap and time.time() < deadline:
        if not (state["dig_stack"] or state["seed_queue"]):
            if _refill(state, run_dir):          # SMART: a dry frontier asks the paper index again
                continue
            if smart:
                stopped_by = "frontier empty (nothing left to read)"
            break
        if smart and state.get("web_since_refill", 0) >= WEB_PAGES_PER_REFILL \
                and not (state["seed_queue"] and state["seed_queue"][0].get("top")):
            _refill(state, run_dir)              # the papers' turn: web pages must not eat the whole budget
        cand = _pop_next(state["dig_stack"], state["seed_queue"])
        nu = normalize_url(cand["url"])
        if nu in state["visited"] and not cand.get("paper_page"):
            continue                 # (a paper's own page has its paper's address: the abstract was read, not the page)
        state["visited"].add(nu)
        work = cand.get("work") if (smart and _smart("WORKS")) else None

        dom = "paper-index" if work else dom_key(cand["url"])
        _dv = _david(run_dir)
        if work:
            # a paper from the index: its abstract is the text (no fetch, so no domain cap and no failed road)
            _treat = _treatment(state["question"], work.get("title"))
            if kb is not None and not _treat and kb.judged_off_topic(cand["url"], qk):
                log_event(run_dir, "skip_kb_off_topic", url=cand["url"])
                continue
            _seen = kb.read_before(cand["url"], qk) if kb is not None else None
            if _seen:
                sn["recalled"] = sn.get("recalled", 0) + 1     # her facts from it are already in the base
                log_event(run_dir, "kb_recall", url=cand["url"], read_at=_seen.get("t"),
                          n_evidence=_seen.get("n_evidence"))
                continue
            res = _work_page(work)
            # RULE known experimenter: what she already holds from these people decides before the small model
            _held = (kb.known_experimenter(work, _specific_terms(state["question"])[:2], _term_in_text)
                     if kb is not None and _smart("KNOWN") else None)
            if _held:
                _rel, _why_rel = True, "kb: its people measured this subject before"
                sn["known_people"] = sn.get("known_people", 0) + 1
                log_event(run_dir, "kb_known_experimenter", url=res["url"], title=res["title"][:120],
                          held=_held.get("url"), held_grade=_held.get("grade"))
            elif _treat:
                _rel, _why_rel = True, "rule: its title says the subject was the treatment (%s -> %s)" % _treat
                sn["treatment_rule"] = sn.get("treatment_rule", 0) + 1
                log_event(run_dir, "rule_treatment", url=res["url"], title=res["title"][:120], words=_treat[0],
                          outcome=_treat[1])
            else:
                _rel, _why_rel = _work_relevant(state["question"], res["model_title"], res["model_text"],
                                                state.get("gloss", ""))
            if not _rel:
                sn["works_off_topic"] = sn.get("works_off_topic", 0) + 1
                if kb is not None:
                    kb.add_visit(url=res["url"], qkey=qk, kind="work", ok=1, relevant=0, error=_why_rel[:80])
                    _gone = kb.retract(res["url"], qk)     # let in by an earlier judge: its facts leave the question
                    if _gone:
                        log_event(run_dir, "kb_retract", url=res["url"], facts=_gone)
                log_event(run_dir, "work_off_topic", url=res["url"], title=res["title"][:120], why=_why_rel,
                          ask=cand.get("arm"))
                _arm_reward(state, cand, 0.0)
                _sense_paper(_dv, state, cand, work, res, run_dir, claims=(), n_verified=0, n_measured=0)
                continue
            sn["works_read"] = sn.get("works_read", 0) + 1
        else:
            if state["domain_count"].get(dom, 0) >= cap_for_domain(dom):
                log_event(run_dir, "skip_domain_cap", url=cand["url"], domain=dom)
                continue
            if _domain_failed(state, cand["url"]):   # seeds too, not only ranked picks
                log_event(run_dir, "skip_domain_failed", url=cand["url"], domain=dom,
                          fails=state["fail_count"].get(dom, 0))
                continue
            _dead = kb.known_dead(cand["url"]) if kb is not None else None
            if _dead:                                # RULE dead road: it failed before, every time
                sn["kb_dead_skips"] = sn.get("kb_dead_skips", 0) + 1
                log_event(run_dir, "skip_kb_dead", url=cand["url"], why=_dead)
                continue
            if kb is not None and _smart("JUDGE") and kb.judged_off_topic(cand["url"], qk):
                sn["kb_off_skips"] = sn.get("kb_off_skips", 0) + 1   # RULE: judged off this question before
                log_event(run_dir, "skip_kb_off_topic", url=cand["url"])
                continue

            if _dv is not None and not cand.get("paper_page"):   # a paper judged on the question is always opened
                try:
                    _why = _dv.turn_back(cand["url"], cand.get("depth", 0), (cand.get("dv") or {}).get("src_url", ""))
                except Exception as e:
                    _why = None
                    log_event(run_dir, "david_error", where="hod", error=str(e)[:200])
                if _why:
                    log_event(run_dir, "skip_hod", url=cand["url"], why=_why)
                    state["hod_skips"] = state.get("hod_skips", 0) + 1
                    continue

            if smart and _smart("WORKS") and urllib.parse.urlparse(cand["url"]).netloc == "api.openalex.org":
                # a list of papers reached by a link: its papers are asked for one by one, the list is no page
                _refill_plan(state).insert(0, {"kind": "api", "url": cand["url"], "arm": "ask:link"})
                continue
            res = fetch_page(cand["url"])
            state["web_since_refill"] = state.get("web_since_refill", 0) + 1
        page_reward = 0.0
        if not res["ok"]:
            state["errors"].append({"url": cand["url"], "error": res["error"],
                                    "reason": cand["reason"]})
            state["reward_parts"]["fetch_fails"] += 1
            page_reward += C_FETCH_FAIL
            n_fail = _note_fetch_fail(state, p5, cand["url"])
            if kb is not None:
                kb.add_visit(url=cand["url"], qkey=qk, kind="page", ok=0, error=str(res["error"])[:80])
            log_event(run_dir, "fetch_fail", url=cand["url"], error=res["error"],
                      domain_fails=n_fail)
            _live_observe(cand, page_reward)
            brain.learn(page_reward)
            _v2_credit(brain, cand, {"fetch_fail": True}, run_dir)
            if _dv is not None:
                try:
                    _dv.sense(state["question"], cand, False, error=res["error"],
                              new_domain=state["domain_count"].get(dom, 0) == 0, run=os.path.basename(run_dir))
                except Exception as e:
                    log_event(run_dir, "david_error", where="sense_fail", error=str(e)[:200])
            _trust_update(state, cand, C_FETCH_FAIL, run_dir,
                          page_reward=page_reward)
            _STATE["payload"] = _payload(state, brain)
            save_state(run_dir, _STATE["payload"])
            continue

        new_domain = state["domain_count"].get(dom, 0) == 0
        state["domain_count"][dom] = state["domain_count"].get(dom, 0) + 1
        # the FINAL url (after redirects) is visited too -- a seed and its
        # redirect target must not spend two pages (FIX3, same scar family as
        # the %D7/%d7 double read)
        state["visited"].add(normalize_url(res["url"]))
        _guard = res.get("guard") or {}
        log_event(run_dir, "fetch_ok", url=res["url"],
                  title=(res["title"] or "")[:160],
                  chars=len(res["text"]), reason=cand["reason"], depth=cand["depth"],
                  guard=_guard.get("label", "clean"),
                  guard_score=_guard.get("score", 0.0))

        # SMART: a web page is judged on the question before it is read, like a paper (the word gate, then the
        # small model's YES / NO on its title and opening). A page off the question gives no sentences, its
        # links stay closed, and the knowledge base remembers it so the next run does not fetch it again.
        page_off = None
        if smart and not work and (cand.get("bare") or not cand.get("paper_page")) and _smart("JUDGE") \
                and not res.get("index"):
            _lead = (res.get("model_text") or res["text"] or "")[:1200]
            if not _words_gate(state["question"], res["title"] or "", _lead):
                page_off = "words: neither its title nor its opening names the question's subject"
            else:
                _rel, _why_rel = _work_relevant(state["question"], res.get("model_title") or res["title"] or "",
                                                _lead, state.get("gloss", ""), what="page")
                if not _rel:
                    page_off = _why_rel
            if page_off:
                sn["pages_off_topic"] = sn.get("pages_off_topic", 0) + 1
                log_event(run_dir, "page_off_topic", url=res["url"], title=(res["title"] or "")[:120], why=page_off)

        claims = [] if page_off else extract_claims(state["question"], res["url"],
                                                    res.get("model_title") or res["title"],
                                                    res.get("model_text") or res["text"],
                                                    scope="work" if work else (
                                                        "paper" if cand.get("paper_page") else "page"))
        verdicts, resolved = verify_claims(logic_mod, state["question"], res["url"],
                                           res["title"], res["text"], claims)
        # 05.12 Iddo "תסגור את החור": a sentence true to its page but off the
        # QUESTION ('pyramid of needs', 'a straight razor is...') is not an
        # answer -- it drops to unverified, never counted or shown as verified.
        for v in verdicts:
            if work or (smart and cand.get("paper_page")):
                # SMART: the paper as a whole was judged on the question, so a sentence of it that is EVIDENCE
                # need not repeat the question's words ('The treated group showed a 23% reduction'). That is
                # decided in _grade_page, where the grade is known; its plain sentences still need the words.
                pass
            elif v["ok"] is True and not (_on_question(state["question"], v["claim"])
                                          and (not smart or _on_subject(state["question"], v["claim"], res["title"]))):
                v["ok"] = None
        evs, n_evidence, n_measured, ev_value = {}, 0, 0, 0.0
        if smart and not page_off:
            try:
                evs, n_evidence, n_measured, ev_value = _grade_page(state, res, verdicts, work, kb, run_dir,
                                                                    logic_on=logic_mod is not None,
                                                                    meta=cand.get("paper_meta"),
                                                                    # a paper known by title only: its own page
                                                                    # opens with its abstract, which says how the
                                                                    # study was built
                                                                    context=cand.get("paper_abstract") or (
                                                                        (res["text"] or "")[:3000]
                                                                        if cand.get("bare") else None),
                                                                    source_url=cand.get("paper_url"))
            except Exception as e:
                log_event(run_dir, "smart_error", where="grade", url=res["url"],
                          error="%s: %s" % (type(e).__name__, str(e)[:200]))
            if not work and not state.get("gloss") and claims and _is_encyclopedic(res["url"]):
                # the subject's own page: its title names the question's first word, or the encyclopedia's own
                # search put it first for this question and its title names one of the question's words
                # ('Alexander Golod' for 'Russian pyramids Golod ...': on 05.12.2026 the cloud had no gloss for
                # that question, and the judge with no gloss let 'Financial pyramids in the Russian economy' in;
                # with this page's two sentences as the gloss it turned away all 9 wrong papers of that ask)
                _head = _specific_terms(state["question"])
                _tf = _sent_forms(res["title"] or "")
                _searched = "wiki-search" in str(cand.get("reason", ""))
                if _head and (_term_in_x(_head[0], _tf) or (_searched and any(_term_in_x(t, _tf) for t in _head))):
                    # the subject's own one-line description: the paper judge reads it as background
                    state["gloss"] = " ".join([v["claim"] for v in verdicts if v["ok"] is not False][:2])[:420]
                    log_event(run_dir, "gloss", url=res["url"], text=state["gloss"])
        elif smart and kb is not None:
            for _u in sorted({res["url"], cand["url"]}):
                kb.add_visit(url=_u, qkey=qk, kind="page", ok=1, relevant=0, error=str(page_off)[:80])
        n_verified = sum(1 for v in verdicts if v["ok"] is True)
        n_rejected = sum(1 for v in verdicts if v["ok"] is False)
        n_unverified = sum(1 for v in verdicts if v["ok"] is None)

        rp = state["reward_parts"]
        if smart:
            rp["evidence_claims"] = rp.get("evidence_claims", 0) + n_evidence
            # REINFORCEMENT: the reward every learner of the road gets (the link brain, the live rank, the
            # domain prior, trust) now weighs a sentence by its evidence grade -- a controlled result is worth
            # more than a true trivia line (05.12.2026: 'verified 4' was four lines of an encyclopedia lead)
            rp["evidence_value"] = round(rp.get("evidence_value", 0.0) + ev_value, 3)
            page_reward += W_EVIDENCE * ev_value
        rp["verified_claims"] += n_verified
        rp["unverified_claims"] += n_unverified
        rp["rejected_claims"] += n_rejected
        rp["contradictions_resolved"] += resolved
        page_reward += (W_VERIFIED_CLAIM * n_verified
                        + W_UNVERIFIED_CLAIM * n_unverified
                        + C_REJECTED_CLAIM * n_rejected
                        + W_CONTRADICTION_RESOLVED * resolved)
        if new_domain:
            rp["new_domains"] += 1
            page_reward += W_NEW_DOMAIN
        if is_primary_source(res["url"]):
            rp["primary_pages"] += 1
            page_reward += W_PRIMARY_PAGE

        _gpage = res.get("guard") or {}
        state["pages_read"].append({"url": res["url"],
                                    "title": (res["title"] or "")[:300],
                                    "reason": cand["reason"], "depth": cand["depth"],
                                    "n_claims": len(claims),
                                    "n_verified": n_verified,
                                    "n_rejected": n_rejected,
                                    "guard_label": _gpage.get("label", "clean"),
                                    "guard_score": _gpage.get("score", 0.0),
                                    "guard_reasons": list(_gpage.get("reasons") or [])[:6]})
        if smart:
            state["pages_read"][-1].update({"kind": "paper" if work else "page", "n_evidence": n_evidence,
                                            "n_measured": n_measured})
        # the synthesis may only hear claims the logic layer did not REJECT
        # (verified + unverified). Measured run 20260925-153808: the old
        # all-claims synthesis named Astral Projection as a genre creator
        # from claims P1/P2 had already thrown out -- the spec §1 disease.
        kept_claims = [v["claim"] for v in verdicts if v["ok"] is not False]
        state["claims_by_url"][res["url"]] = {"title": res["title"],
                                              "claims": kept_claims,
                                              "verified": [v["claim"] for v in verdicts
                                                           if v["ok"] is True],
                                              "rejected": [v["claim"] for v in verdicts if v["ok"] is False],
                                              "guard": _gpage.get("label", "clean"),
                                              "depth": cand["depth"]}
        if smart:
            state["claims_by_url"][res["url"]].update({"ev": evs, "kind": "paper" if work else "page",
                                                       "meta": _work_meta(work) if work
                                                       else (cand.get("paper_meta") or {})})
        state["max_depth_reached"] = max(state["max_depth_reached"], cand["depth"])
        state["recent_yields"].append(len(claims))
        state["recent_yields"] = state["recent_yields"][-3:]
        log_event(run_dir, "claims", url=res["url"], claims=claims,
                  verified=n_verified, rejected=n_rejected,
                  verdicts=[{"claim": v["claim"][:90], "ok": v["ok"],
                             "by": v["rejected_by"]}
                            # MIKOFIX 2026-10-13: log ALL verdicts. Logging only ok!=True made every
                            # downstream count (TRUTH-COMMON P1-P5 "0/128") blind to verified claims.
                            for v in verdicts])

        if not claims:
            rp["dead_ends"] += 1
            page_reward += C_DEAD_END
            log_event(run_dir, "dead_end", url=res["url"])

        if work:
            # a paper: no link was followed and nothing was fetched, so the link brains, the road prior and
            # Hod learn nothing from it; the ask that brought it gets the credit
            _arm_reward(state, cand, ev_value)
            _sense_paper(_dv, state, cand, work, res, run_dir, claims=[c for c in claims if isinstance(c, str)],
                         n_verified=n_verified, n_measured=n_measured)
            if n_measured:
                _queue_paper_page(state, work, cand, run_dir)  # the full text of an experiment is read next
                _learn_phrases(state, work.get("title") or "", work.get("url") or cand["url"], run_dir)
            _csrc, _cid = (("openalex", work.get("oa_id")) if work.get("oa_id") else ("pubmed", work.get("pmid")))
            if n_measured and _cid and _cid not in state.setdefault("cited_asked", []):
                state["cited_asked"].append(_cid)              # who cites an experiment? its replications
                _refill_plan(state).insert(0, {"src": _csrc, "kind": "cites", "id": _cid, "arm": _csrc + ":cites",
                                               "why": "who cites %s" % ((work.get("authors") or ["?"])[0])})
            _why_stop = stop_fn(D) if stop_fn else None
            _STATE["payload"] = _payload(state, brain)
            save_state(run_dir, _STATE["payload"])
            if _why_stop:
                stopped_by = "netzach: %s" % _why_stop
                break
            continue

        if smart and cand.get("arm"):               # a paper's own page: the ask that brought it gets the credit
            _arm_reward(state, cand, ev_value)
            if cand.get("paper_page"):
                sn["paper_pages"] = sn.get("paper_pages", 0) + 1
                if n_measured and cand.get("bare"):
                    _learn_phrases(state, res["title"] or "", cand.get("paper_url") or cand["url"], run_dir)
        guide_reward = (W_VERIFIED_CLAIM * n_verified
                        + W_UNVERIFIED_CLAIM * n_unverified
                        + C_REJECTED_CLAIM * n_rejected
                        + W_CONTRADICTION_RESOLVED * resolved
                        + (W_EVIDENCE * ev_value if smart else 0.0)
                        + (C_DEAD_END if not claims else 0.0))
        _live_observe(cand, page_reward)
        brain.learn(page_reward)
        _v2_credit(brain, cand, {"n_claims": len(claims), "n_verified": n_verified,
                                 "n_rejected": n_rejected}, run_dir)
        if _dv is not None:
            try:
                _sp = _dv.sense(state["question"], cand, True, url=res["url"], title=res["title"],
                                claims=[c for c in claims if isinstance(c, str)], n_verified=n_verified,
                                new_domain=new_domain, run=os.path.basename(run_dir),
                                n_measured=(n_measured if smart else None))
                log_event(run_dir, "daat", url=res["url"], surprise=_sp)
                _surprise(state, _sp, "web")
            except Exception as e:
                log_event(run_dir, "david_error", where="sense", error=str(e)[:200])
        _trust_update(state, cand, guide_reward, run_dir,
                      page_reward=page_reward)
        if p5 is not None:
            p5.update(res["url"], page_reward)

        _why_stop = stop_fn(D) if stop_fn else None
        if _why_stop:
            stopped_by = "netzach: %s" % _why_stop
            _STATE["payload"] = _payload(state, brain)
            save_state(run_dir, _STATE["payload"])
            break
        # --- the brain steers: rank links / reformulate / stop -------------
        if len(state["pages_read"]) >= page_cap or time.time() >= deadline:
            _STATE["payload"] = _payload(state, brain)
            save_state(run_dir, _STATE["payload"])
            break

        sparks = {"page": {"depth": cand["depth"], "n_claims": len(claims),
                           "domain": dom},
                  "run": {"pages_read": len(state["pages_read"]),
                          "claims_total": sum(p["n_claims"] for p in state["pages_read"]),
                          "yield_last3": (sum(state["recent_yields"]) /
                                          len(state["recent_yields"])
                                          if state["recent_yields"] else 1.0),
                          "domains": len(state["domain_count"]),
                          "reformulations": state["reformulations"]},
                  "links": []}

        candidates = []
        # A claimless page is normally a dead end and its links stay closed.
        # Exception (FIX3): a TOPICAL encyclopedia page -- it IS about the
        # subject, extraction simply found no sentence (cross-language lexical
        # miss, model abstain). en.wiki/History_of_artificial_intelligence was
        # such a page on a dev question: its SNARC / Marvin_Minsky links died with it.
        expand = bool(claims)
        if page_off or (smart and cand.get("paper_page")):
            # SMART: judged off the question -- its links stay closed. A paper's own page: its links are the
            # publisher's own (LinkedIn, a citation finder ...); who cites the paper comes from the index
            expand = False
        elif not expand and smart and _smart("JUDGE"):
            expand = True                       # judged on the question: its links are worth a look
        elif not expand and cand["depth"] < DEPTH_CAP_ and _is_encyclopedic(res["url"]):
            expand = page_is_topical(state["question"], res["title"], res["text"])
        hot_anchors = set()
        evidence_anchors = set()
        if expand:
            # links the page's own evidence points at (FIX3): an anchor that
            # appears inside an extracted claim sentence -- the SNARC sentence
            # on en.wiki's History of AI links Minsky/SNARC/Edmonds
            for u, a in res["links"]:
                if len(a) >= 3 and any(a in c for c in claims):
                    hot_anchors.add(a)
            # the strict set for the window cap and the extra queue
            # (MEGAFIX-R2): only anchors of ANSWER-shaped sentences, entities
            # not concepts -- generic hot anchors marched AFTER9 off topic
            evidence_anchors = _evidence_anchors(
                state["question"], res["title"], claims, res["links"])
        if expand and cand["depth"] < DEPTH_CAP_:
            candidates = filter_candidate_links(res["links"], domain_of(res["url"]))
            candidates = [(u, a) for u, a in candidates
                          if normalize_url(u) not in state["visited"]]
            candidates = _cap_keep_hot(candidates, evidence_anchors)
            sparks["links"] = [link_features(u, a, state["current_query"],
                                             cand["depth"] + 1, state["domain_count"])
                               for u, a in candidates]

        action = brain.one_step(sparks)
        log_event(run_dir, "brain_step", url=res["url"], why=action.get("why"),
                  stop=bool(action.get("stop")),
                  reformulate=bool(action.get("reformulate")),
                  n_candidates=len(candidates),
                  trust_t=round(state["trust"]["t"], 3))

        if action.get("reformulate"):
            new_q = action.get("new_query")
            if not new_q:
                new_q, rq_err = reformulate_query(state["question"])
                log_event(run_dir, "reformulate", new_query=new_q, error=rq_err)
            if new_q and new_q != state["current_query"]:
                state["current_query"] = new_q
                state["reformulations"] += 1
                fresh, f_err = ddg_seeds(new_q, n=6)
                log_event(run_dir, "seed_ddg_reformulated", n=len(fresh), error=f_err)
                for r in fresh:
                    if normalize_url(r["url"]) not in state["visited"]:
                        state["seed_queue"].append(
                            _seed_item(r["url"], "reformulated: %s" % new_q,
                                       new_q, r.get("title") or "", False))

        if action.get("stop") and os.environ.get("MIKO_IGNORE_STOP") != "1"                 and not (os.environ.get("MIKO_DAVID") == "1"
                         and str(action.get("why", "")).startswith("shabbat")):   # v4: answer fully, learn nothing   # 28.10 equal-budget A/B
            stopped_by = "brain: %s" % action.get("why", "?")
            _STATE["payload"] = _payload(state, brain)
            save_state(run_dir, _STATE["payload"])
            break

        # --- hybrid guide: score = (1 - t) * code_prior + t * brain_score
        n_c = len(candidates)
        rank = [i for i in action.get("rank", []) if 0 <= i < n_c]
        brain_score = [0.0] * n_c
        for pos, idx in enumerate(rank):
            brain_score[idx] = (n_c - pos) / float(n_c)
        t = state["trust"]["t"]
        prior_score = [0.0] * n_c
        prior_why = [""] * n_c
        if n_c:
            q_lemmas_raw = lemmatizer.lemmas(state["current_query"])
            # ranking-only bridge (FIX3): a Hebrew question's lemmas must also
            # match English anchors ("ai" -> "artificial intelligence") and
            # vice versa, or every cross-language article scores overlap 0
            q_lemmas = set(q_lemmas_raw) | {b for l in q_lemmas_raw
                                            for b in _term_bridge(l)}
            src_wiki_lang = _wiki_lang(res["url"])
            q_lang = "he" if allow_he else "en"
            common_terms = (_common_anchor_terms(candidates, lemmatizer)
                            if n_c >= 8 else None)
            for i, (u, a) in enumerate(candidates):
                prior_score[i], prior_why[i] = code_prior(
                    u, a, q_lemmas_raw, allow_he, state["domain_count"],
                    lemmatizer, p5_weight, state.get("fail_count"),
                    hot_anchors=hot_anchors, q_lemmas_full=q_lemmas,
                    q_lang=q_lang, src_wiki_lang=src_wiki_lang,
                    common_terms=common_terms)
        # Neural rank (brain_score) and score_links stay. The non-neural
        # live score is mixed in by a weight that only moves after a page
        # is scored. blend_one keeps a prior of 0 as a hard veto.
        try:
            import live_rank as _LR
        except Exception:
            _LR = None
        link_feats_list = sparks["links"] if len(sparks.get("links") or []) == n_c else []
        if n_c and len(link_feats_list) != n_c:
            link_feats_list = [
                link_features(u, a, state["current_query"], cand["depth"] + 1,
                              state["domain_count"])
                for u, a in candidates]
        live_raw = [0.5] * n_c
        links_u = list(brain_score)
        mix_w = 0.0
        neural_fold = 0.0
        if _LR is not None and n_c:
            try:
                _live = _LR.get_live()
                mix_w = float(_live.mix_w)
                neural_fold = float(_live.neural_fold)
                live_raw = [_live.score(f) for f in link_feats_list]
                if hasattr(brain, "score_links"):
                    ns = list(brain.score_links(link_feats_list))
                    if len(ns) == n_c:
                        links_u = _LR.unit_scale(ns)
            except Exception:
                mix_w = 0.0
                neural_fold = 0.0
                live_raw = [0.5] * n_c
                links_u = list(brain_score)
        if _LR is None:
            blend = [(1.0 - t) * prior_score[i] + t * brain_score[i]
                     for i in range(n_c)]
        else:
            blend = [
                _LR.blend_one(
                    prior_score[i],
                    _LR.combine_slot(brain_score[i], links_u[i], live_raw[i],
                                     mix_w, neural_fold),
                    t)
                for i in range(n_c)]
        # the guide's veto is absolute: a hard-zero prior (wiki meta, junk,
        # foreign language, capped domain) is never queued, whatever the
        # brain says. Within the admissible set the brain's share is t.
        _dv_notes = None
        if _dv is not None and n_c:
            try:
                blend, _dv_notes = _dv.steer(
                    sorted(q_lemmas), res["url"], res["title"], candidates, prior_score, blend, cand["depth"],
                    lambda _u: state["domain_count"].get(dom_key(_u), 0) > 0)
            except Exception as e:
                _dv_notes = None
                log_event(run_dir, "david_error", where="steer", error=str(e)[:200])
        admissible = [i for i in range(n_c) if prior_score[i] > 0.0]
        admissible.sort(key=lambda i: (-blend[i], i))
        picks_idx = _pick_indices(admissible, candidates, state["k_links"])
        brain_pos = {idx: pos for pos, idx in enumerate(rank)}
        prior_order = sorted(range(n_c), key=lambda i: (-prior_score[i], i))
        prior_pos = {idx: pos for pos, idx in enumerate(prior_order)}
        log_event(run_dir, "ranked_links", url=res["url"],
                  n_candidates=n_c, trust_t=round(t, 3),
                  picks=[{"url": candidates[i][0], "anchor": candidates[i][1],
                          "prior": round(prior_score[i], 3),
                          "brain": round(brain_score[i], 3),
                          "live": round(live_raw[i], 3) if i < len(live_raw) else None,
                          "blend": round(blend[i], 3),
                          "mix_w": round(mix_w, 3),
                          "why": prior_why[i]} for i in picks_idx])
        for i in reversed(picks_idx):  # top blend pops first
            u, a = candidates[i]
            state["dig_stack"].append(
                {"url": u, "depth": cand["depth"] + 1,
                 "step_id": action.get("step_id"), "cand_idx": i,
                 "dv": _dv_notes[i] if _dv_notes else None,
                 "reason": "guided pick from %s" % res["url"],
                 "brain_pos": brain_pos.get(i),
                 "prior_pos": prior_pos.get(i),
                 "live_feats": link_feats_list[i] if i < len(link_feats_list) else None,
                 "neural_brain": brain_score[i],
                 "neural_links": links_u[i] if i < len(links_u) else None})
        for i in _hot_extras(candidates, set(picks_idx),
                             evidence_anchors, prior_score, blend):
            # evidence-pointed links the k-pick cut (MEGAFIX-R2): queued over
            # the cap, popped after the tier-0 seed floor, before plain digs,
            # earliest evidence first (so push best blend first)
            u, a = candidates[i]
            state["dig_stack"].append(
                {"url": u, "depth": cand["depth"] + 1, "hot": True,
                 "step_id": action.get("step_id"), "cand_idx": i,
                 "dv": _dv_notes[i] if _dv_notes else None,
                 "reason": "evidence link from %s" % res["url"],
                 "brain_pos": brain_pos.get(i),
                 "prior_pos": prior_pos.get(i),
                 "live_feats": link_feats_list[i] if i < len(link_feats_list) else None,
                 "neural_brain": brain_score[i],
                 "neural_links": links_u[i] if i < len(links_u) else None})

        _STATE["payload"] = _payload(state, brain)
        save_state(run_dir, _STATE["payload"])
    D["stopped_by"] = stopped_by
    return stopped_by


def door_finish(D, bonus=0.0, synthesis=None, extra=None):
    """v3-B: reward, answer, report, mind commit (the finishing half of run_door)."""
    state, brain, run_dir = D["state"], D["brain"], D["run_dir"]
    p5, logic_mod, stopped_by = D["p5"], D["logic_mod"], D["stopped_by"]
    elapsed = time.time() - state["t0"]
    rp = state["reward_parts"]
    reward = (W_VERIFIED_CLAIM * rp["verified_claims"]
              + W_UNVERIFIED_CLAIM * rp["unverified_claims"]
              + W_NEW_DOMAIN * rp["new_domains"]
              + W_PRIMARY_PAGE * rp["primary_pages"]
              + W_CONTRADICTION_RESOLVED * rp["contradictions_resolved"]
              + C_REJECTED_CLAIM * rp["rejected_claims"]
              + C_DEAD_END * rp["dead_ends"]
              + C_FETCH_FAIL * rp["fetch_fails"]
              + W_EVIDENCE * rp.get("evidence_value", 0.0)
              + C_SECOND * elapsed
              + bonus)
    log_event(run_dir, "reward", total=round(reward, 3), bonus=bonus,
              stopped_by=stopped_by, **rp,
              elapsed_sec=round(elapsed, 1))

    smart_rep = None
    if _smart():
        try:
            _text, smart_rep = _smart_finish(state, run_dir, stopped_by)
            if synthesis is None:
                synthesis = _text
        except Exception as e:
            log_event(run_dir, "smart_error", where="finish", error="%s: %s" % (type(e).__name__, str(e)[:300]))
    if synthesis is None:
        synthesis = synthesize(state["question"], state["claims_by_url"])
    if p5 is not None:
        try:
            p5.save()
        except Exception:
            pass
    mind_res = _commit_mind("end")
    _STATE["mind"] = None
    _dv = _david(run_dir)
    david_rep = None
    if _dv is not None:
        try:
            _dv.close(state["run_id"], {"pages": len(state["pages_read"]), "rejected": rp["rejected_claims"]})
            _mine, _twin, _n_ex, _pos = _dv.paper_exam()
            _sur = state.get("daat_surprise") or {}
            david_rep = {
                "moments_lived": _dv.daat.life, "papers_lived": _dv.S["brains"]["daat"].get("papers_lived", 0),
                "relived": getattr(_dv, "relived", 0), "alpha": round(float(_dv.S["alpha"]), 3),
                "silenced": [b for b in ("daat", "hod") if _dv.silenced(b)],
                "hod_turned_back": state.get("hod_skips", 0), "papers_moved_ahead": state.get("daat_moved", 0),
                "surprise": {k: [v[0], round(v[1] / max(v[0], 1), 3)] for k, v in _sur.items()},
                "paper_exam": {"daat": (round(_mine, 3) if _mine is not None else None),
                               "twin": (round(_twin, 3) if _twin is not None else None),
                               "papers": _n_ex, "with_verified": _pos,
                               "daat_leads": bool(_mine is not None and _twin is not None and _mine > _twin)}}
            log_event(run_dir, "david_saved", explore=_dv.explore, listen_only=_dv.listen_only, **david_rep)
        except Exception as e:
            log_event(run_dir, "david_error", where="close", error=str(e)[:200])
    top_pages = sorted(state["pages_read"],
                       key=lambda p: (-p["n_claims"], p["depth"]))[:10]
    report = {
        "question": state["question"], "run_id": state["run_id"],
        "run_dir": run_dir, "brain": brain.KIND,
        "logic_layer": bool(logic_mod),
        "pages_read": len(state["pages_read"]), "max_pages": state["max_pages"],
        "max_minutes": state["max_minutes"],
        "max_depth_reached": state["max_depth_reached"],
        "stopped_by": stopped_by, "elapsed_sec": round(elapsed, 1),
        "reformulations": state["reformulations"],
        "trust": {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in state["trust"].items()},
        "pages": state["pages_read"], "top_pages": top_pages,
        "errors": state["errors"], "synthesis": synthesis,
        "reward": {"total": round(reward, 3), "bonus": bonus, **rp,
                   "time_cost": round(C_SECOND * elapsed, 3)},
        "raw_question": state.get("raw_question"),
        "fresh_brain": state.get("fresh_brain"),
        "mind": ({k: mind_res[k] for k in ("round", "merge", "runs")} if mind_res else None),
        "llm_dead": {"%s|%s" % k: v[:120] for k, v in _LLM_DEAD.items()},
    }
    if smart_rep:
        report["smart"] = smart_rep
    if david_rep:
        report["david"] = david_rep
    report.update(extra or {})
    with open(os.path.join(run_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_report_text(report))
    log_event(run_dir, "done", pages_read=len(state["pages_read"]),
              elapsed_sec=round(elapsed, 1),
              max_depth_reached=state["max_depth_reached"],
              reward=round(reward, 3))
    _STATE["payload"] = _payload(state, brain)
    save_state(run_dir, _STATE["payload"])
    return report


def run_door(question, max_pages=10, max_minutes=8.0, k_links=4,
             resume_dir=None, bonus=0.0, brain=None, fresh_brain=None,
             keep_run_brain=None):
    """brain: the LIVING brain to search with (V2-B11). Before V2 every
    question was searched by a fresh-born brain and the long-lived one in
    run_miko never saw a single search outcome.

    v3 (15.11): with no brain passed in, the brain, the guide's trust and the
    per-domain source prior come from ONE persistent mind (mind_store.py,
    MIKO_STATE_DIR) and go back to it at the end. fresh_brain (or
    MIKO_FRESH_BRAIN=1, --fresh-brain) = the frozen twin / exam arm: born
    fresh, nothing read or written. keep_run_brain (MIKO_KEEP_RUN_BRAIN=1,
    --keep-run-brain) restores the old per-run 4.3 MB state.brain.pkl."""
    if not resume_dir and brain is None and _env_flag("MIKO_TREE"):
        import miko_tree  # noqa: PLC0415  (v3-B: the Tree of Life drives the run)
        return miko_tree.answer(question, max_pages=max_pages, max_minutes=max_minutes,
                                k_links=k_links, bonus=bonus, fresh_brain=fresh_brain,
                                keep_run_brain=keep_run_brain)
    D = door_begin(question, max_pages, max_minutes, k_links, resume_dir=resume_dir,
                   brain=brain, fresh_brain=fresh_brain, keep_run_brain=keep_run_brain)
    door_crawl(D)
    return door_finish(D, bonus)


def render_report_text(report):
    out = []
    out.append("QUESTION: %s" % report["question"])
    out.append("run %s -- %d page(s) read (budget %d / %.1f min), depth %d, %.1fs, "
               "stopped by %s [brain=%s logic=%s]"
               % (report["run_id"], report["pages_read"], report["max_pages"],
                  report["max_minutes"], report["max_depth_reached"],
                  report["elapsed_sec"], report["stopped_by"],
                  report["brain"], report["logic_layer"]))
    r = report["reward"]
    out.append("REWARD %.3f (verified %d, unverified %d, rejected %d, "
               "new domains %d, primary %d, contradictions resolved %d, "
               "dead ends %d, fetch fails %d, time %.2f%s)"
               % (r["total"], r["verified_claims"], r["unverified_claims"],
                  r["rejected_claims"], r["new_domains"], r["primary_pages"],
                  r["contradictions_resolved"], r["dead_ends"],
                  r["fetch_fails"], r["time_cost"],
                  (", evidence value %.1f" % r["evidence_value"]) if r.get("evidence_value") else ""))
    sm = report.get("smart")
    if sm:
        out.append("SMART: %d paper(s) read as their own source (%d more judged off the question, %d recalled from "
                   "memory), %d paper page(s) opened at their own address; %d web page(s) judged off the question, "
                   "%d skipped from memory (off the question: %d, dead road: %d); %d evidence sentence(s) verified "
                   "of which %d measured; %d number check(s) recomputed (%d did not fit); %d ask(s) to the paper "
                   "indexes (+%d answered from today's cache, %d skipped: the index was out of budget); "
                   "knowledge base: %d fact(s) from %d source(s), %d new this run%s"
                   % (sm.get("papers_read", 0), sm.get("papers_off_topic", 0), sm.get("recalled", 0),
                      sm.get("paper_pages", 0),
                      sm.get("pages_off_topic", 0), sm.get("kb_off_skips", 0) + sm.get("kb_dead_skips", 0),
                      sm.get("kb_off_skips", 0), sm.get("kb_dead_skips", 0),
                      sm.get("evidence_sentences", 0), sm.get("measured_sentences", 0), sm.get("number_checks", 0),
                      sm.get("number_fails", 0), sm.get("asks", 0), sm.get("asks_cached", 0),
                      sm.get("asks_resting", 0), sm.get("kb_facts", 0),
                      sm.get("kb_sources", 0), sm.get("kb_new", 0),
                      (("; asked the libraries with names learned from the papers: %s"
                        % ", ".join(sm["learned_phrases"])) if sm.get("learned_phrases") else "")
                      + (("; asked the title lists with a name from one measured paper: %s"
                          % ", ".join(sm["titled_phrases"])) if sm.get("titled_phrases") else "")
                      + (("; %d paper(s) let in by the knowledge base, not the small model (their people "
                          "measured this subject before)" % sm["known_people"]) if sm.get("known_people") else "")
                      + (("; %d paper(s) let in by a rule, not the small model (the title itself says the "
                          "subject was the treatment of a test)" % sm["treatment_rule"])
                         if sm.get("treatment_rule") else "")))
        paid = sorted(((a, d) for a, d in (sm.get("arms") or {}).items() if d.get("this_run", [0])[0]),
                      key=lambda x: (-x[1]["this_run"][1], x[0]))
        out.append("OPENALEX: %d ask(s) this run, limit %s, own key %s"
                   % (sm.get("oa_asks", 0), os.environ.get("MIKO_OA_ASKS") or (20 if os.environ.get("OPENALEX_API_KEY") else OA_ASKS),
                      "yes" if os.environ.get("OPENALEX_API_KEY") else "no"))
        if paid:
            out.append("ASKS (reinforcement; kind of ask: papers it brought this run / their evidence value / mean "
                       "value of one paper over all runs): %s%s"
                       % ("; ".join("%s %d / %.1f / %.2f" % (a, d["this_run"][0], d["this_run"][1],
                                                              d["value"] / max(d["papers"], 1)) for a, d in paid[:8]),
                          ("; the lesson moved an ask ahead of the plan's order %d time(s)" % sm["arm_jumps"])
                          if sm.get("arm_jumps") else ""))
    dv = report.get("david")
    if dv:
        ex, sur = dv.get("paper_exam") or {}, dv.get("surprise") or {}
        if ex.get("daat") is None or ex.get("twin") is None:
            order = ("the index's own (Daat's exam holds %d paper(s), %d with a verified sentence: too few to judge "
                     "her)" % (ex.get("papers", 0), ex.get("with_verified", 0)))
        elif ex.get("daat_leads"):
            order = ("the index's own, and Daat moved ahead %d paper(s) she was sure of (in her exam on papers she "
                     "had not yet learned she scored %.2f, the vanilla twin %.2f, over %d paper(s))"
                     % (dv.get("papers_moved_ahead", 0), ex["daat"], ex["twin"], ex.get("papers", 0)))
        else:
            order = ("the index's own (in her exam on papers she had not yet learned Daat scored %.2f, the vanilla "
                     "twin %.2f, over %d paper(s): she moves nothing)" % (ex["daat"], ex["twin"], ex.get("papers", 0)))
        out.append("DAVID: Daat (the JEPA) has lived %d moment(s), %d of them papers%s; her surprise this run (how far "
                   "a page was from what she predicted before it was opened; 1.0 = no idea): %s; Hod turned back "
                   "from %d road(s) that gave nothing before; order of the waiting papers: %s%s"
                   % (dv.get("moments_lived", 0), dv.get("papers_lived", 0),
                      (" (the weights were rebuilt from %d kept moment(s))" % dv["relived"]) if dv.get("relived") else "",
                      ", ".join("%s %.2f over %d" % (("web pages" if k == "web" else "papers"), v[1], v[0])
                                for k, v in sorted(sur.items(), reverse=True)) or "none sensed",
                      dv.get("hod_turned_back", 0), order,
                      ("; SILENCED this run: %s" % ", ".join(dv["silenced"])) if dv.get("silenced") else ""))
    out.append("")
    out.append(report["synthesis"])
    out.append("")
    out.append("-- top pages this run --")
    if not report["top_pages"]:
        out.append("(no page was successfully read)")
    for i, p in enumerate(report["top_pages"], 1):
        out.append("%d. %s -- %s [%s, depth %d, %d claim(s), %d verified, guard %s]"
                   % (i, p["title"], p["url"], p["reason"], p["depth"],
                      p["n_claims"], p["n_verified"], p.get("guard_label", "-")))
    if report["errors"]:
        out.append("")
        out.append("-- could not open (%d) --" % len(report["errors"]))
        for e in report["errors"][:15]:
            out.append("- %s -- %s (%s)" % (e["url"], e["error"], e["reason"]))
    out.append("")
    out.append("journal: %s" % os.path.join(report["run_dir"], "journal.jsonl"))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(prog="door_search.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--pages", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--k-links", type=int, default=4)
    ap.add_argument("--resume", metavar="RUN_DIR", default=None)
    ap.add_argument("--bonus", type=float, default=0.0,
                    help="Iddo's reaction, when he gives one -- weighs most")
    ap.add_argument("--fresh-brain", action="store_true",
                    help="v3: born fresh, the persistent mind is neither read nor written "
                         "(exams / the frozen twin); env MIKO_FRESH_BRAIN=1")
    ap.add_argument("--keep-run-brain", action="store_true",
                    help="v3: also write the per-run 4.3 MB runs/<id>/state.brain.pkl "
                         "(off by default); env MIKO_KEEP_RUN_BRAIN=1")
    ap.add_argument("--state-dir", default=None,
                    help="v3: the persistent mind folder (env MIKO_STATE_DIR)")
    args = ap.parse_args()

    if not args.resume and not args.question:
        ap.error("a question, or --resume RUN_DIR")
    if args.state_dir:
        os.environ["MIKO_STATE_DIR"] = args.state_dir
    q = " ".join(args.question)
    report = run_door(q, max_pages=args.pages, max_minutes=args.minutes,
                      k_links=args.k_links, resume_dir=args.resume,
                      bonus=args.bonus,
                      fresh_brain=(True if args.fresh_brain else None),
                      keep_run_brain=(True if args.keep_run_brain else None))
    print(render_report_text(report))


if __name__ == "__main__":
    main()
