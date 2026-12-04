"""Nature router for MIKO answer sources (plain code, no neural net).
Experts = fleet endpoints (url, model). Switch: MIKO_NATROUTER=1 (default off = old behaviour).
 - ANT trail  : per bucket (kind+language) pheromone per expert; deposit on success, slow evaporation.
 - BEE hive   : 2 scouts picked by trail + exploration; each answer gets a dance score (cheap checks);
                commit when one reaches THRESH (stop-signal: weaker scouts' answers are dropped);
                a 3rd scout is sent only if both failed.
 - FUNGUS     : experts that both score well get a thicker link; links decay; link strength biases picks.
State: natrouter_state.json, atomic temp+rename, resumed on start (autosave law)."""
import json, os, random, re, threading, time

STATE = os.environ.get("MIKO_NAT_STATE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "natrouter_state.json"))
THRESH, EVAP, EPS, LINK_DECAY = 0.6, 0.98, 0.15, 0.995
_lock = threading.Lock()
_st = None
_HE = re.compile(r"[֐-׿]")
_W = re.compile(r"\w+", re.U)


def _load():
    global _st
    if _st is None:
        try:
            _st = json.load(open(STATE, encoding="utf-8"))
        except Exception:
            _st = {"trail": {}, "links": {}, "n": 0, "log": []}
    return _st


def _save():
    tmp = "%s.tmp.%d" % (STATE, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_st, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, STATE)


def bucket(messages):
    sysm = messages[0]["content"].lower() if messages else ""
    user = messages[-1]["content"] if messages else ""
    kind = "entities" if "entit" in sysm else "reform" if ("query" in sysm or "search" in sysm) else "other"
    return "%s/%s" % (kind, "he" if _HE.search(user) else "en"), kind, user


def dance(kind, question, text):
    """Quality score 0..1: cheap, readable checks."""
    t = (text or "").strip()
    if not t:
        return 0.0
    if re.search(r"[　-鿿가-힯]", t) and not re.search(r"[　-鿿]", question):
        return 0.1  # wrong script (CJK drift) -- bad dance
    s = 0.3
    if bool(_HE.search(t)) == bool(_HE.search(question)):
        s += 0.2
    qt = {w.lower() for w in _W.findall(question) if len(w) > 2}
    tt = {w.lower() for w in _W.findall(t)}
    if qt and (qt & tt):
        s += 0.2
    if kind == "reform":
        s += 0.3 if (len(t.splitlines()) == 1 and len(t) <= 200) else 0.0
    elif kind == "entities":
        lines = [l for l in t.splitlines() if 2 <= len(l.strip(" -*0123456789.")) <= 60]
        s += 0.3 if 2 <= len(lines) <= 8 else 0.0
    else:
        s += 0.3 if 10 <= len(t) <= 4000 else 0.0
    return min(1.0, s)


def _eid(ep):
    return "%s|%s" % (ep[0], ep[2])


def _pick(experts, b, k, exclude=()):
    st = _load()
    pool = [e for e in experts if _eid(e) not in exclude]
    chosen = []
    for _ in range(min(k, len(pool))):
        if random.random() < EPS:
            e = random.choice(pool)
        else:
            def w(e):
                base = 0.5 + st["trail"].get(b, {}).get(_eid(e), 0.0)
                for c in chosen:
                    base += 0.3 * st["links"].get("|".join(sorted([_eid(c), _eid(e)])), 0.0)
                return base
            e = max(pool, key=w)
        chosen.append(e)
        pool.remove(e)
    return chosen


def route(experts, messages, call_one, max_tokens=400, temperature=0.2, timeout=90.0):
    """Returns (name, model, content) like call_fleet."""
    b, kind, question = bucket(messages)
    t0 = time.time()
    results, stop, lock = {}, threading.Event(), threading.Lock()

    def scout(ep):
        try:
            r = call_one(ep, messages, max_tokens, temperature, timeout)
            sc = dance(kind, question, r[2])
        except Exception:
            r, sc = None, 0.0
        with lock:
            if not stop.is_set():
                results[_eid(ep)] = (ep, r, sc, time.time() - t0)
            if sc >= THRESH:
                stop.set()  # stop-signal: commit, ignore later scouts

    tried = []
    for wave in (2, 1):
        scouts = _pick(experts, b, wave, exclude=[_eid(e) for e in tried])
        if not scouts:
            break
        tried += scouts
        ths = [threading.Thread(target=scout, args=(e,), daemon=True) for e in scouts]
        for th in ths:
            th.start()
        end = time.time() + timeout + 5
        while time.time() < end and any(th.is_alive() for th in ths) and not stop.is_set():
            time.sleep(0.05)
        if stop.is_set():
            break
    with lock:
        res = list(results.values())
    good = [v for v in res if v[1]]
    if not good:
        raise RuntimeError("natrouter: no expert answered")
    win = max(good, key=lambda v: (v[2], -v[3]))
    with _lock:
        st = _load()
        tr = st["trail"].setdefault(b, {})
        for k in list(tr):
            tr[k] *= EVAP                                   # evaporation
        for ep, r, sc, dt in res:
            e = _eid(ep)
            tr[e] = round(max(0.0, tr.get(e, 0.0) + (sc if sc >= THRESH else -0.3)), 4)  # deposit / fail
        for k in list(st["links"]):
            st["links"][k] *= LINK_DECAY                    # fungus decay
            if st["links"][k] < 0.01:
                del st["links"][k]
        wins = [_eid(v[0]) for v in res if v[2] >= THRESH]
        for i in range(len(wins)):
            for j in range(i + 1, len(wins)):
                key = "|".join(sorted([wins[i], wins[j]]))
                st["links"][key] = round(st["links"].get(key, 0.0) + 1.0, 4)
        st["n"] += 1
        st["log"] = (st["log"] + [{"b": b, "win": _eid(win[0]), "score": win[2],
                                   "s": round(time.time() - t0, 2), "scouts": len(tried)}])[-50:]
        _save()
    return win[1]
