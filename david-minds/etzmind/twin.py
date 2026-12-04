"""etzmind.twin - the new mind against its frozen twin, on the same questions, resume-safe.
Vanilla: paired bootstrap + exact McNemar (stats.py) / Novel: nothing - this is the exam hall.

Arms run one after the other per question, in alternating order (old first on even index, new first on odd), so a
drifting shared LLM backend does not favour one arm. The ruler (a [vanilla] column, never a verdict) runs last.
One JSON line per question per arm, flushed + fsynced as it goes: a killed exam resumes where it stopped.
"""
import json
import math
import os
import time

from . import stats as _stats

ARMS = ("old", "new")


def _qid(q, i):
    return str(q.get("id", i)) if isinstance(q, dict) else str(i)


def _load_done(path):
    done = {}
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return done
    for ln in data.split(b"\n"):
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln.decode("utf-8"))
        except ValueError:
            continue                                   # a torn last line from a kill: that arm runs again
        if "id" in r and "arm" in r and "grade" in r and not r.get("error"):   # an errored arm is retried
            done[(str(r["id"]), r["arm"])] = r
    return done


def _call(fn, q):
    t0 = time.perf_counter()
    err = None
    try:
        res = fn(q)
    except Exception as e:
        res, err = {}, "%s: %s" % (type(e).__name__, e)
    wall = time.perf_counter() - t0
    if not isinstance(res, dict):
        res = {"answer": res}
    sec = res.get("seconds")
    return {"answer": "" if res.get("answer") is None else str(res.get("answer")),
            "seconds": float(sec) if isinstance(sec, (int, float)) else wall,
            "joules": float(res["joules"]) if isinstance(res.get("joules"), (int, float)) else None,
            "joules_source": res.get("joules_source"), "error": err}


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def run_twin(questions, old_fn, new_fn, grade_fn, out_path, ruler_fn=None, resume=True):
    """questions: [{"id", "q", "gold"?, ...}]. old_fn/new_fn/ruler_fn are called with the WHOLE question dict and
    return {"answer": str, "seconds": float, "joules": float|None}. grade_fn(question_dict, answer) -> 0..1.
    Returns stats.paired_bootstrap(old, new) plus seconds/joules per answer per arm, errors per arm, the ruler
    column (tagged [vanilla]) and chance when the questions carry "chance"."""
    out_path = os.path.abspath(os.path.expanduser(out_path))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if not resume and os.path.exists(out_path):
        os.replace(out_path, "%s.prev-%s" % (out_path, time.strftime("%Y%m%d-%H%M%S")))   # never deleted
    done = _load_done(out_path) if resume else {}
    fns = {"old": old_fn, "new": new_fn}
    if ruler_fn is not None:
        fns["ruler"] = ruler_fn
    ran = {"old": 0, "new": 0, "ruler": 0}
    rows = {}
    with open(out_path, "ab") as f:
        for i, q in enumerate(questions):
            qid = _qid(q, i)
            order = list(ARMS) if i % 2 == 0 else list(reversed(ARMS))
            if ruler_fn is not None:
                order.append("ruler")
            for arm in order:
                key = (qid, arm)
                if key in done:
                    rows[key] = done[key]
                    continue
                r = _call(fns[arm], q)
                g = 0.0
                if r["error"] is None:
                    try:
                        g = min(1.0, max(0.0, float(grade_fn(q, r["answer"]))))
                    except Exception as e:
                        r["error"] = "grade: %s: %s" % (type(e).__name__, e)
                        g = 0.0
                row = {"id": qid, "i": i, "arm": arm, "order": order.index(arm), "grade": g,
                       "answer": r["answer"][:4000], "seconds": r["seconds"], "joules": r["joules"],
                       "joules_source": r["joules_source"], "error": r["error"], "t": round(time.time(), 3)}
                if arm == "ruler":
                    row["tag"] = "[vanilla]"
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
                rows[key] = row
                done[key] = row
                ran[arm] += 1
    ids = [_qid(q, i) for i, q in enumerate(questions)]
    paired = [x for x in ids if (x, "old") in rows and (x, "new") in rows]
    old = [rows[(x, "old")]["grade"] for x in paired]
    new = [rows[(x, "new")]["grade"] for x in paired]
    res = dict(_stats.paired_bootstrap(old, new)) if paired else {"n": 0}
    res["ci95"] = list(res.get("ci95", ())) if "ci95" in res else None
    res["seconds"] = {a: _mean([rows[(x, a)]["seconds"] for x in ids if (x, a) in rows]) for a in fns}
    res["joules"] = {a: _mean([rows[(x, a)]["joules"] for x in ids if (x, a) in rows]) for a in fns}
    res["joules_n"] = {a: sum(1 for x in ids if (x, a) in rows and rows[(x, a)]["joules"] is not None) for a in fns}
    res["errors"] = {a: sum(1 for x in ids if (x, a) in rows and rows[(x, a)]["error"]) for a in fns}
    res["ran_now"] = ran
    res["out_path"] = out_path
    if ruler_fn is not None:
        rg = [rows[(x, "ruler")]["grade"] for x in ids if (x, "ruler") in rows]
        res["ruler"] = {"tag": "[vanilla]", "n": len(rg), "mean": _mean(rg)}
    ch = [float(q["chance"]) for q in questions if isinstance(q, dict) and isinstance(q.get("chance"), (int, float))]
    res["chance"] = _mean(ch)
    return res
