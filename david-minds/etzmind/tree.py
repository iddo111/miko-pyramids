"""etzmind.tree - the Tree of Life as the control structure of a non-neural mind.
Vanilla: Thompson sampling, isotonic calibration, atomic checkpoints (stats.py, keep.py) /
Novel: the 10-sefirot pipeline with yosher (chesed x gevurah -> tiferet), 3 nested vessels, masach stations,
       or chozer returns climbing by aviut, klipot, and igulim (shells) driving the gates.
Faithful to the structure in D:\\CLAUDE\\etz-chaim-lm\\etz_chaim_lm.py (see SPEC.md section 1). Pure stdlib.
"""
import hashlib
import json
import math
import os
import sys
import threading
import time
import uuid

from . import stats as _stats
from .energy import Budget, Meter
from .keep import Keep, read_jsonl
from .shells import Shells

SEFIROT = ("keter", "chochmah", "binah", "chesed", "gevurah", "tiferet", "netzach", "hod", "yesod", "malchut")
GROUPS = {"chabad": SEFIROT[0:3], "chagat": SEFIROT[3:6], "nehym": SEFIROT[6:10]}
VESSELS = ("inner", "middle", "outer")
STATIONS = ("binah", "tiferet", "yesod", "malchut")

_IDX = {s: i for i, s in enumerate(SEFIROT)}
_VIDX = {v: i for i, v in enumerate(VESSELS)}
_AVIUT_START = {1: _IDX["netzach"], 2: _IDX["chesed"], 3: _IDX["keter"]}   # 1 = redo NeHYM, 2 = ChaGaT, 3 = ChaBaD
_MIN_AVIUT = {"binah": 3, "tiferet": 2, "yesod": 1, "malchut": 1}          # a return must climb above its station
_KIT_KEYS = ("question", "kind", "vessel", "round", "returns", "answer", "verdict", "confidence", "arms", "trace",
             "klipot", "budget", "run")
_DETAIL_MAX = 300
_ITEM_MAX = 500
_Q_MAX = 2000


def _sha(s):
    return hashlib.sha256(str(s if s is not None else "").encode("utf-8")).hexdigest()[:16]


def _short(x, n):
    try:
        s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=repr)
    except Exception:
        s = repr(x)
    return s if len(s) <= n else s[:n - 3] + "..."


class Ctx(dict):
    """The kav: one question's state. Keys the kit owns: question, kind, vessel, round, returns, answer, verdict,
    confidence, arms, trace, klipot, budget, run. Also kit-managed (yosher): candidates, rejected_candidates,
    returned (the or-chozer message: station, why, p, aviut), explore, confidence_raw."""

    def klipa(self, sefirah, kind, detail, item=None):
        row = {"sefirah": sefirah, "kind": kind, "detail": _short(detail, _DETAIL_MAX),
               "vessel": self.get("vessel"), "round": self.get("round")}
        if item is not None:
            row["item"] = _short(item, _ITEM_MAX)
        self.setdefault("klipot", []).append(row)
        if not self.get("_live") and self.get("_tree") is not None and self.get("explore", True):
            self["_tree"]._flush_klipot(self, [row])                 # a ctx outside a run writes at once
        return row

    def arm(self, name, context=None):
        """This arm took part in this answer (for later credit). context defaults to the question kind."""
        c = context if context is not None else self.get("kind", "general")
        rec = [str(name), str(c)]
        if rec not in self.setdefault("arms", []):
            self["arms"].append(rec)
        src = self.setdefault("_arm_src", [])
        tag = (rec[0], rec[1], self.get("_cur"))
        if tag not in src:
            src.append(tag)
        return rec

    # ---- yosher helpers (additions to the SPEC API, used by chesed / gevurah stages)
    def candidate(self, item):
        """chesed: add a candidate. Only candidates gevurah did not reject reach tiferet."""
        self.setdefault("candidates", []).append(item)
        return item

    def reject(self, item, why=""):
        """gevurah: this candidate does not pass (it never reaches tiferet; it becomes a klipa)."""
        self.setdefault("_rejected", []).append((item, str(why)))

    def allow(self, item):
        """gevurah: this candidate passed explicitly (needed only when a gevurah stage may fail half-way)."""
        self.setdefault("_allowed", []).append(item)


def _same(a, b):
    if a is b:
        return True
    try:
        return a == b
    except Exception:
        return False


class Tree:
    def __init__(self, mind, home, meter=None, budget_joules=None, p_goal=0.8, max_returns=2, seed=None):
        self.mind = str(mind)
        self.home = os.path.abspath(os.path.expanduser(home))
        self.meter = meter if meter is not None else Meter()
        self.budget_joules = budget_joules
        self.p_goal = float(p_goal)
        self.max_returns = int(max_returns)
        self.seed = seed
        self.save_every = 5                       # autosave every N explored answers
        self.refit_every = 10                     # calibrator refit every N graded outcomes
        self.max_pairs = 5000
        self.gain_per_round = 0.15
        self._stages = {s: [] for s in SEFIROT}
        self._stations = {s: [] for s in STATIONS}
        self._lock = threading.RLock()
        self.keep = Keep(self.home, self.mind)
        self.trust = _stats.TrustTable(seed=seed)
        self.shells = Shells()
        self.calibrator = _stats.Calibrator()
        self.pairs = []
        self.counters = {"answers": 0, "graded": 0, "right": 0, "klipot": 0, "returns": 0, "climbs": 0,
                         "tiku": 0, "saves": 0}
        self.joules = {"sum": 0.0, "n": 0, "last20": [], "measured": 0.0, "estimated": 0.0}
        self.grades_offset = 0
        self._graded = set()
        self._diary_day = None
        self._seq = 0
        got = self.keep.load()
        if got:
            self._set_state(got)
        self._init_graded()
        self._catch_up()
        self.keep.watch(self._state)              # SIGINT/SIGTERM(/SIGBREAK) save; main thread only, never raises

    # ================================================================ registration
    def stage(self, sefirah, vessel="inner"):
        if sefirah not in _IDX:
            raise ValueError("unknown sefirah %r (one of %s)" % (sefirah, ", ".join(SEFIROT)))
        if vessel not in _VIDX:
            raise ValueError("unknown vessel %r (one of %s)" % (vessel, ", ".join(VESSELS)))

        def deco(fn):
            self._stages[sefirah].append((fn, _VIDX[vessel]))
            return fn
        return deco

    def station(self, after):
        if after not in self._stations:
            raise ValueError("stations stand after %s, not %r" % (", ".join(STATIONS), after))

        def deco(fn):
            self._stations[after].append(fn)
            return fn
        return deco

    # ================================================================ helpers for stages
    def rank(self, ctx, arms, context=None, cost=None, alpha=0.5):
        """Trust order of arms for this ctx. explore=False -> posterior means, no Thompson draws (rule e)."""
        with self._lock:
            return self.trust.rank(list(arms), context if context is not None else ctx.get("kind", "general"),
                                   cost=cost, alpha=alpha, explore=bool(ctx.get("explore", True)))

    def husk(self, ctx, sefirah, items, score, q=0.2, min_keep=1):
        """Drop the worst-q of scored items (higher score = better). score: callable(item) -> float, or a list of
        floats aligned with items. Dropped items become klipot (kind "husk"). Returns the kept items in order."""
        items = list(items)
        n = len(items)
        ctx.setdefault("_tree", self)
        if n == 0:
            return []
        scores = []
        for i, it in enumerate(items):
            try:
                s = float(score(it) if callable(score) else score[i])
                if math.isnan(s):
                    s = -math.inf
            except Exception as e:
                ctx.klipa(sefirah, "exception", "husk score: %s: %s" % (type(e).__name__, e), it)
                s = -math.inf
            scores.append(s)
        k = int(math.floor(max(0.0, float(q)) * n + 1e-9))
        k = max(0, min(k, n - max(0, int(min_keep))))
        order = sorted(range(n), key=lambda i: (scores[i], -i))     # worst first; among ties the later one goes
        drop = set(order[:k])
        for i in sorted(drop):
            ctx.klipa(sefirah, "husk", "score=%s q=%.3f" % (scores[i], q), items[i])
        return [it for i, it in enumerate(items) if i not in drop]

    # ================================================================ the run
    def run(self, question, vessel=None, explore=True, **seed_ctx):
        run_id = "%s-%s-%s" % (self.mind, time.strftime("%Y%m%d%H%M%S"), uuid.uuid4().hex[:8])
        ctx = Ctx()
        ctx.update({"kind": "general"})
        for k, v in seed_ctx.items():
            if k not in ("run", "budget", "arms", "trace", "klipot", "returns", "round", "vessel", "question"):
                ctx[k] = v
        ctx.update({"question": question, "run": run_id, "budget": Budget(self.budget_joules),
                    "arms": [], "trace": [], "klipot": [], "returns": 0, "round": 0, "answer": None,
                    "verdict": None, "confidence": None, "explore": bool(explore), "climbs": 0,
                    "_live": True, "_tree": self, "_arm_src": [], "_rejected_arms": []})
        try:
            with self.meter.span("run:" + self.mind) as sp:
                self._climb(ctx, vessel)
            ctx["joules"] = sp.joules
            ctx["joules_measured"] = sp.measured_j
            ctx["joules_source"] = sp.source
        except Exception as e:                                       # a kit bug must not reach the user either
            ctx.klipa("kit", "exception", "%s: %s" % (type(e).__name__, e))
            ctx.setdefault("joules", 0.0)
            ctx.setdefault("joules_measured", 0.0)
            ctx.setdefault("joules_source", "none")
        self._speak_honestly(ctx)
        ctx["_live"] = False
        if ctx["explore"]:
            try:
                self._yesod(ctx)
            except Exception as e:
                sys.stderr.write("[etzmind] %s bookkeeping failed for %s: %s: %s\n" % (self.mind, run_id,
                                                                                    type(e).__name__, e))
        return ctx

    def _start_vessel(self, ctx):
        kind = ctx.get("kind", "general")
        with self._lock:
            key = kind if self.shells.recent(kind) is not None else "all"
            rec, dr = self.shells.recent(key), self.shells.drift(key)
        if dr is not None and dr < -0.05:
            return 1
        if rec is not None and rec < 0.5:
            return 1
        return 0

    def _climb(self, ctx, vessel):
        climb = vessel is None
        v = self._start_vessel(ctx) if vessel is None else _VIDX[vessel]
        while True:
            ctx["vessel"] = VESSELS[v]
            ctx["round"] += 1
            j0 = ctx["budget"].used
            ok = self._igul(ctx)
            conf = self._confidence(ctx)
            j_igul = ctx["budget"].used - j0
            ctx["_final_ok"] = ok
            # an unstated confidence (no hod value, no station p) is unknown, not low: it alone does not climb
            need = (not ok) or not ctx.get("answer") or (ctx.get("_conf_known") and conf < self.p_goal)
            if not climb or v >= len(VESSELS) - 1 or not need:
                break
            p_now = conf if ok else min(conf, self.p_goal - 1e-9)
            if not _stats.worth_another_round(p_now, self.p_goal, j_igul * 2.0, ctx["budget"].left(),
                                              gain_per_round=self.gain_per_round):
                ctx["trace"].append({"climb": "stopped", "p": p_now, "joules_next": j_igul * 2.0,
                                     "joules_left": ctx["budget"].left()})
                break
            if not ok:
                self._reject_arms(ctx, 0, ctx.get("_last_reject_station"))
            else:
                ctx["arms"], ctx["_arm_src"] = [], []
            self._clear(ctx, 0)
            v += 1
            ctx["climbs"] += 1
            ctx["trace"].append({"climb": VESSELS[v], "why": "station rejected" if not ok else
                                 "confidence %.3f < %.3f" % (conf, self.p_goal)})

    def _igul(self, ctx):
        """One pass through the ten at the current vessel, with or-chozer returns. -> True when no station of the
        final attempt rejected."""
        v = _VIDX[ctx["vessel"]]
        i = 0
        aviut_level = 0
        spent = {}
        rejected_now = False
        while i < len(SEFIROT):
            s = SEFIROT[i]
            if s == "tiferet":
                self._yosher(ctx)
            ran_here = False
            for fn, need in self._stages[s]:
                if v < need:
                    continue
                ctx["_cur"] = s
                t0 = time.perf_counter()
                err = None
                with self.meter.span(s) as sp:
                    try:
                        fn(ctx)
                    except Exception as e:
                        err = e
                if err is not None:
                    ctx.klipa(s, "exception", "%s: %s" % (type(err).__name__, err))
                ctx["budget"].charge(sp.joules)
                if not ran_here:
                    spent[s], ran_here = 0.0, True          # the latest cost of this sefirah = the redo estimate
                spent[s] += sp.joules
                ctx["trace"].append({"s": s, "fn": getattr(fn, "__name__", "?"), "v": ctx["vessel"],
                                     "igul": ctx["round"], "ok": err is None,
                                     "sec": round(time.perf_counter() - t0, 6), "j": sp.joules})
            ctx["_cur"] = None
            if s in STATIONS and self._stations[s]:
                ok, p, why = self._check(ctx, s)
                if ok is False:
                    rejected_now = True
                    ctx["_last_reject_station"] = s
                    if p is not None:
                        ctx["_station_p"] = p
                    aviut = max(_MIN_AVIUT[s], min(3, aviut_level + 1))
                    start = _AVIUT_START[aviut]
                    redo_j = sum(spent.get(x, 0.0) for x in SEFIROT[start:i + 1])
                    can = ctx["returns"] < self.max_returns and redo_j <= ctx["budget"].left()
                    ctx["trace"].append({"return": aviut if can else None, "station": s, "why": _short(why, 200),
                                         "p": p, "redo_j": redo_j,
                                         "blocked": None if can else ("max_returns" if ctx["returns"] >=
                                                                      self.max_returns else "budget")})
                    if can:
                        aviut_level = aviut
                        ctx["returns"] += 1
                        ctx["returned"] = {"station": s, "why": str(why), "p": p, "aviut": aviut}
                        self._reject_arms(ctx, start, s)
                        self._clear(ctx, start)
                        rejected_now = False
                        i = start
                        continue
                elif ok is True and p is not None:
                    ctx["_station_p"] = p
            i += 1
        return not rejected_now

    def _check(self, ctx, s):
        """All stations after `s` must pass. A station that raises is a klipa and gives no verdict."""
        ctx["_cur"] = s
        last_p, any_ok = None, None
        for fn in self._stations[s]:
            try:
                with self.meter.span("station:" + s) as sp:
                    res = fn(ctx)
                ctx["budget"].charge(sp.joules)
                ok, p, why = (tuple(res) + (None, None, ""))[:3] if isinstance(res, (tuple, list)) else \
                    (bool(res), None, "")
            except Exception as e:
                ctx.klipa(s, "exception", "station: %s: %s" % (type(e).__name__, e))
                continue
            p = None if p is None else float(p)
            ctx["trace"].append({"station": s, "fn": getattr(fn, "__name__", "?"), "ok": bool(ok), "p": p,
                                 "why": _short(why, 200), "igul": ctx["round"]})
            if not ok:
                ctx["_cur"] = None
                return False, p, why
            any_ok, last_p = True, (p if p is not None else last_p)
        ctx["_cur"] = None
        return any_ok, last_p, ""

    def _yosher(self, ctx):
        """chesed x gevurah -> tiferet: a candidate gevurah did not pass never reaches tiferet."""
        cands = list(ctx.get("candidates") or [])
        rej = ctx.get("_rejected") or []
        allowed = ctx.get("_allowed") or []
        gev_failed = any(k.get("sefirah") == "gevurah" and k.get("kind") == "exception" and
                         k.get("round") == ctx.get("round") for k in ctx.get("klipot", []) if not k.get("_used"))
        keep, out = [], []
        for c in cands:
            why = None
            for it, w in rej:
                if _same(it, c):
                    why = w or "gevurah rejected"
                    break
            if why is None and gev_failed and not any(_same(a, c) for a in allowed):
                why = "gevurah failed before checking it"
            if why is None:
                keep.append(c)
            else:
                out.append({"item": c, "why": why})
                ctx.klipa("gevurah", "rejected", why, c)
        ctx["candidates"] = keep
        ctx.setdefault("rejected_candidates", []).extend(out)
        ctx["_rejected"], ctx["_allowed"] = [], []

    def _reject_arms(self, ctx, start, station):
        """Arms registered by the stages that are redone get the station's rejection as a 0 outcome (in feedback)."""
        keep_src, moved = [], []
        for a, c, s in ctx.get("_arm_src", []):
            if s is not None and _IDX.get(s, -1) >= start:
                moved.append([a, c, station])
            else:
                keep_src.append((a, c, s))
        ctx["_arm_src"] = keep_src
        dedup = []
        for a, c, _ in keep_src:
            if [a, c] not in dedup:
                dedup.append([a, c])
        ctx["arms"] = dedup
        ctx["_rejected_arms"].extend(moved)

    def _clear(self, ctx, start):
        ctx["answer"] = None
        ctx["confidence"] = None
        ctx["verdict"] = None
        ctx.pop("_station_p", None)
        if start <= _IDX["chesed"]:
            ctx["candidates"] = []
            ctx["_rejected"], ctx["_allowed"] = [], []
        for k in ctx.get("klipot", []):
            k["_used"] = True                                         # old gevurah failures do not block the redo

    def _confidence(self, ctx):
        raw = ctx.get("confidence")
        try:
            raw = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            raw = None
        if raw is None:
            raw = ctx.get("_station_p")
        ctx["_conf_known"] = raw is not None
        if raw is None:
            raw = 0.5
        raw = min(1.0, max(0.0, raw))
        with self._lock:
            cal = self.calibrator.apply(raw)
        ctx["confidence_raw"] = raw
        ctx["confidence"] = float(cal)
        return ctx["confidence"]

    def _speak_honestly(self, ctx):
        ans = ctx.get("answer")
        if ans is None or (isinstance(ans, str) and not ans.strip()):
            reason = None
            rr = [t for t in ctx.get("trace", []) if t.get("station") and t.get("ok") is False]
            ex = [k for k in ctx.get("klipot", []) if k.get("kind") == "exception"]
            if ex:
                reason_he = "שלב %s נכשל" % ex[-1]["sefirah"]          # never the exception text to the user
                reason = "stage %s failed (details in the klipot ledger)" % ex[-1]["sefirah"]
            elif rr:
                reason_he = "הבדיקה אחרי %s דחתה את התשובה" % rr[-1]["station"]
                reason = "the check after %s rejected it: %s" % (rr[-1]["station"], rr[-1].get("why") or "")
            else:
                reason_he = "אף שלב לא נתן תשובה"
                reason = "no stage produced an answer"
            ctx["answer"] = "אני לא יודע: %s. / I do not know: %s." % (reason_he, reason)
            ctx["verdict"] = "TIKU"
            ctx["tiku_reason"] = reason
            if ctx.get("confidence") is None:
                ctx["confidence"] = 0.0
            return
        if not ctx.get("verdict"):
            if ctx.get("_final_ok") is False:
                ctx["verdict"] = "REJECTED"
            elif (ctx.get("confidence") or 0.0) < self.p_goal:
                ctx["verdict"] = "UNSURE"
            else:
                ctx["verdict"] = "OK"

    # ================================================================ yesod: the kit's own bookkeeping
    def _flush_klipot(self, ctx, rows):
        out = []
        for k in rows:
            r = {kk: vv for kk, vv in k.items() if not kk.startswith("_")}
            r["klipa"] = r.pop("kind", None)
            r.update({"run": ctx.get("run"), "qkind": ctx.get("kind"), "q_sha": _sha(ctx.get("question")),
                      "question": _short(ctx.get("question"), _Q_MAX)})
            out.append(r)
        if out:
            self.keep.klipa(out)
            with self._lock:
                self.counters["klipot"] += len(out)

    def _yesod(self, ctx):
        ans = ctx.get("answer")
        stages = [t["s"] for t in ctx["trace"] if "s" in t]
        js = float(ctx.get("joules") or 0.0)
        jm = float(ctx.get("joules_measured") or 0.0)
        self._flush_klipot(ctx, ctx.get("klipot", []))
        with self._lock:
            self.counters["answers"] += 1
            self.counters["returns"] += ctx["returns"]
            self.counters["climbs"] += ctx.get("climbs", 0)
            if ctx.get("verdict") == "TIKU":
                self.counters["tiku"] += 1
            self.joules["sum"] += js
            self.joules["measured"] += jm
            self.joules["estimated"] += js - jm
            self.joules["n"] += 1
            self.joules["last20"] = (self.joules["last20"] + [js])[-20:]
            n_ans = self.counters["answers"]
            self.keep.ledger({"run": ctx["run"], "kind": ctx.get("kind"), "vessel": ctx.get("vessel"),
                              "rounds": ctx["round"], "returns": ctx["returns"], "stages": stages,
                              "klipot_n": len(ctx.get("klipot", [])), "confidence": ctx.get("confidence"),
                              "confidence_raw": ctx.get("confidence_raw"), "verdict": ctx.get("verdict"),
                              "joules": js, "joules_measured": jm, "joules_source": ctx.get("joules_source"),
                              "q_sha": _sha(ctx.get("question")), "answer_sha": _sha(ans)})
            self.keep.pending({"run": ctx["run"], "kind": ctx.get("kind"), "conf_raw": ctx.get("confidence_raw"),
                               "conf": ctx.get("confidence"), "arms": ctx.get("arms", []),
                               "rejected": ctx.get("_rejected_arms", []), "q_sha": _sha(ctx.get("question")),
                               "question": _short(ctx.get("question"), _Q_MAX), "verdict": ctx.get("verdict")})
            self._progress()
            today = time.strftime("%Y-%m-%d")
            if self._diary_day is None:
                self._diary_day = today
            elif self._diary_day != today:
                prev, self._diary_day = self._diary_day, today
                self.keep.diary(prev)
            if self.save_every and n_ans % int(self.save_every) == 0:
                self._save("every-%d" % int(self.save_every))

    def _progress(self):
        l20 = self.joules["last20"]
        self.keep.progress(answers=self.counters["answers"], graded=self.counters["graded"],
                           right=self.counters["right"], klipot=self.counters["klipot"],
                           returns=self.counters["returns"], climbs=self.counters["climbs"],
                           tiku=self.counters["tiku"],
                           joules_mean_last20=(sum(l20) / len(l20)) if l20 else None,
                           joules_source="mixed" if (self.joules["measured"] > 0 and self.joules["estimated"] > 0)
                           else ("measured" if self.joules["measured"] > 0 else "estimated"))

    def _save(self, why):
        with self._lock:
            self._catch_up()
            self.counters["saves"] += 1
            return self.keep.save(self._state(), why)

    def save(self, why="manual"):
        """Public: save now (e.g. on a clean shutdown)."""
        return self._save(why)

    # ================================================================ the closed loop
    def feedback(self, run_id, outcome, source):
        """A graded outcome (0..1) for an earlier run, from this or a later process. Credits ctx.arms with the
        outcome, the arms of stages redone by an or-chozer return with 0, pushes shells ("all" and the kind),
        stores the (confidence, outcome) pair and refits the calibrator every 10 grades, then saves.
        -> {"ok": bool, "why": str, ...}"""
        try:
            o = min(1.0, max(0.0, float(outcome)))
        except (TypeError, ValueError):
            return {"ok": False, "why": "outcome is not a number: %r" % (outcome,)}
        with self._lock:
            self._catch_up()                                          # grades another process wrote come first
            if (run_id, str(source)) in self._graded:
                return {"ok": False, "why": "already graded by %s" % source}
            pend = self.keep.find_pending(run_id)
            if pend is None:
                return {"ok": False, "why": "run %s not found in %s (explore=False runs are not kept)" %
                        (run_id, self.keep.p_pending)}
            self.keep.grade({"run": run_id, "outcome": o, "source": str(source), "kind": pend.get("kind"),
                             "conf_raw": pend.get("conf_raw"), "arms": pend.get("arms", []),
                             "rejected": pend.get("rejected", []), "q_sha": pend.get("q_sha"),
                             "question": pend.get("question")})
            applied = self._catch_up()
            self._save("feedback")
            return {"ok": True, "why": "graded", "applied": applied, "graded": self.counters["graded"]}

    def _init_graded(self):
        rows, _ = read_jsonl(self.keep.p_grades)
        self._graded = set((r.get("run"), str(r.get("source"))) for r in rows)

    def _catch_up(self):
        """Apply every grade line not yet applied (grades.jsonl is the truth; the checkpoint stores the byte offset
        it has consumed). This is how a grade written by another process is never lost."""
        with self._lock:
            try:
                size = os.path.getsize(self.keep.p_grades)
            except OSError:
                return 0
            if size <= self.grades_offset:
                return 0
            rows, end = read_jsonl(self.keep.p_grades, self.grades_offset)
            for r in rows:
                self._apply_grade(r)
            self.grades_offset = end
            if rows:
                self._progress()
            return len(rows)

    def _apply_grade(self, r):
        o = min(1.0, max(0.0, float(r.get("outcome", 0.0))))
        kind = r.get("kind") or "general"
        for a in r.get("arms") or []:
            self.trust.update(a[0], a[1], o)
        for a in r.get("rejected") or []:
            self.trust.update(a[0], a[1], 0.0)
        self.shells.push("all", o)
        self.shells.push(kind, o)
        if r.get("conf_raw") is not None:
            self.pairs.append([float(r["conf_raw"]), o])
            self.pairs = self.pairs[-self.max_pairs:]
        self.counters["graded"] += 1
        if o >= 0.5:
            self.counters["right"] += 1
        self._graded.add((r.get("run"), str(r.get("source"))))
        if self.counters["graded"] % int(self.refit_every) == 0:
            self.calibrator.fit(self.pairs)

    # ================================================================ state
    def _state(self):
        with self._lock:
            return json.loads(json.dumps({
                "v": 1, "mind": self.mind, "trust": self.trust.state(), "shells": self.shells.state(),
                "calibrator": self.calibrator.state(), "pairs": self.pairs, "counters": self.counters,
                "joules": self.joules, "grades_offset": self.grades_offset, "diary_day": self._diary_day}))

    def _set_state(self, s):
        with self._lock:
            self.trust = _stats.TrustTable.from_state(s.get("trust") or {}, seed=self.seed)
            self.shells = Shells.from_state(s.get("shells") or {})
            self.calibrator = _stats.Calibrator.from_state(s.get("calibrator") or {})
            self.pairs = [list(p) for p in (s.get("pairs") or [])]
            self.counters.update(s.get("counters") or {})
            self.joules.update(s.get("joules") or {})
            self.grades_offset = int(s.get("grades_offset") or 0)
            self._diary_day = s.get("diary_day")

    def _trust_calib_state(self):
        with self._lock:
            return json.loads(json.dumps({"trust": self.trust.state(), "calibrator": self.calibrator.state()}))

    def _set_trust_calib(self, s):
        with self._lock:
            self.trust = _stats.TrustTable.from_state(s["trust"], seed=self.seed)
            self.calibrator = _stats.Calibrator.from_state(s["calibrator"])

    # ================================================================ stats
    def stats(self):
        with self._lock:
            self._catch_up()
            arms = {}
            for k in self.trust.t:
                arm, c = k.split("|", 1)
                arms.setdefault(arm, set()).add(c)
            table = []
            for arm in sorted(arms):
                table.append({"arm": arm, "mean": self.trust.mean(arm), "lower": self.trust.lower(arm),
                              "n": self.trust.n(arm),
                              "by_ctx": {c: {"mean": self.trust.mean(arm, c), "n": self.trust.n(arm, c)}
                                         for c in sorted(arms[arm]) if c != self.trust.ALL}})
            pairs = list(self.pairs)
            cal_pairs = [(self.calibrator.apply(c), o) for c, o in pairs]
            l20 = self.joules["last20"]
            return {
                "mind": self.mind, "counters": dict(self.counters),
                "trust": sorted(table, key=lambda r: -r["mean"]),
                "calibration": {"n": len(pairs), "brier_raw": _stats.brier(pairs), "ece_raw": _stats.ece(pairs),
                                "brier": _stats.brier(cal_pairs), "ece": _stats.ece(cal_pairs),
                                "fitted": bool(self.calibrator.xs)},
                "shells": {k: {"drift": self.shells.drift(k), "recent": self.shells.recent(k)}
                           for k in self.shells.keys()},
                "joules_per_answer": {"mean": self.joules["sum"] / self.joules["n"] if self.joules["n"] else None,
                                      "last20_mean": sum(l20) / len(l20) if l20 else None, "n": self.joules["n"],
                                      "measured_j": self.joules["measured"],
                                      "estimated_j": self.joules["estimated"]},
                "energy": self.meter.report(),
            }
