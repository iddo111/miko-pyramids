#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_miko.py -- the MIKO v2 organism process (lane K1). Runs on eran3.

Contract with M2's systemd unit child-miko-brain.service:
    python3 run_miko.py --run $RUN --hb-s $HB_S [--soak S | --question Q]

  --run DIR     run dir: brain.ckpt, heartbeat.json and selfedits.jsonl live here
  --hb-s S      heartbeat period seconds (default 5)
  --soak S      run S seconds of synthetic curiosity steps, then save and exit 0
                (the K1 10-minute no-NaN proof; no network, no fleet calls)
  --question Q  one real search run through K2's door_search with this brain
                (fleet routing is door_search's own rule-3 enforcement), then
                back to idle stepping. Repeatable via questions.jsonl later.
  (default)     idle curiosity loop: synthetic sparks from the brain's own
                recent context statistics, forever, until SIGTERM.

M3-ASK (2026-09-25): the idle loop also WATCHES <run>/questions.jsonl (the
window's POST /ask appends there). One question at a time goes through
door_search.run_door in a worker thread (the door's own page/time budget
bounds the run; the heartbeat keeps beating meanwhile). Progress lands in
<run>/answers.jsonl: a "searching" record when the run starts, then a "done"
record {id, status, answer, verified_claims, sources, started, finished}.
The cursor (last finished id) is checkpointed atomically in ask_state.json,
and the answered set is rebuilt from answers.jsonl on every start -- a
restart resumes, never re-answers, never drops a question (AUTOSAVE law).
SHABBAT LAW: on shabbat-listen questions ARE answered but nothing is LEARNED
from them -- the run's reward is queued to pending_learning.jsonl and fed to
the brain only after havdalah (mode leaves rest/shabbat-listen).

Laws honoured here: SIGTERM -> final atomic ckpt -> exit 0; resume from
brain.ckpt on start (unknown door/kind refuses, exit 6); RAM gate >= 20 GB
available on Linux before starting (exit 4, never starve the tamar sibling);
PYTHONIOENCODING=utf-8 is the unit's job; nice 19 is the unit's Nice=19.
No fleet calls from this file. dgx4:8450 is never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # miko2/
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_WIN = _HERE / "window"
if _WIN.is_dir() and str(_WIN) not in sys.path:
    sys.path.insert(0, str(_WIN))

from alma_lang.miko_brain import DoorError, MikoBrain  # noqa: E402,F401
from alma_lang.bio_v2 import MikoBrainV2  # noqa: E402

try:
    from heartbeat import beat, write_heartbeat      # M2's contract (window/)
except ImportError:                                   # window not shipped
    beat = write_heartbeat = None

# M3-ASK: the door is imported at module level ON PURPOSE. door_search installs
# its own SIGTERM handler at import time (K2's --resume path); importing here,
# BEFORE main() installs this file's handler, keeps the organism's
# SIGTERM -> final atomic ckpt law in force while a door run is in flight.
try:
    import door_search as _door                     # K2's search door
except Exception:                                   # the door is not the brain
    _door = None

MIN_AVAIL_GB = 20.0
_STOP = {"flag": False}


def _sigterm(signum, frame):
    _STOP["flag"] = True


def mem_available_gb():
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return None     # Windows dev box: no gate


def idle_sparks(brain: MikoBrain, rng):
    """Self-generated curiosity sparks: the brain's own demo distribution,
    slowly mutated by its reward EMA so the idle loop is not a frozen tape."""
    import numpy as np

    p = 0.05 + 0.05 * max(0.0, min(1.0, brain.reward_ema))
    return (rng.random(MikoBrain.sparks_dim) < p).astype(np.float32)


# ==================================================================== M3-ASK
ASK_POLL_S = 2.0


def _read_jsonl(path: Path) -> list:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        pass
    return out


def _append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _save_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name("%s.tmp.%d" % (path.name, os.getpid()))
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Asker:
    """Lane M3-ASK: watches <run>/questions.jsonl, answers one question at a
    time through K2's door (worker thread; the live brain is never touched by
    the door -- it uses its own, exactly like --question). The answer set is
    rebuilt from answers.jsonl on every start, so a restart never re-answers
    and never drops; the cursor in ask_state.json is the checkpoint record.
    SHABBAT: answers happen, learning is queued to pending_learning.jsonl and
    drained into brain.learn only once the mode leaves rest/shabbat-listen."""

    def __init__(self, run_dir: Path, brain: MikoBrain,
                 pages: int = 10, minutes: float = 8.0):
        self.run_dir = Path(run_dir)
        self.brain = brain
        self.pages = pages
        self.minutes = minutes
        self.q_path = self.run_dir / "questions.jsonl"
        self.a_path = self.run_dir / "answers.jsonl"
        self.state_path = self.run_dir / "ask_state.json"
        self.pl_path = self.run_dir / "pending_learning.jsonl"
        self.current = None          # {"id","q","started","thread","report","error"}
        self.cursor = self._load_cursor()

    def _load_cursor(self):
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8")).get("cursor")
        except Exception:
            return None

    def _save_cursor(self, qid: str) -> None:
        self.cursor = qid
        _save_json_atomic(self.state_path, {"cursor": qid, "ts": time.time()})

    def answered_ids(self) -> set:
        return {str(r["id"]) for r in _read_jsonl(self.a_path)
                if r.get("id") and r.get("status") in ("done", "error")}

    def next_pending(self):
        done = self.answered_ids()
        busy = self.current["id"] if self.current else None
        for rec in _read_jsonl(self.q_path):
            qid = rec.get("id")
            if qid and rec.get("q") and str(qid) not in done and str(qid) != busy:
                return rec
        return None

    def shabbat(self) -> bool:
        """The CALENDAR decides, not the circadian mode. On Shabbat night fatigue
        puts the brain to sleep ("asleep" pre-empts "rest"), and the old mode-only
        gate drained 4 Shabbat rewards at 22:03 on 2026-09-25. Fails closed: a
        broken clock keeps the learning queued rather than learning on Shabbat."""
        if self.brain.mode_hb in ("rest", "shabbat-listen"):
            return True
        try:
            return bool(self.brain._clock().get("shabbat"))
        except Exception as e:  # noqa: BLE001
            print("ask: calendar unreadable (%s) -- treating as Shabbat" % e, flush=True)
            return True

    def status_note(self) -> str:
        if self.current is not None:
            return "ask:searching %s" % self.current["id"]
        return "ask:idle cursor=%s" % (self.cursor or "-")

    def tick(self) -> None:
        if _door is None:
            return
        if not self.shabbat():
            self._drain_pending_learning()
        if self.current is not None:
            if self.current["thread"].is_alive():
                return
            self._finish()
        nxt = self.next_pending()
        if nxt is not None:
            self._start(nxt)

    def _start(self, rec: dict) -> None:
        qid, q = str(rec["id"]), str(rec["q"])
        cur = {"id": qid, "q": q, "started": time.time(),
               "report": None, "error": None}
        _append_jsonl(self.a_path, {"id": qid, "status": "searching",
                                    "started": cur["started"]})
        print("ask: %s searching: %r" % (qid, q[:80]), flush=True)
        shabbat = self.shabbat()

        def work():
            try:
                # V2-B7: Shabbat runs the REAL brain with learning rate 0
                # (MIKO_FROZEN=1 -> MikoBrainV2(frozen=True): it ranks, it
                # writes nothing). The StubBrain swap is gone; the reward is
                # still queued for havdalah in _finish. One worker at a time.
                prev = os.environ.get("MIKO_FROZEN")
                if shabbat:
                    os.environ["MIKO_FROZEN"] = "1"
                try:
                    # V2-B11: the living brain searches (frozen on Shabbat)
                    fz = getattr(self.brain, "frozen", None)
                    if fz is not None:
                        self.brain.frozen = bool(shabbat)
                    try:
                        cur["report"] = _door.run_door(
                            q, max_pages=self.pages, max_minutes=self.minutes,
                            brain=self.brain)
                    finally:
                        if fz is not None:
                            self.brain.frozen = fz
                finally:
                    if prev is None:
                        os.environ.pop("MIKO_FROZEN", None)
                    else:
                        os.environ["MIKO_FROZEN"] = prev
            except Exception as e:              # the door is not the brain
                cur["error"] = "%s: %s" % (type(e).__name__, e)

        t = threading.Thread(target=work, daemon=True, name="miko-ask")
        cur["thread"] = t
        self.current = cur
        t.start()

    def _verified_claims(self, report: dict) -> list:
        """Claims the logic layer VERIFIED, recovered from the door run's own
        journal: the door journals every claim, and journals verdicts ONLY for
        claims not verified (claim text truncated to 90 chars), so verified =
        claims whose 90-char prefix appears in no verdict."""
        out, seen = [], set()
        run_dir = report.get("run_dir")
        if not run_dir:
            return out
        for ev in _read_jsonl(Path(run_dir) / "journal.jsonl"):
            if ev.get("kind") != "claims":
                continue
            judged = {str(v.get("claim", "")) for v in (ev.get("verdicts") or [])}
            for c in ev.get("claims") or []:
                c = str(c)
                if c[:90] in judged or c in seen:
                    continue
                seen.add(c)
                out.append(c)
        return out

    def _finish(self) -> None:
        cur, self.current = self.current, None
        finished = time.time()
        if cur["error"] is not None:
            _append_jsonl(self.a_path,
                          {"id": cur["id"], "status": "error",
                           "answer": "החיפוש נכשל: %s" % cur["error"],
                           "verified_claims": [], "sources": [],
                           "started": cur["started"], "finished": finished})
            self._save_cursor(cur["id"])
            print("ask: %s error: %s" % (cur["id"], cur["error"]), flush=True)
            return
        rep = cur["report"] or {}
        reward = float((rep.get("reward") or {}).get("total", 0.0))
        sources = [{"url": p.get("url"), "title": p.get("title"),
                    "n_verified": p.get("n_verified", 0)}
                   for p in rep.get("pages", []) if p.get("url")]
        verified = self._verified_claims(rep)
        _append_jsonl(self.a_path,
                      {"id": cur["id"], "status": "done",
                       "answer": rep.get("synthesis", ""),
                       "verified_claims": verified, "sources": sources,
                       "reward": round(reward, 3), "run_dir": rep.get("run_dir"),
                       "door_brain": rep.get("brain"),
                       "started": cur["started"], "finished": finished})
        self._save_cursor(cur["id"])
        if self.shabbat():
            # SHABBAT LAW: answered, NOT learned. Queued for after havdalah.
            _append_jsonl(self.pl_path,
                          {"id": cur["id"], "reward": reward, "ts": finished,
                           "note": "shabbat: answered, learning queued for havdalah"})
            print("ask: %s done (shabbat: reward %.3f QUEUED, not learned)"
                  % (cur["id"], reward), flush=True)
        else:
            self.brain.learn(reward)     # Friday law: outcome only
            print("ask: %s done (reward %.3f learned)" % (cur["id"], reward),
                  flush=True)

    def _drain_pending_learning(self) -> None:
        if not self.pl_path.exists():
            return
        recs = _read_jsonl(self.pl_path)
        for r in recs:
            try:
                self.brain.learn(float(r.get("reward", 0.0)))
            except Exception:
                pass
        try:
            os.replace(self.pl_path, self.run_dir /
                       ("pending_learning.drained-%d.jsonl" % time.time()))
        except OSError:
            pass
        print("ask: havdalah drain: %d queued reward(s) learned" % len(recs),
              flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hb-s", type=float, default=5.0)
    ap.add_argument("--soak", type=float, default=0.0,
                    help="seconds; 0 = run until SIGTERM")
    ap.add_argument("--question", default=None)
    ap.add_argument("--ckpt-min-s", type=float, default=60.0)
    ap.add_argument("--ask-pages", type=int,
                    default=int(os.environ.get("MIKO_ASK_PAGES", "10")),
                    help="M3-ASK: per-question door page budget (door_search's own bound)")
    ap.add_argument("--ask-minutes", type=float,
                    default=float(os.environ.get("MIKO_ASK_MINUTES", "8.0")),
                    help="M3-ASK: per-question door time budget (door_search's own bound)")
    args = ap.parse_args()

    avail = mem_available_gb()
    if avail is not None and avail < MIN_AVAIL_GB:
        print("REFUSING: %.1f GB available (< %.1f) -- never starve the box"
              % (avail, MIN_AVAIL_GB))
        return 4

    run_dir = Path(args.run)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "brain.ckpt"

    if ckpt.exists():
        try:
            brain = MikoBrainV2.from_ckpt(ckpt)
        except (DoorError, ValueError, KeyError) as e:
            print("REFUSING resume: %s" % e)
            return 6
        brain.attach_autosave(run_dir, args.ckpt_min_s)
        print("resumed: step=%d ckpt_n=%d adapter=%s"
              % (brain.step, brain.ckpt_n, brain.adapter_version))
    else:
        brain = MikoBrainV2(ckpt_dir=run_dir, ckpt_min_s=args.ckpt_min_s)
        print("born: size=%d slots" % brain.birth_size)

    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGINT, _sigterm)

    import numpy as np
    rng = np.random.default_rng(20260925)

    if args.question:
        try:
            print("question run: %r" % args.question)
            _door.run_door(args.question, brain=brain)   # V2-B11: living brain
        except Exception as e:                   # the door is not the brain
            print("door run failed (brain unharmed): %s" % e)

    asker = Asker(run_dir, brain, pages=args.ask_pages,
                  minutes=args.ask_minutes)
    if _door is None:
        print("ask: door_search unavailable -- ask box will stay unanswered")
    else:
        print("ask: watching %s (budget %d pages / %.1f min; cursor=%s)"
              % (asker.q_path, asker.pages, asker.minutes,
                 asker.cursor or "-"))

    t0 = time.time()
    t_hb = 0.0
    t_ask = 0.0
    n0 = brain.step
    deadline = t0 + args.soak if args.soak > 0 else None
    while not _STOP["flag"]:
        # V2-B11: the door's worker thread now drives THIS brain; the idle
        # tick must not write into it while a search is in flight
        if asker.current is None:
            brain.one_step(idle_sparks(brain, rng))
            brain.learn(0.0)    # idle: neutral outcome, chemistry still ticks
        else:
            time.sleep(0.05)
        if deadline is not None and time.time() >= deadline:
            break
        now = time.time()
        if now - t_ask >= ASK_POLL_S:
            t_ask = now
            try:
                asker.tick()
            except Exception as e:              # the door is not the brain
                print("ask tick fault (brain unharmed): %s" % e, flush=True)
        if write_heartbeat is not None and now - t_hb >= args.hb_s:
            t_hb = now
            g = brain.gauges()
            hb = beat(g["step"], g["mode"],
                      steps_per_s=round((brain.step - n0) / max(1e-9, now - t0), 2),
                      reward_last=g["reward_last"], reward_ema=g["reward_ema"],
                      ckpt_t_last=g["ckpt_t_last"], ckpt_n=g["ckpt_n"],
                      note=("miko2 idle" + ("; soak" if args.soak else "")
                            + "; " + asker.status_note()))
            write_heartbeat(run_dir, hb)
        time.sleep(0.01)        # idle pace; the ladder measures raw speed

    path = brain.save()
    g = brain.gauges()
    summary = {"steps": g["step"], "mode": g["mode"], "nan_skips": g["nan_skips"],
               "size_slots": g["size_slots"], "ckpt": path, "ckpt_n": g["ckpt_n"],
               "reward_ema": g["reward_ema"], "growth_events": g["growth_events"]}
    print("RUN_MIKO_DONE " + json.dumps(summary, sort_keys=True))
    return 0 if g["nan_skips"] == 0 else 5


if __name__ == "__main__":
    sys.exit(main())
