"""etzmind.keep - a mind's memory on disk: checkpoint (through almasave, the ONE checkpoint library), ledger,
klipot, grades, progress counter (MURPHY), diary.
Vanilla: JSON lines, atomic rename / Novel: nothing - bookkeeping.

Files in `home`:
  ckpt/<name>.ckpt (+ rotations, MANIFEST.json)  - via almasave.Saver, atomic
  ledger.jsonl    one row per answer (schema "ledger-1-mind")
  klipot.jsonl    one row per klipa (the hard-examples list for night replay)
  grades.jsonl    one row per graded outcome (self-contained: the Tree replays it into trust/shells/calibrator)
  pending.jsonl   one row per explored answer, so a grade can arrive in a later process
  progress.json   {answers, graded, klipot, last_at, ...} atomic rewrite - the MURPHY counter
  diary.jsonl     one line per day
"""
import datetime
import importlib.util
import json
import os
import signal
import sys
import threading
import time
import weakref

_ALMASAVE = None
_ALMASAVE_LOCK = threading.Lock()


def _candidates():
    env = os.environ.get("ALMASAVE_PATH")
    out = []
    if env:
        out.append(env if env.endswith(".py") else os.path.join(env, "almasave.py"))
    out.append(r"D:\CLAUDE\david-infra\almasave.py")
    out.append(os.path.join(os.path.expanduser("~"), "david-infra", "almasave.py"))
    return out


def almasave():
    """The real module david-infra/almasave.py (env ALMASAVE_PATH, then D:\\CLAUDE\\david-infra, then ~/david-infra).
    Never a second checkpoint library: raises ImportError when none of them exists."""
    global _ALMASAVE
    if _ALMASAVE is not None:
        return _ALMASAVE
    with _ALMASAVE_LOCK:
        if _ALMASAVE is not None:
            return _ALMASAVE
        tried = []
        for p in _candidates():
            tried.append(p)
            if os.path.isfile(p):
                spec = importlib.util.spec_from_file_location("almasave", p)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if not hasattr(mod, "Saver"):
                    continue
                sys.modules.setdefault("almasave", mod)
                _ALMASAVE = mod
                return mod
        raise ImportError("etzmind.keep: almasave.py not found (tried %s). Set ALMASAVE_PATH." % ", ".join(tried))


def _json_writer(obj, f):
    f.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def _json_reader(f):
    return json.loads(f.read().decode("utf-8"))


def _atomic(path, data):
    mod = almasave()
    w = getattr(mod, "_atomic_write_bytes", None)
    if w is not None:
        return w(path, data)
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _day_of(t):
    return datetime.datetime.fromtimestamp(float(t)).strftime("%Y-%m-%d")


def read_jsonl(path, start=0):
    """(rows, end_offset). Reads complete lines from byte offset `start`; a torn last line is left for later."""
    rows = []
    try:
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read()
    except OSError:
        return rows, start
    end = data.rfind(b"\n")
    if end < 0:
        return rows, start
    for ln in data[:end + 1].splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln.decode("utf-8")))
        except ValueError:
            continue
    return rows, start + end + 1


# ---------------------------------------------------------------- signals: one process-wide handler, chained
_WATCHED = weakref.WeakSet()
_PREV = {}
_SIG_LOCK = threading.Lock()


def _signals():
    out = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):
        out.append(signal.SIGBREAK)
    return out


def _on_signal(signum, frame):
    for k in list(_WATCHED):
        try:
            k._save_on_signal(signum)
        except Exception as e:                          # a failed save must not block the exit
            sys.stderr.write("[etzmind.keep] save on signal failed: %s\n" % e)
    prev = _PREV.get(signum)
    if callable(prev):
        return prev(signum, frame)                     # e.g. default_int_handler -> KeyboardInterrupt as before
    if prev == signal.SIG_IGN:
        return None
    raise SystemExit(128 + int(signum))                 # SIG_DFL: the process ends, as it would have


def install_signals():
    """Install the save-then-chain handler once per process. Only from the main thread; anywhere else (an HTTP
    server thread) it is a no-op that returns False and never raises."""
    if threading.current_thread() is not threading.main_thread():
        return False
    with _SIG_LOCK:
        ok = False
        for s in _signals():
            try:
                cur = signal.getsignal(s)
                if cur is _on_signal:
                    ok = True
                    continue
                signal.signal(s, _on_signal)
                _PREV[s] = cur
                ok = True
            except (ValueError, OSError, RuntimeError):
                pass
        return ok


class Keep:
    def __init__(self, home, name):
        self.home = os.path.abspath(os.path.expanduser(home))
        self.name = name
        os.makedirs(self.home, exist_ok=True)
        mod = almasave()
        self.saver = mod.Saver(os.path.join(self.home, "ckpt"), name=name, every_s=1e18, keep=3,
                               writer=_json_writer, reader=_json_reader, log=lambda *a, **k: None)
        self.lock = threading.RLock()
        self.round = 0
        self._state_fn = None
        self.p_ledger = os.path.join(self.home, "ledger.jsonl")
        self.p_klipot = os.path.join(self.home, "klipot.jsonl")
        self.p_grades = os.path.join(self.home, "grades.jsonl")
        self.p_pending = os.path.join(self.home, "pending.jsonl")
        self.p_progress = os.path.join(self.home, "progress.json")
        self.p_diary = os.path.join(self.home, "diary.jsonl")
        self._seq = self._tail_seq(self.p_ledger)
        self._progress = {}
        try:
            with open(self.p_progress, "r", encoding="utf-8") as f:
                self._progress = json.load(f)
        except (OSError, ValueError):
            self._progress = {}

    # ---------------------------------------------------------------- checkpoint
    def save(self, state, why="scheduled"):
        """Atomic, rotated, via almasave.Saver (json). Returns the almasave manifest."""
        with self.lock:
            self.round += 1
            return self.saver.save(state, self.round, why)

    def load(self):
        """-> dict or None (the newest checkpoint that verifies; almasave falls back to an older rotation)."""
        with self.lock:
            got = self.saver.load()
            if not got:
                return None
            state, rnd = got
            self.round = int(rnd)
            return state

    def watch(self, state_fn):
        """Save state_fn() on SIGINT/SIGTERM (and SIGBREAK on Windows), then let the previous handler act.
        Safe to call from any thread: signal handlers are installed only from the main thread."""
        self._state_fn = state_fn
        _WATCHED.add(self)
        return install_signals()

    def _save_on_signal(self, signum):
        if self._state_fn is not None:
            self.save(self._state_fn(), "signal-%d" % int(signum))

    # ---------------------------------------------------------------- append-only files
    def _append(self, path, rows):
        if isinstance(rows, dict):
            rows = [rows]
        data = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows).encode("utf-8")
        with self.lock:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
            try:
                os.write(fd, data)
                try:
                    os.fsync(fd)
                except OSError:
                    pass
            finally:
                os.close(fd)

    @staticmethod
    def _tail_seq(path):
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 65536))
                tail = f.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return 0
        for ln in reversed(tail):
            try:
                row = json.loads(ln)
                if "seq" in row:
                    return int(row["seq"])
            except ValueError:
                continue
        return 0

    def ledger(self, row):
        """Append one answer to home/ledger.jsonl (schema "ledger-1-mind"); seq continues across restarts."""
        with self.lock:
            self._seq += 1
            r = {"v": "ledger-1-mind", "seq": self._seq, "t": round(time.time(), 3), "mind": self.name}
            r.update({k: v for k, v in row.items() if k not in ("seq", "v")})
            r.setdefault("mind", self.name)
            self._append(self.p_ledger, r)
            return self._seq

    def klipa(self, row):
        """Append one or more klipot rows to home/klipot.jsonl."""
        rows = [row] if isinstance(row, dict) else list(row)
        t = round(time.time(), 3)
        out = []
        for r in rows:
            x = {"t": t, "mind": self.name}
            x.update(r)
            out.append(x)
        if out:
            self._append(self.p_klipot, out)

    def grade(self, row):
        x = {"t": round(time.time(), 3), "mind": self.name}
        x.update(row)
        self._append(self.p_grades, x)

    def pending(self, row):
        x = {"t": round(time.time(), 3), "mind": self.name}
        x.update(row)
        self._append(self.p_pending, x)

    def find_pending(self, run_id):
        rows, _ = read_jsonl(self.p_pending)
        for r in reversed(rows):
            if r.get("run") == run_id:
                return r
        return None

    def progress(self, **counters):
        """Atomic rewrite of home/progress.json {answers, graded, klipot, last_at, ...} - the MURPHY counter."""
        with self.lock:
            self._progress.update(counters)
            self._progress["mind"] = self.name
            self._progress["last_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            _atomic(self.p_progress, json.dumps(self._progress, ensure_ascii=False, indent=1).encode("utf-8"))
            return dict(self._progress)

    def diary(self, day=None):
        """One line per day in home/diary.jsonl: answers, graded, right, joules, good point of the day (the
        best-scored answer graded that day), klipot_n. Re-running a day replaces its line. Returns the row."""
        day = day or time.strftime("%Y-%m-%d")
        led, _ = read_jsonl(self.p_ledger)
        grs, _ = read_jsonl(self.p_grades)
        kls, _ = read_jsonl(self.p_klipot)
        led = [r for r in led if "t" in r and _day_of(r["t"]) == day]
        grs = [r for r in grs if "t" in r and _day_of(r["t"]) == day]
        kn = sum(1 for r in kls if "t" in r and _day_of(r["t"]) == day)
        jm = sum(float(r.get("joules_measured") or 0.0) for r in led)
        je = sum(float(r.get("joules") or 0.0) for r in led) - jm
        good = None
        if grs:
            g = max(grs, key=lambda r: (float(r.get("outcome", 0)), float(r.get("conf_raw") or 0)))
            good = {"run": g.get("run"), "outcome": g.get("outcome"), "q_sha": g.get("q_sha"),
                    "question": (g.get("question") or "")[:200], "source": g.get("source")}
        row = {"day": day, "mind": self.name, "answers": len(led), "graded": len(grs),
               "right": sum(1 for r in grs if float(r.get("outcome", 0)) >= 0.5),
               "joules": jm + je, "joules_measured": jm, "joules_estimated": je,
               "joules_source": "mixed" if (jm > 0 and je > 0) else ("measured" if jm > 0 else "estimated"),
               "good_point": good, "klipot_n": kn}
        with self.lock:
            old, _ = read_jsonl(self.p_diary)
            keep = [r for r in old if r.get("day") != day] + [row]
            keep.sort(key=lambda r: r.get("day", ""))
            _atomic(self.p_diary, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep).encode("utf-8"))
        return row
