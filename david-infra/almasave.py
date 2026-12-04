#!/usr/bin/env python3
"""almasave.py - ONE checkpoint library for every learner on the fleet (AUTOSAVE LAW, DAVID-INFRA step 2).
Vanilla: json, os.replace, sha256, signal / Novel: one library, one manifest, one drill for every learner.

What it guarantees:
  * ATOMIC: a checkpoint is written to <name>.tmp-<pid>, fsynced, then os.replace()d over <name>.ckpt. A kill at any
    instant leaves either the old file or the new file, never a half file.
  * SCHEDULE + SIGTERM: Saver.tick() saves every `every_s` seconds; install_signals() saves once more on SIGTERM/SIGINT
    and sets stop_requested so the learner's loop can exit cleanly.
  * RESUME: Saver.load() returns (state, round) from the newest checkpoint whose sha256 matches MANIFEST.json; a corrupt
    newest falls back to the previous one (keep=3 rotations).
  * ROUND COUNTER: the round is stored in the manifest and inside the state, and load() hands it back.
  * MANIFEST: MANIFEST.json {name, round, sha256, bytes, at, host, pid, file} written atomically after every save.

Use (a learner with a dict state; for torch pass writer=torch.save, reader=torch.load):
    from almasave import Saver
    sv = Saver("~/mybrain/ckpt", name="brain", every_s=300)
    state, rnd = sv.load() or ({}, 0)
    sv.install_signals(lambda: state, lambda: rnd)
    while not sv.stop_requested:
        rnd += 1; ...learn...
        sv.tick(state, rnd)            # saves when the interval has passed (cheap otherwise)
    sv.save(state, rnd)                # final save on a clean exit

Stdlib only. Rollback: a learner that stops importing this is back to its own saver; files it wrote stay where they are.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import sys
import time

__version__ = "1.0 (2026-10-31, claude-cli-DAVIDINFRA)"
_MANIFEST = "MANIFEST.json"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: str, data: bytes) -> None:
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path) or ".")


def _fsync_dir(d: str) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass  # Windows or a filesystem that refuses dir fsync: the rename is still atomic


class Saver:
    """One checkpoint folder, one name, rotated copies, a manifest, a schedule, a SIGTERM hook."""

    def __init__(self, folder: str, name: str = "ckpt", every_s: float = 300.0, keep: int = 3,
                 writer=None, reader=None, log=print):
        self.folder = os.path.expanduser(folder)
        self.name = name
        self.every_s = float(every_s)
        self.keep = max(1, int(keep))
        self.writer = writer      # writer(state, fileobj) -> None ; default json
        self.reader = reader      # reader(fileobj) -> state      ; default json
        self.log = log or (lambda *a, **k: None)
        self.stop_requested = False
        self.last_save_t = time.monotonic()
        self.saves = 0
        self._state_fn = None
        self._round_fn = None
        os.makedirs(self.folder, exist_ok=True)

    # ---------- paths ----------
    @property
    def ckpt_path(self) -> str:
        return os.path.join(self.folder, self.name + ".ckpt")

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.folder, _MANIFEST)

    def _rot_path(self, i: int) -> str:
        return os.path.join(self.folder, "%s.%d.ckpt" % (self.name, i))

    # ---------- serialize ----------
    def _dump(self, state, rnd: int) -> bytes:
        if self.writer is not None:
            import io
            buf = io.BytesIO()
            self.writer({"state": state, "round": int(rnd)}, buf)
            return buf.getvalue()
        return json.dumps({"state": state, "round": int(rnd)}, ensure_ascii=False).encode("utf-8")

    def _parse(self, data: bytes):
        if self.reader is not None:
            import io
            obj = self.reader(io.BytesIO(data))
        else:
            obj = json.loads(data.decode("utf-8"))
        return obj["state"], int(obj["round"])

    # ---------- save ----------
    def save(self, state, rnd: int, why: str = "scheduled") -> dict:
        """Atomic save: rotate old copies, write tmp, fsync, rename, write the manifest. Returns the manifest dict."""
        data = self._dump(state, rnd)
        # rotate: name.ckpt -> name.1.ckpt -> name.2.ckpt ... (keep-1 old copies survive)
        for i in range(self.keep - 1, 0, -1):
            src = self.ckpt_path if i == 1 else self._rot_path(i - 1)
            if os.path.exists(src):
                os.replace(src, self._rot_path(i))
        _atomic_write_bytes(self.ckpt_path, data)
        man = {
            "lib": "almasave " + __version__, "name": self.name, "round": int(rnd),
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(), "pid": os.getpid(),
            "file": os.path.basename(self.ckpt_path), "why": why, "saves": self.saves + 1,
        }
        _atomic_write_bytes(self.manifest_path, json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"))
        self.saves += 1
        self.last_save_t = time.monotonic()
        self.log("[almasave] saved %s round=%d bytes=%d why=%s" % (self.name, rnd, len(data), why))
        return man

    def tick(self, state, rnd: int) -> bool:
        """Call every round; saves only when every_s has passed. Returns True if it saved."""
        if time.monotonic() - self.last_save_t >= self.every_s:
            self.save(state, rnd, "scheduled")
            return True
        return False

    # ---------- load ----------
    def load(self):
        """(state, round) from the newest checkpoint that verifies; None if there is nothing to resume from."""
        candidates = [self.ckpt_path] + [self._rot_path(i) for i in range(1, self.keep)]
        man = None
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                man = json.load(f)
        except (OSError, ValueError):
            man = None
        for i, p in enumerate(candidates):
            if not os.path.exists(p):
                continue
            try:
                if i == 0 and man and man.get("sha256") and _sha256(p) != man["sha256"]:
                    self.log("[almasave] %s: sha256 mismatch with manifest, trying the older copy" % os.path.basename(p))
                    continue
                with open(p, "rb") as f:
                    state, rnd = self._parse(f.read())
                self.log("[almasave] resumed %s from %s round=%d" % (self.name, os.path.basename(p), rnd))
                return state, rnd
            except Exception as e:  # corrupt copy: try the next rotation
                self.log("[almasave] %s unreadable (%s), trying the older copy" % (os.path.basename(p), e))
        return None

    def manifest(self) -> dict | None:
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    # ---------- signals ----------
    def install_signals(self, state_fn, round_fn, signals=(signal.SIGTERM, signal.SIGINT)) -> None:
        """On SIGTERM/SIGINT: save once more (the learner's state_fn()/round_fn() at that instant), then set
        stop_requested so the loop exits by itself. A second signal exits at once."""
        self._state_fn, self._round_fn = state_fn, round_fn

        def _h(signum, frame):
            if self.stop_requested:
                os._exit(0)
            self.stop_requested = True
            try:
                self.save(self._state_fn(), self._round_fn(), "signal-%d" % signum)
            except Exception as e:
                self.log("[almasave] save on signal failed: %s" % e)

        for s in signals:
            try:
                signal.signal(s, _h)
            except (ValueError, OSError):
                pass  # not the main thread / unsupported on this OS


# =====================================================================================================================
# EXPERIENCE LEDGER WRITER (schema: lane david-portability, D:/CLAUDE/david-portability/ledger_v1.md, "ledger-1").
# Iddo 31.10 19:26: weights never cross an architecture change; the creature's LIFE does. One JSONL line per STEP
# (what it heard, what it did, what the world answered, joules, time), append-only, one os.write per line on O_APPEND
# (< 4 KiB => atomic on ext4), fsync every 10 s and on close/SIGTERM. File: <creature_dir>/<YYYY-MM-DD>.jsonl.
# A new brain replays it (ledger.py replay, lane PORTABILITY) before it joins the world.
# =====================================================================================================================
LEDGER_V = "ledger-1"
LEDGER_MAX_LINE = 4096


def ledger_open(creature_dir: str, creature: str, kind: str, born: str, alma: str, arch: str,
                box: str | None = None, arch_sha: str | None = None, fsync_every_s: float = 10.0, log=print):
    """Open (or resume) the creature's ledger for today. Returns a Ledger handle: .step(**row), .event(ev, **kw), .close()."""
    return Ledger(creature_dir, creature, kind, born, alma, arch, box=box, arch_sha=arch_sha,
                  fsync_every_s=fsync_every_s, log=log)


class Ledger:
    def __init__(self, creature_dir, creature, kind, born, alma, arch, box=None, arch_sha=None,
                 fsync_every_s=10.0, log=print):
        self.dir = os.path.expanduser(creature_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.creature, self.kind, self.born, self.alma, self.arch = creature, kind, born, alma, arch
        self.box = box or socket.gethostname()
        self.arch_sha = arch_sha or "?"
        self.fsync_every_s = float(fsync_every_s)
        self.log = log or (lambda *a, **k: None)
        self.fd = None
        self.day = None
        self.seq = 0
        self.last_t = 0.0
        self.last_fsync = time.monotonic()
        self.lines = 0
        self._open_day(time.strftime("%Y-%m-%d"), first=True)

    # ---------- file handling ----------
    def path(self, day=None):
        return os.path.join(self.dir, "%s.jsonl" % (day or self.day))

    def _tail_seq(self, path):
        """seq of the last intact line of an existing day file (so a resume continues the counter)."""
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
                continue  # damaged tail line: skipped (the reader reports it)
        return 0

    def _open_day(self, day, first=False):
        if self.fd is not None:
            self._write_event("close", note="day rollover")
            self._fsync()
            os.close(self.fd)
            self.fd = None
        self.day = day
        p = self.path(day)
        existed = os.path.exists(p)
        self.fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        self.seq = self._tail_seq(p) if existed else 0
        self._write_event("resume" if (existed or not first) else "born",
                          note="seq continues from %d" % self.seq if existed else "new day file")

    def _fsync(self):
        try:
            os.fsync(self.fd)
        except OSError:
            pass
        self.last_fsync = time.monotonic()

    def _write(self, row: dict):
        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line) > LEDGER_MAX_LINE and isinstance(row.get("heard"), dict):
            row["heard"]["feat"] = None   # drop the inline features first; the ref (the food) keeps the sound
            line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line) > LEDGER_MAX_LINE:
            raise ValueError("ledger line %d bytes > %d (no longer an atomic append)" % (len(line), LEDGER_MAX_LINE))
        os.write(self.fd, line)   # ONE write of one line on O_APPEND
        self.lines += 1
        if time.monotonic() - self.last_fsync >= self.fsync_every_s:
            self._fsync()

    def _write_event(self, ev, **kw):
        row = {"v": LEDGER_V, "ev": ev, "t": round(time.time(), 3), "creature": self.creature, "kind": self.kind,
               "box": self.box, "arch": self.arch, "alma": self.alma}
        row.update(kw)
        self._write(row)

    # ---------- the public three ----------
    def event(self, ev: str, **kw):
        """born|resume|save|campfire|pause|rebirth|close - one event line."""
        self._roll_if_new_day()
        self._write_event(ev, **kw)

    def step(self, *, step: int, wall_s: float, heard: dict, did: dict, answered: dict, joules: float,
             watts_box: float, cpu_share: float, grace_day: int, inherited_days: int = 0, teacher=None):
        """One exchange with the world = one line. Validates the ledger_v1 invariants before writing."""
        self._roll_if_new_day()
        if not wall_s > 0:
            raise ValueError("wall_s must be > 0")
        if joules < 0:
            raise ValueError("joules must be >= 0")
        if not isinstance(heard, dict) or (heard.get("ref") is None and heard.get("feat") is None):
            raise ValueError("heard needs ref (where the sound is) or feat (the ear features): a blind line is refused")
        t = round(time.time(), 3)
        if t < self.last_t:
            t = self.last_t          # t non-decreasing even if the clock steps back
        self.last_t = t
        self.seq += 1
        row = {"v": LEDGER_V, "seq": self.seq, "t": t, "wall_s": round(float(wall_s), 4),
               "box": self.box, "creature": self.creature, "kind": self.kind, "born": self.born,
               "grace_day": int(grace_day), "inherited_days": int(inherited_days),
               "alma": self.alma, "arch": self.arch, "arch_sha": self.arch_sha, "step": int(step),
               "heard": heard, "did": did, "answered": answered,
               "joules": round(float(joules), 4), "watts_box": round(float(watts_box), 3),
               "cpu_share": round(float(cpu_share), 4), "teacher": teacher}
        self._write(row)
        return self.seq

    def _roll_if_new_day(self):
        day = time.strftime("%Y-%m-%d")
        if day != self.day:
            self._open_day(day)

    def flush(self):
        if self.fd is not None:
            self._fsync()

    def close(self, note="clean close"):
        if self.fd is None:
            return
        self._write_event("close", note=note)
        self._fsync()
        os.close(self.fd)
        self.fd = None


def _saver_attach_ledger(self, ledger: "Ledger"):
    """Saver.attach_ledger(ledger): the SIGTERM path then also writes a 'save' event, fsyncs and closes the ledger."""
    self._ledger = ledger
    old_save = self.save

    def save_and_note(state, rnd, why="scheduled"):
        man = old_save(state, rnd, why)
        try:
            ledger.event("save", round=int(rnd), why=why, sha256=man["sha256"][:16])
            if why.startswith("signal"):
                ledger.close(note="SIGTERM: saved round %d" % int(rnd))
            else:
                ledger.flush()
        except Exception as e:
            self.log("[almasave] ledger note failed: %s" % e)
        return man
    self.save = save_and_note


Saver.attach_ledger = _saver_attach_ledger


# =====================================================================================================================
# COMPATIBILITY with the nursery's own almasave (eran4 ~/david/almasave.py, lane nursery-kinds, 31.10): the same three
# names, so the nursery can switch to this ONE library with no code change when its owner says so (ONE OF EACH KIND).
#   save(path, arrays, meta)  -> atomic .npz with __meta__ + <name>.manifest.json + <name>.prev.npz kept
#   load(path)                -> (arrays dict, meta dict) or (None, None)
#   Every(seconds)            -> callable, True when the interval has passed
# =====================================================================================================================
def save(path, arrays, meta):
    import numpy as np
    path = os.path.expanduser(str(path))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    d = dict(arrays)
    d["__meta__"] = np.array(json.dumps(meta, ensure_ascii=False))
    tmp = "%s.tmp-%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        np.savez(f, **d)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, path[:-4] + ".prev.npz" if path.endswith(".npz") else path + ".prev")
    os.replace(tmp, path)
    man = {"lib": "almasave " + __version__, "file": os.path.basename(path), "sha256": _sha256(path),
           "bytes": os.path.getsize(path), "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(),
           "round": meta.get("round", meta.get("step", -1)) if isinstance(meta, dict) else -1}
    _atomic_write_bytes((path[:-4] if path.endswith(".npz") else path) + ".manifest.json",
                        json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"))
    return man


def load(path):
    import numpy as np
    path = os.path.expanduser(str(path))
    for p in (path, (path[:-4] + ".prev.npz") if path.endswith(".npz") else path + ".prev"):
        if not os.path.exists(p):
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files if k != "__meta__"}
                meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
            return arrays, meta
        except Exception:
            continue
    return None, None


class Every:
    def __init__(self, seconds):
        self.seconds = float(seconds)
        self.t = time.monotonic()

    def __call__(self):
        if time.monotonic() - self.t >= self.seconds:
            self.t = time.monotonic()
            return True
        return False


if __name__ == "__main__":
    # `python3 almasave.py <folder>` prints the manifest of that folder - the one-line status a human wants.
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    m = Saver(folder, log=lambda *a: None).manifest()
    print(json.dumps(m, ensure_ascii=False) if m else "no MANIFEST.json in %s" % folder)
