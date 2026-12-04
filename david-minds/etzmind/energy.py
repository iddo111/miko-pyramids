"""etzmind.energy - joules for a non-neural mind, every number with its source.
Vanilla: CPU-seconds x watts, nvidia-smi power.draw, wall-clock x box watts / Novel: nothing - a meter is a ruler.

- With no sensors at all every joule is "estimated" = CPU seconds of the calling thread x a per-core watt figure.
- When `nvidia-smi` is on PATH, GPU board power is sampled at span start and end (never continuously; samples are
  cached for `gpu_min_interval_s`, the "no nvidia-smi" answer is cached for the life of the Meter) -> "measured".
- A remote LLM box is booked by `remote(backend, seconds)` = seconds x that backend's busy watts, with its source.
A number built from an estimate is reported as estimated, never as measured.
Pure stdlib, Windows and Linux.
"""
import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager

DEFAULT_CPU_W_PER_CORE = 10.0      # estimated: a desktop/server core under load, order of magnitude only
DEFAULT_REMOTE_W = 250.0           # estimated: a remote GPU box with no config given


class Budget:
    """Joules for one task. Same behaviour as david-portability/contract.py Budget: charge() never refuses.
    Difference kept from the SPEC: charge() returns the overdraft (0.0 if none), not the balance."""

    def __init__(self, joules):
        self.cap = float("inf") if joules is None else float(joules)
        self.used = 0.0

    def charge(self, j):
        self.used += max(0.0, float(j or 0.0))
        return max(0.0, self.used - self.cap)

    def left(self):
        return self.cap - self.used


class Span:
    """What one measured stretch cost. Inclusive of nested spans and remote calls booked inside it."""
    __slots__ = ("label", "wall_s", "cpu_s", "measured_j", "estimated_j", "sources", "_t0", "_c0", "_g0",
                 "_kid_cpu", "_kid_gpu", "_rem_m", "_rem_e", "_own_rem_m", "_own_rem_e", "_own_rem_src")

    def __init__(self, label):
        self.label = label
        self.wall_s = self.cpu_s = self.measured_j = self.estimated_j = 0.0
        self.sources = []
        self._kid_cpu = self._kid_gpu = 0.0
        self._rem_m = self._rem_e = 0.0            # inclusive remote joules (own + children's)
        self._own_rem_m = self._own_rem_e = 0.0
        self._own_rem_src = []

    @property
    def joules(self):
        return self.measured_j + self.estimated_j

    @property
    def source(self):
        return _src(self.measured_j, self.estimated_j)

    def as_dict(self):
        return {"label": self.label, "joules": self.joules, "measured_j": self.measured_j,
                "estimated_j": self.estimated_j, "source": self.source, "wall_s": self.wall_s, "cpu_s": self.cpu_s}


def _src(m, e):
    if m > 0 and e > 0:
        return "mixed"
    if m > 0:
        return "measured"
    if e > 0:
        return "estimated"
    return "none"


class Meter:
    def __init__(self, local_watts=None, backends=None):
        """local_watts: {"cpu_w_per_core": float, "source": "measured"|"estimated", "at": "...",
                         optional "gpu": True|False (default True = use nvidia-smi when present),
                         "gpu_idle_w": float (subtracted from each GPU sample, default 0),
                         "gpu_min_interval_s": float (sample cache, default 2.0)}
        backends: {name: {"watts_busy": float, "watts_idle": float, "source": ..., "at": ...}}"""
        lw = dict(local_watts or {})
        if "cpu_w_per_core" in lw and lw["cpu_w_per_core"] is not None:
            self.cpu_w = float(lw["cpu_w_per_core"])
            self.cpu_src = "measured" if lw.get("source") == "measured" else "estimated"
        else:
            self.cpu_w = DEFAULT_CPU_W_PER_CORE
            self.cpu_src = "estimated"
        self.cpu_at = lw.get("at")
        self.gpu_on = bool(lw.get("gpu", True))
        self.gpu_idle_w = float(lw.get("gpu_idle_w", 0.0) or 0.0)
        self.gpu_min_interval_s = float(lw.get("gpu_min_interval_s", 2.0))
        self.backends = dict(backends or {})
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._tl = threading.local()
        self._labels = {}
        self._top_wall = 0.0
        self._gpu_exe = None
        self._gpu_absent = not self.gpu_on
        self._gpu_cache = None                     # (monotonic t, watts or None)
        self.gpu_calls = 0                         # real nvidia-smi invocations (for the cost check)

    # ---------------------------------------------------------------- GPU
    def gpu_watts(self):
        """Sum of nvidia-smi power.draw over all GPUs (W), or None when there is no nvidia-smi / no reading."""
        if self._gpu_absent:
            return None
        now = time.monotonic()
        c = self._gpu_cache
        if c is not None and now - c[0] < self.gpu_min_interval_s:
            return c[1]
        with self._gpu_lock:
            c = self._gpu_cache
            if c is not None and time.monotonic() - c[0] < self.gpu_min_interval_s:
                return c[1]
            if self._gpu_exe is None:
                self._gpu_exe = shutil.which("nvidia-smi") or ""
            if not self._gpu_exe:
                self._gpu_absent = True
                return None
            w = None
            try:
                kw = {}
                if os.name == "nt":
                    kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)   # never a window
                out = subprocess.run([self._gpu_exe, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=3, **kw)
                self.gpu_calls += 1
                vals = []
                for ln in out.stdout.decode("utf-8", "replace").splitlines():
                    try:
                        vals.append(float(ln.strip()))
                    except ValueError:
                        pass                        # "[N/A]" on boards without a power sensor
                w = sum(vals) if vals else None
                if out.returncode != 0 and w is None:
                    self._gpu_absent = True
            except (OSError, subprocess.SubprocessError):
                self._gpu_absent = True
                w = None
            self._gpu_cache = (time.monotonic(), w)
            return w

    # ---------------------------------------------------------------- spans
    def _stack(self):
        st = getattr(self._tl, "stack", None)
        if st is None:
            st = self._tl.stack = []
        return st

    @contextmanager
    def span(self, label):
        """Measures wall seconds and CPU seconds of the calling thread (time.thread_time, so HTTP threads running
        side by side are not counted twice), GPU board power at start/end, and remote calls booked inside."""
        sp = Span(label)
        st = self._stack()
        sp._g0 = self.gpu_watts() if not self._gpu_absent else None
        sp._t0 = time.perf_counter()
        sp._c0 = time.thread_time()
        st.append(sp)
        try:
            yield sp
        finally:
            sp.wall_s = time.perf_counter() - sp._t0
            sp.cpu_s = max(0.0, time.thread_time() - sp._c0)
            g1 = self.gpu_watts() if not self._gpu_absent else None
            st.pop()
            self._close(sp, g1, st[-1] if st else None)

    def _close(self, sp, g1, parent):
        gs = [g for g in (sp._g0, g1) if g is not None]
        gpu_incl = max(0.0, sum(gs) / len(gs) - self.gpu_idle_w) * sp.wall_s if gs else 0.0
        cpu_incl = sp.cpu_s * self.cpu_w
        # inclusive numbers on the span object
        m = sp._rem_m + gpu_incl
        e = sp._rem_e
        if self.cpu_src == "measured":
            m += cpu_incl
        else:
            e += cpu_incl
        sp.measured_j, sp.estimated_j = m, e
        cpu_tag = "cpu:%s(%.1f W/core x thread cpu-s%s)" % (self.cpu_src, self.cpu_w,
                                                            ", at %s" % self.cpu_at if self.cpu_at else "")
        srcs = [cpu_tag]
        if gs:
            srcs.append("gpu:measured(nvidia-smi power.draw, %d samples)" % len(gs))
        srcs += sp._own_rem_src
        sp.sources = srcs
        # exclusive numbers into the label table (so by_label sums to the total)
        ex_cpu = max(0.0, sp.cpu_s - sp._kid_cpu) * self.cpu_w
        ex_gpu = max(0.0, gpu_incl - sp._kid_gpu)
        ex_m = sp._own_rem_m + ex_gpu + (ex_cpu if self.cpu_src == "measured" else 0.0)
        ex_e = sp._own_rem_e + (ex_cpu if self.cpu_src != "measured" else 0.0)
        with self._lock:
            row = self._labels.setdefault(sp.label, {"n": 0, "wall_s": 0.0, "cpu_s": 0.0, "joules": 0.0,
                                                    "measured_j": 0.0, "estimated_j": 0.0, "sources": []})
            row["n"] += 1
            row["wall_s"] += sp.wall_s
            row["cpu_s"] += max(0.0, sp.cpu_s - sp._kid_cpu)
            row["measured_j"] += ex_m
            row["estimated_j"] += ex_e
            row["joules"] = row["measured_j"] + row["estimated_j"]
            for s in srcs:
                s0 = s.split("(")[0] if s.startswith("cpu:") else s
                if s0 not in row["sources"] and len(row["sources"]) < 12:
                    row["sources"].append(s0)
            if parent is None:
                self._top_wall += sp.wall_s
        if parent is not None:
            parent._kid_cpu += sp.cpu_s
            parent._kid_gpu += gpu_incl
            parent._rem_m += sp._rem_m
            parent._rem_e += sp._rem_e

    def remote(self, backend, seconds, tokens_in=0, tokens_out=0):
        """Books one remote call (an LLM box) into the open span of this thread (or its own label if none).
        joules = seconds x watts_busy of that backend. Returns {"joules", "source", ...}."""
        cfg = self.backends.get(backend)
        if cfg and cfg.get("watts_busy") is not None:
            w = float(cfg["watts_busy"])
            measured = cfg.get("source") == "measured"
            tag = "remote:%s:%s(%.0f W busy%s)" % (backend, "measured" if measured else "estimated", w,
                                                   ", at %s" % cfg["at"] if cfg.get("at") else "")
        else:
            w, measured = DEFAULT_REMOTE_W, False
            tag = "remote:%s:estimated(no backend config, default %.0f W)" % (backend, w)
        j = max(0.0, float(seconds)) * w
        st = self._stack()
        if st:
            sp = st[-1]
            if measured:
                sp._rem_m += j
                sp._own_rem_m += j
            else:
                sp._rem_e += j
                sp._own_rem_e += j
            if tag not in sp._own_rem_src:
                sp._own_rem_src.append(tag)
        else:
            with self._lock:
                row = self._labels.setdefault("remote:" + backend, {"n": 0, "wall_s": 0.0, "cpu_s": 0.0,
                                                                   "joules": 0.0, "measured_j": 0.0,
                                                                   "estimated_j": 0.0, "sources": []})
                row["n"] += 1
                row["wall_s"] += float(seconds)
                row["measured_j" if measured else "estimated_j"] += j
                row["joules"] = row["measured_j"] + row["estimated_j"]
                if tag not in row["sources"]:
                    row["sources"].append(tag)
                self._top_wall += float(seconds)
        return {"joules": j, "source": "measured" if measured else "estimated", "tag": tag,
                "seconds": float(seconds), "tokens_in": int(tokens_in), "tokens_out": int(tokens_out)}

    def report(self):
        """{"joules", "by_label": {label: {n, wall_s, cpu_s, joules, measured_j, estimated_j, sources}},
        "measured_j", "estimated_j", "wall_s", "source"}. by_label is exclusive (a parent span does not repeat its
        children), so sum(by_label joules) == joules == measured_j + estimated_j. by_label wall_s is inclusive;
        top-level wall_s is the sum of outermost spans only."""
        with self._lock:
            by = {k: dict(v, sources=list(v["sources"])) for k, v in self._labels.items()}
            wall = self._top_wall
        m = sum(v["measured_j"] for v in by.values())
        e = sum(v["estimated_j"] for v in by.values())
        return {"joules": m + e, "by_label": by, "measured_j": m, "estimated_j": e, "wall_s": wall,
                "source": _src(m, e)}
