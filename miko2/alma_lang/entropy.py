"""ENTROPY -- where the children's randomness actually comes from, and a switch between
REAL HARDWARE ENTROPY and the deterministic twin.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Iddo, 2026-09-19 04:32: "use the DGX hardware for stochasticity and neurons that fire
randomly". What was built on that order was a SEEDED PRNG -- torch.Generator().manual_seed(s),
np.random.default_rng(s), random.Random(613). Good science (replay, bit-identical resume), but
the randomness is a pseudo-random stream from an integer, not the hardware. Iddo, 2026-09-21
(RAMCHAT task-20260921-101816): he meant the hardware. This organ is that -- WITHOUT taking
the deterministic twin away, because the twin is what makes self-edit replay and
prove_resume-style bit-identity possible at all.

    mode="seeded"    EXACTLY what today's code does. `Entropy(...).numpy(613)` IS
                     `np.random.default_rng(613)`, the same object type, the same stream, no
                     wrapper, no overhead. Replayable, resumable, bit-identical. DEFAULT.
    mode="hardware"  The bits come from the kernel CSPRNG via os.getrandom() -- physical
                     entropy the kernel has collected (interrupt timing, the arch timer,
                     whatever hardware source the platform exposes), not a stream derived
                     from an integer we chose. Optionally from a TrueRNG v3 (or any
                     /dev/hwrng-like character device) read in a background thread.
                     A hardware life is NOT replayable. See REPLAY below.

Honesty about what "hardware" means here (read this before quoting the organ):
  * MEASURED ON THE BOXES 2026-09-21 (reviewer, read-only ssh eran3 + eran4): the GB10 Grace
    CPUs DO NOT advertise RNDR. /proc/cpuinfo Features ends "... ecv afp wfxt" with no `rng`
    flag on either box, so `_arm_rndr()` returns False there. An earlier draft of this
    docstring said the kernel pool is "seeded and reseeded from the CPU's own RNDR
    instruction" on these boxes. It is not. Do NOT quote RNDR for this fleet.
  * What is true: os.getrandom() is the kernel CSPRNG, keyed from the entropy sources the
    kernel actually has. That is real physical entropy and it is not reproducible from a
    seed -- which is the whole of the owner's order. report()["arm_rndr"] keeps the stronger
    claim checkable on any future box that does advertise the feature.
  * MEASURED: /dev/hwrng EXISTS on eran3 and eran4 and is `crw------- root root`, so the
    auto-detect finds it and the feeder cannot open it. That is handled (the feeder dies at
    birth, reports PermissionError once, and costs nothing per draw), but it means
    report()["device_error"] will be non-null on those boxes unless the launch env sets
    ALMA_ENTROPY_DEVICE=none. The bits then all come from the kernel, as designed.
  * We do NOT make a syscall per draw -- that would be ~1 us of kernel time per random number
    and would halve a child's step rate. We pull a BLOCK (1 MiB by default) and RE-KEY the
    bit generator from that block every `rekey_draws` draws. So: hardware entropy decides the
    key, a fast PRNG fills in between keys. Where every single bit must be hardware, use
    `python()` (every draw is pool bytes) or `raw(n)`.
  * The TrueRNG v3 is ~400 KB/s. A 1 MiB blocking read from it takes ~2.6 s, which would
    stall a living child. So it feeds a bounded buffer from a daemon thread and getrandom()
    carries whatever the device could not -- the pattern proved in the Third Eye oracle
    (archive/eran-third-eye/entropy_source.py, 2026-06-22: "never blocks, never raises").

REPLAY / RESUME:
  * seeded  : state() captures every stream; load() restores them; the next draw after a
              resume is the same draw. Self-edit replay and bit-identical resume hold.
  * hardware: there is nothing to restore and the claim is not made. state() returns
              {"mode": "hardware"} and load() is a no-op. The child still resumes at the same
              step with the same weights -- only the future draws differ, as they must.
  A checkpoint written before this organ existed has no entropy field at all: load(None) and
  load({}) are legal and keep what birth gave us (AUTOSAVE law).

DISK: this organ writes NOTHING, ever. It returns report() for the caller's heartbeat.

Switches (a shared organ cannot add argv of its own -- the launch script sets these):
    ALMA_ENTROPY=seeded|hardware   default seeded, i.e. today's behaviour unchanged.
    ALMA_ENTROPY_BLOCK=<bytes>     getrandom block size, default 1048576 (1 MiB).
    ALMA_ENTROPY_REKEY=<draws>     draws between re-keys in hardware mode, default 4096.
    ALMA_ENTROPY_DEVICE=<path>     TrueRNG v3 / hwrng char device; "none" disables the
                                   auto-detect of /dev/TrueRNG and /dev/hwrng.
    ALMA_ENTROPY_HEALTH=0          skip the start-up health check.

Canonical file: D:/CLAUDE/yigal/alma-lang/alma_lang/entropy.py (Yigal). Eran-zero carries a
byte-identical copy (eran-zero/entropy.py) until the two children share one code tree.
numpy + stdlib only; torch is imported lazily and only by torch_stream().
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import sys
import threading
import time
import weakref

import numpy as np

SEEDED, HARDWARE = "seeded", "hardware"
_DEVICE_CANDIDATES = ("/dev/TrueRNG", "/dev/hwrng")
_DEV_CHUNK = 4096                      # one read from the TrueRNG; ~10 ms at 400 KB/s
_DEV_BUF_MAX = 1 << 18                 # 256 KiB: enough to matter, small enough to stay warm

_WARNED: set = set()


def _warn_once(key: str, msg: str) -> None:
    """A silent no-op is worse than a noisy one. Once per process per kind, on stderr -- this
    organ never writes to disk, and a living child must never be stopped by a warning."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    try:
        print("[entropy] %s" % msg, file=sys.stderr, flush=True)
    except Exception:                                     # a closed stderr is not fatal
        pass


def _env_int(name: str, default: int) -> int:
    """A bad value in the environment must never kill a living child."""
    try:
        return max(1, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- the raw source
def _kernel_bytes(n: int) -> bytes:
    """n bytes from the kernel CSPRNG. os.getrandom() where it exists (Linux, i.e. every DGX
    box), os.urandom() otherwise (the PC -- same kernel pool on Windows, different door).
    getrandom() may return short; loop until we have all of it."""
    if not hasattr(os, "getrandom"):
        return os.urandom(n)
    out = bytearray()
    while len(out) < n:
        try:
            out.extend(os.getrandom(n - len(out)))
        except OSError:                                   # interrupted / not available here
            return bytes(out) + os.urandom(n - len(out))
    return bytes(out)


class _DeviceFeeder:
    """A TrueRNG v3 (or any streaming char device) read into a bounded buffer by a daemon
    thread. NEVER blocks the caller and NEVER raises at it: if the device stalls or dies, the
    buffer simply runs dry and the kernel carries every draw. `error` records why."""

    def __init__(self, path: str, buf_max: int = _DEV_BUF_MAX):
        self.path, self.buf_max = path, buf_max
        self.error: str | None = None
        self.bytes_read = 0
        self._buf, self._off = bytearray(), 0
        self._lock = threading.Lock()
        self._f = None
        self._t = None
        # Open HERE, not in the thread. MEASURED 2026-09-21: /dev/hwrng on eran3/eran4 is
        # crw------- root root, so the auto-detect finds a device we cannot read. Failing at
        # birth means the Pool learns it is dead immediately and stops asking once per draw.
        try:
            self._f = open(self.path, "rb", buffering=0)
        except Exception as e:                            # missing, busy, no permission, ...
            self.error = "%s: %s" % (type(e).__name__, e)
            return
        self._t = threading.Thread(target=self._run, name="entropy-device", daemon=True)
        self._t.start()

    @property
    def dead(self) -> bool:
        """Errored AND drained -> the Pool skips it entirely, so a device that will never
        answer costs nothing per draw for the rest of the life."""
        if self.error is None:
            return False
        with self._lock:
            return len(self._buf) - self._off <= 0

    def _run(self) -> None:
        try:
            with self._f as f:
                while True:
                    with self._lock:
                        full = len(self._buf) - self._off >= self.buf_max
                    if full:
                        time.sleep(0.05)
                        continue
                    chunk = f.read(_DEV_CHUNK)
                    if not chunk:
                        self.error = "device returned no bytes"
                        return
                    with self._lock:
                        self._buf.extend(chunk)
                        self.bytes_read += len(chunk)
        except Exception as e:                            # stalled, unplugged, revoked, ...
            self.error = "%s: %s" % (type(e).__name__, e)

    def take(self, n: int) -> bytes:
        """Up to n device bytes -- possibly fewer, possibly none. The caller tops up."""
        with self._lock:
            have = len(self._buf) - self._off
            k = min(n, have)
            if k <= 0:
                return b""
            out = bytes(self._buf[self._off:self._off + k])
            self._off += k
            if self._off > len(self._buf) // 2:           # compact instead of del[:k] each time
                del self._buf[:self._off]
                self._off = 0
            return out


class Pool:
    """A block of hardware entropy, handed out in slices and refilled in bulk. One syscall per
    `block` bytes, never one per draw."""

    def __init__(self, block: int = 1 << 20, device: str | None = None):
        self.block = max(4096, int(block))
        self.bytes_drawn = 0
        self.refills = 0
        self.device_bytes = 0
        self.device = None
        if device and device.lower() != "none":
            self.device = _DeviceFeeder(device)
        self._buf, self._off = b"", 0

    def take(self, n: int) -> bytes:
        """Exactly n bytes: the device's first (when it has any), the kernel's for the rest.

        NOT thread-safe by design: the children run single-threaded (THREADS=1). Two threads
        drawing from one Pool would interleave `_off`; give each thread its own Entropy."""
        if n <= 0:
            return b""
        out = bytearray()
        if self.device is not None and not self.device.dead:
            d = self.device.take(n)
            self.device_bytes += len(d)
            out.extend(d)
        while len(out) < n:
            want = n - len(out)
            if len(self._buf) - self._off < want:
                self._buf, self._off = _kernel_bytes(max(self.block, want)), 0
                self.refills += 1
            out.extend(self._buf[self._off:self._off + want])
            self._off += want
        self.bytes_drawn += n
        return bytes(out)

    def seed_int(self, nbytes: int = 32) -> int:
        return int.from_bytes(self.take(nbytes), "big")

    def report(self) -> dict:
        r = dict(block=self.block, bytes_drawn=self.bytes_drawn, refills=self.refills,
                 device=None, device_bytes=self.device_bytes, device_error=None)
        if self.device is not None:
            r["device"] = self.device.path
            r["device_error"] = self.device.error
        return r


# --------------------------------------------------------------------------- numpy, hardware
_DRAWS = frozenset("""
random integers bytes choice permutation permuted shuffle uniform normal standard_normal
exponential standard_exponential gamma standard_gamma beta binomial chisquare dirichlet f
geometric gumbel hypergeometric laplace logistic lognormal logseries multinomial
multivariate_hypergeometric multivariate_normal negative_binomial noncentral_chisquare
noncentral_f pareto poisson power rayleigh standard_cauchy standard_t triangular vonmises
wald weibull zipf spawn
""".split())


class HardwareGenerator:
    """Duck-types np.random.Generator (the children only ever call it as `self.rng.<draw>(...)`
    -- verified by grep across kita_v2.py, population.py, eran_zero.py, yigal_mouth.py), and
    re-keys its bit generator from hardware entropy every `rekey_draws` draws.

    NOT an np.random.Generator subclass. `isinstance(rng, np.random.Generator)` is False and
    `np.random.default_rng(proxy)` raises TypeError -- verified, and verified that no call
    site in the four consumer files does either. A wiring owner who adds one must pass
    `proxy._g` (or keep that call site seeded, which is where a derived stream belongs).

    Draws are counted at ATTRIBUTE LOOKUP, not per random number: a caller that binds
    `r = rng.random` once and then calls r() a million times counts as one. No call site in
    the two children does that. The cost of the count is one set lookup + one getattr per
    draw expression -- measured on the PC, see the module docstring of test_entropy.py."""

    def __init__(self, pool: Pool, rekey_draws: int = 4096, on_rekey=None):
        self._pool = pool
        self._rekey_draws = max(1, int(rekey_draws))
        self._on_rekey = on_rekey        # a counter the organ owns; it holds no ref back to us
        self._draws = 0
        self.rekeys = 0
        self._g = np.random.Generator(np.random.SFC64(np.random.SeedSequence(pool.seed_int())))
        self._count_rekey()

    def _count_rekey(self) -> None:
        self.rekeys += 1
        if self._on_rekey is not None:
            self._on_rekey()

    def rekey(self) -> None:
        """New key, same object: callers holding this proxy (or its bit_generator) keep it."""
        fresh = np.random.SFC64(np.random.SeedSequence(self._pool.seed_int()))
        self._g.bit_generator.state = fresh.state
        self._count_rekey()
        self._draws = 0

    def __getattr__(self, name):
        if name.startswith("_"):            # before __init__ finished, or a dunder probe:
            raise AttributeError(name)      # never recurse through self._g
        if name in _DRAWS:
            self._draws += 1
            if self._draws >= self._rekey_draws:
                self.rekey()
        return getattr(self._g, name)

    def __repr__(self) -> str:
        return "<HardwareGenerator rekeys=%d draws_since=%d>" % (self.rekeys, self._draws)


class HardwareRandom(random.Random):
    """random.Random-compatible, but EVERY BIT comes from the pool -- no PRNG in between, and
    still no syscall per draw. random(), getrandbits() and therefore randrange / choice /
    sample / shuffle / uniform all ride on this. seed() is a no-op (there is no seed);
    getstate()/setstate() do not raise (a caller that checkpoints must not crash) but they
    restore nothing, which is the truth about a hardware life."""

    def __init__(self, pool: Pool):
        self._pool = pool                       # set BEFORE super(), which calls self.seed()
        super().__init__()

    def random(self) -> float:
        return (int.from_bytes(self._pool.take(7), "big") >> 3) * 2.0 ** -53

    def getrandbits(self, k: int) -> int:
        if k < 0:
            raise ValueError("number of bits must be non-negative")
        if k == 0:
            return 0
        nb = (k + 7) // 8
        return int.from_bytes(self._pool.take(nb), "big") >> (nb * 8 - k)

    def seed(self, *a, **kw) -> None:
        return None

    def getstate(self):
        return ("alma-entropy-hardware",)

    def setstate(self, state) -> None:
        return None


class TorchStream:
    """A REAL torch.Generator (so it can be passed as `generator=`), plus the re-keying the
    proxy trick cannot do for torch -- torch's C++ API will not accept a Python proxy.

    The caller ticks it: `stream.tick()` once per beat (or per draw expression). In seeded
    mode tick() is an integer increment that returns False and NEVER touches the generator,
    so the seeded stream stays bit-identical to today's. In hardware mode it re-seeds the
    generator from the pool every `rekey_draws` ticks.

    `uniform()` / `randn()` are the other road the owner allowed: tensors filled from the
    numpy hardware stream instead of torch's own PRNG. Slower (a host copy per call), so they
    are offered, not imposed -- see report()["torch_sampler_note"]."""

    def __init__(self, gen, pool: Pool | None = None, rekey_draws: int = 4096,
                 np_gen=None, seed: int | None = None, on_rekey=None):
        self.gen = gen
        self._pool = pool
        self._rekey_draws = max(1, int(rekey_draws))
        self._np = np_gen
        self._on_rekey = on_rekey
        self.seed = seed
        self.ticks = 0
        self.rekeys = 0
        self._since = 0

    @property
    def hardware(self) -> bool:
        return self._pool is not None

    def tick(self, n: int = 1) -> bool:
        """-> True iff this tick re-keyed. Cheap enough to call in a hot loop."""
        self.ticks += n
        if self._pool is None:
            return False
        self._since += n
        if self._since >= self._rekey_draws:
            self.rekey()
            return True
        return False

    def rekey(self) -> None:
        if self._pool is None:
            return
        self.gen.manual_seed(int.from_bytes(self._pool.take(8), "big") % (2 ** 63))
        self.rekeys += 1
        if self._on_rekey is not None:
            self._on_rekey()
        self._since = 0

    def uniform(self, shape, device=None, dtype=None):
        """A uniform [0,1) tensor drawn from the numpy stream (hardware-keyed in hardware
        mode), not from torch's PRNG."""
        import torch
        a = self._np.random(shape, dtype=np.float32) if self._np is not None else None
        if a is None:
            return torch.rand(shape, generator=self.gen, device=device or self.gen.device)
        return torch.from_numpy(a).to(device or self.gen.device, dtype or torch.float32)

    def randn(self, shape, device=None, dtype=None):
        import torch
        if self._np is None:
            return torch.randn(shape, generator=self.gen, device=device or self.gen.device)
        a = self._np.standard_normal(shape, dtype=np.float32)
        return torch.from_numpy(a).to(device or self.gen.device, dtype or torch.float32)

    def state(self) -> dict:
        """Seeded: the torch state, so resume is exact. Hardware: nothing to restore."""
        if self._pool is not None:
            return dict(mode=HARDWARE, ticks=int(self.ticks), rekeys=int(self.rekeys))
        return dict(mode=SEEDED, ticks=int(self.ticks), seed=self.seed,
                    gen_state=self.gen.get_state().cpu())

    def load(self, st: dict | None) -> None:
        """Tolerant: a checkpoint written before this organ existed has no entropy at all."""
        if not st:
            return
        self.ticks = int(st.get("ticks", self.ticks))
        if self._pool is None and st.get("gen_state") is not None:
            import torch
            self.gen.set_state(torch.as_tensor(st["gen_state"]).cpu())


# --------------------------------------------------------------------------- health check
def monobit(buf: bytes) -> dict:
    """Frequency (monobit) test: are ones and zeros balanced? NIST SP 800-22 s2.1."""
    bits = np.unpackbits(np.frombuffer(buf, np.uint8))
    n = int(bits.size)
    if n == 0:                                # a health helper must never raise at a caller
        return dict(bits=0, ones=0, ones_frac=None, z=None, p=None)
    ones = int(bits.sum())
    s = (2 * ones - n) / math.sqrt(n)
    return dict(bits=n, ones=ones, ones_frac=round(ones / n, 6), z=round(s, 4),
                p=round(math.erfc(abs(s) / math.sqrt(2.0)), 6))


def byte_chi_square(buf: bytes) -> dict:
    """Are all 256 byte values equally likely? chi-square, 255 dof. The p-value uses the
    Wilson-Hilferty cube-root normal approximation -- stdlib only, no scipy; good to ~1e-3
    at this dof, which is far beyond what a health LOG needs."""
    counts = np.bincount(np.frombuffer(buf, np.uint8), minlength=256).astype(np.float64)
    if counts.sum() <= 0:
        return dict(chi2=None, dof=255, z=None, p=None)
    e = counts.sum() / 256.0
    chi2 = float(((counts - e) ** 2 / e).sum())
    dof = 255.0
    z = ((chi2 / dof) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * dof))) / math.sqrt(2.0 / (9.0 * dof))
    return dict(chi2=round(chi2, 2), dof=int(dof), z=round(z, 4),
                p=round(0.5 * math.erfc(z / math.sqrt(2.0)), 6))


def health(buf: bytes) -> dict:
    """Monobit + byte chi-square on whatever bytes you hand it. NOT A GATE: nothing in this
    module ever refuses to run on the result. It is logged so a dead RNG would be visible."""
    t0 = time.perf_counter()
    out = dict(n_bytes=len(buf), monobit=monobit(buf), bytes=byte_chi_square(buf))
    out["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return out


# --------------------------------------------------------------------------- the organ
_ARM_RNDR: list = []                     # cached: report() is called every heartbeat


def _arm_rndr() -> bool | None:
    """Does this CPU advertise the ARMv8.5 RNDR instruction? None where we cannot tell
    (Windows). MEASURED 2026-09-21: False on eran3 and eran4 -- the GB10 Grace CPUs do not
    advertise it. Kept so the stronger claim stays checkable on any future box.

    Read ONCE per process: a CPU does not grow instructions, and report() runs on every
    heartbeat -- re-opening /proc/cpuinfo thousands of times a day buys nothing."""
    if _ARM_RNDR:
        return _ARM_RNDR[0]
    val = None
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.startswith("Features"):
                    val = "rng" in ln.split(":", 1)[1].split()
                    break
    except OSError:
        val = None
    _ARM_RNDR.append(val)
    return val


def _autodetect_device() -> str | None:
    for p in _DEVICE_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


class Entropy:
    """The organ. One per process; hand it to whoever needs randomness.

        ent = Entropy.from_env()              # or Entropy(mode="hardware")
        rng = ent.numpy(seed)                 # was np.random.default_rng(seed)
        rnd = ent.python(seed)                # was random.Random(seed)
        ts  = ent.torch_stream(seed, device)  # ts.gen was torch.Generator(...).manual_seed(s)

    In mode="seeded" every one of those returns the SAME object today's code builds, from the
    same integer -- no proxy, no wrapper, no cost, bit-identical. The `seed` argument is the
    full integer the call site uses today (seed + 7, body_seed + 51, ...), so a replacement is
    one line and cannot drift."""

    def __init__(self, mode: str = SEEDED, block: int | None = None,
                 rekey_draws: int | None = None, device: str | None = None,
                 health_check: bool | None = None, name: str = ""):
        self.mode = HARDWARE if str(mode).lower().startswith("hard") else SEEDED
        self.name = name
        self.block = _env_int("ALMA_ENTROPY_BLOCK", 1 << 20) if block is None else int(block)
        self.rekey_draws = (_env_int("ALMA_ENTROPY_REKEY", 4096)
                            if rekey_draws is None else int(rekey_draws))
        if device is None:
            device = os.environ.get("ALMA_ENTROPY_DEVICE") or _autodetect_device()
        self.device_path = device if (device and device.lower() != "none") else None
        self.pool = Pool(self.block, self.device_path) if self.mode == HARDWARE else None
        self.handed = {"numpy": 0, "python": 0, "torch": 0}
        # Counters, not a list of proxies: a caller that builds a generator per step would
        # otherwise leak one object per step forever, and report() would grow O(n).
        self._rekeys = {"numpy": 0, "torch": 0}
        # Torch streams ARE kept (state()/load() need them) -- but weakly, so a Population
        # that is thrown away on resume does not pin its stream for the rest of the life.
        self._torch: list = []                            # list[weakref.ref[TorchStream]]
        self._torch_n = 0                                 # monotonic: survives a dead weakref
        self._torch_pending: list = []                    # states loaded before the stream existed
        if health_check is None:
            health_check = os.environ.get("ALMA_ENTROPY_HEALTH", "1") != "0"
        self.health = self._health_once(1 << 20) if health_check else None

    # ---------------------------------------------------------------- construction helpers
    @classmethod
    def from_env(cls, default_mode: str = SEEDED, **kw) -> "Entropy":
        return cls(mode=os.environ.get("ALMA_ENTROPY", default_mode), **kw)

    def _health_once(self, n: int) -> dict:
        """1 MiB through monobit + byte chi-square, once, at birth.

        In SEEDED mode this must not touch a single stream the children use, or resume stops
        being bit-identical -- so it draws from its own throwaway generator and says so."""
        if self.mode == HARDWARE:
            buf = self.pool.take(n)
            src = self.source
        else:
            buf = np.random.default_rng(0xA1A_0E17).bytes(n)      # its own stream, on purpose
            src = "seeded:throwaway (the children's streams are NOT touched)"
        out = health(buf)
        out["source"] = src
        return out

    # ---------------------------------------------------------------- the three doors
    def _live_torch(self) -> list:
        """The streams still in use, oldest first; dead weakrefs pruned as we go."""
        out, keep = [], []
        for ref in self._torch:
            ts = ref()
            if ts is not None:
                out.append(ts)
                keep.append(ref)
        self._torch = keep
        return out

    def numpy(self, seed: int = 0, _count: bool = True):
        """np.random.Generator (seeded: the real thing, same stream as today)."""
        if _count:
            self.handed["numpy"] += 1
        if self.mode == SEEDED:
            return np.random.default_rng(seed)

        def bump():
            self._rekeys["numpy"] += 1
        return HardwareGenerator(self.pool, self.rekey_draws, on_rekey=bump)

    def python(self, seed: int = 0) -> random.Random:
        """random.Random (seeded: the real thing; hardware: every bit from the pool)."""
        self.handed["python"] += 1
        if self.mode == SEEDED:
            return random.Random(seed)
        return HardwareRandom(self.pool)

    def torch_stream(self, seed: int = 0, device=None, rekey_draws: int | None = None
                     ) -> TorchStream:
        """A real torch.Generator plus its re-keying. Pass `stream.gen` wherever today's code
        passes `self.gen`, and call `stream.tick()` where draws happen.

        KEEP THE STREAM, not only `.gen`: the organ holds it weakly (so a Population thrown
        away on resume does not pin it for the life), and a stream nobody keeps is collected
        and drops out of state()."""
        import torch
        self.handed["torch"] += 1
        dev = torch.device(device) if device is not None else torch.device("cpu")
        gen = torch.Generator(device=dev)
        n = self.rekey_draws if rekey_draws is None else int(rekey_draws)

        def bump():
            self._rekeys["torch"] += 1
        if self.mode == SEEDED:
            gen.manual_seed(int(seed))                   # bit-identical to today
            ts = TorchStream(gen, None, n, None, seed=int(seed), on_rekey=bump)
        else:
            gen.manual_seed(int.from_bytes(self.pool.take(8), "big") % (2 ** 63))
            # _count=False: a numpy generator the CALLER never asked for must not show up in
            # handed["numpy"], or the heartbeat miscounts who is drawing.
            ts = TorchStream(gen, self.pool, n, self.numpy(seed, _count=False), seed=None,
                             on_rekey=bump)
            ts.rekeys = 1
            bump()
        idx = self._torch_n
        self._torch_n += 1
        self._torch.append(weakref.ref(ts))
        if idx < len(self._torch_pending):               # load() ran BEFORE this stream existed
            ts.load(self._torch_pending[idx])
        return ts

    def raw(self, n: int) -> bytes:
        """n bytes straight from the source. In seeded mode this is a seeded stream, so it is
        reproducible -- and it is a DIFFERENT stream from anything numpy()/python() handed
        out, so calling it cannot disturb a child."""
        if self.mode == HARDWARE:
            return self.pool.take(n)
        if not hasattr(self, "_raw_gen"):
            self._raw_gen = np.random.default_rng(0xA1A_4157)
        return self._raw_gen.bytes(n)

    # ---------------------------------------------------------------- telemetry
    @property
    def source(self) -> str:
        if self.mode == SEEDED:
            return "seeded PRNG (PCG64 / MT19937 / torch Philox-CPU) -- deterministic twin"
        if self.device_path and self.pool.device and not self.pool.device.error:
            return "device %s + kernel getrandom" % self.device_path
        return "kernel getrandom" if hasattr(os, "getrandom") else "os.urandom"

    def report(self) -> dict:
        """One small dict for the heartbeat. No disk, no side effects, safe to call often."""
        r = dict(mode=self.mode, source=self.source, name=self.name,
                 rekey_draws=self.rekey_draws, handed=dict(self.handed),
                 arm_rndr=_arm_rndr(), getrandom=hasattr(os, "getrandom"),
                 replayable=(self.mode == SEEDED))
        if self.pool is not None:
            r.update(self.pool.report())
            r["rekeys_numpy"] = self._rekeys["numpy"]
            r["rekeys_torch"] = self._rekeys["torch"]
        if self.health is not None:
            r["health"] = self.health
        if self.mode == HARDWARE:
            r["torch_sampler_note"] = ("torch generators are re-keyed on tick(); "
                                       "TorchStream.uniform/randn draw from numpy instead")
        return r

    # ---------------------------------------------------------------- persistence
    def state(self) -> dict:
        """What must be restored for the next draw after a resume to be the same draw.

        Hardware mode has nothing of the kind and does not pretend: the child resumes at the
        same step with the same weights, and its future is new. Callers keep their OWN
        generator states as they already do (`rng.bit_generator.state`); this is the organ's
        own bookkeeping, and every field has a default on load."""
        st = dict(mode=self.mode, handed=dict(self.handed))
        if self.mode == SEEDED:
            st["torch"] = [t.state() for t in self._live_torch()]
        else:
            st["rekeys_numpy"] = self._rekeys["numpy"]
            st["rekeys_torch"] = self._rekeys["torch"]
            st["bytes_drawn"] = self.pool.bytes_drawn
        return st

    def load(self, st: dict | None) -> None:
        """A checkpoint from before this organ existed has no entropy field: load(None) and
        load({}) are legal and change nothing (AUTOSAVE law -- the children must always
        resume). A seeded checkpoint loaded into a hardware run restores nothing and says so
        in the report; that is not an error, it is the mode's meaning."""
        if not st:
            return
        if st.get("handed"):
            self.handed.update({k: int(v) for k, v in st["handed"].items()
                                if k in self.handed})
        if self.mode == SEEDED:
            # Streams that already exist are restored now; the rest are REMEMBERED, because a
            # caller that loads its checkpoint before building its Population would otherwise
            # lose the torch state to a silent zip() of an empty list.
            self._torch_pending = list(st.get("torch") or [])
            for ts, sub in zip(self._live_torch(), self._torch_pending):
                ts.load(sub)


def from_env(default_mode: str = SEEDED, **kw) -> Entropy:
    """Module-level convenience so a call site reads `entropy.from_env()`."""
    return Entropy.from_env(default_mode, **kw)


def seed_from_tag(tag: str) -> int:
    """A BODY seed keyed by a string tag (spec 12.4): the first 8 bytes of sha256(tag utf-8),
    little-endian, as an unsigned int < 2**64. Deterministic, needs no rng state, and has
    NOTHING to do with the hardware pool -- a body drawn from this is the same body at every
    birth and every resume, under ALMA_ENTROPY=seeded or hardware alike.

    IDENTICAL by construction to the seed alma_lang/gist_memory.py projection() has always
    used (`int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")`), so a
    tag gives the same number in both places; test_synapse3.py asserts the equality."""
    return int.from_bytes(hashlib.sha256(str(tag).encode("utf-8")).digest()[:8], "little")


# ------------------------------------------------- restoring a checkpoint ACROSS a mode switch
def _jsonable(x):
    """numpy -> plain python, recursively. Nothing else is touched."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_bitgen_state(rng) -> dict | None:
    """JSON-SAFE drop-in for `rng.bit_generator.state` on the SAVE side. -> None if there is
    nothing to save.

    WHY THIS EXISTS, and it is not hypothetical. A PCG64 state is all Python ints, so
    `json.dumps()` swallows it -- which is why eran_zero.py can pack `rng_r/rng_d/rng_c` into
    its npz `meta` blob today (eran_zero.py:429-432). An SFC64 state -- what hardware mode
    runs -- carries a uint64 ndarray, and json.dumps RAISES
    `TypeError: Object of type ndarray is not JSON serializable`. So the FIRST checkpoint
    after a mode switch would kill Eran-zero at SAVE time, before resume was ever reached.
    Verified 2026-09-21 on this machine: json.dumps(PCG64 state) ok, json.dumps(SFC64 state)
    raises, and the list form assigns back cleanly and reproduces the same next draw.

    Use this wherever a bit-generator state is written into JSON. Pickle (kita_v2's
    state.ckpt) does not need it -- but it costs nothing there either."""
    try:
        return _jsonable(rng.bit_generator.state)
    except AttributeError:
        return None


def restore_bitgen_state(rng, state) -> bool:
    """Drop-in for `self.rng.bit_generator.state = st["rng"]`. -> True iff it was restored.

    WHY THIS EXISTS. The seeded children run PCG64 (np.random.default_rng); hardware mode runs
    SFC64. numpy RAISES ValueError when a PCG64 state dict is assigned to an SFC64 bit
    generator, so the very first resume after a mode switch would kill the child on a line
    that looks innocent. A state from the other bit generator is not an error here -- it is a
    state that no longer means anything, and hardware mode never promised to restore it. The
    caller can log the False; nothing about the child's weights depends on it."""
    if not state:
        return False
    try:
        want = state.get("bit_generator") if isinstance(state, dict) else None
        have = rng.bit_generator.state.get("bit_generator")
        if want and have and want != have:
            _warn_once("bitgen-family",
                       "checkpoint holds a %s state, this run draws %s -- NOT restored "
                       "(expected after a seeded<->hardware switch)" % (want, have))
            return False
        rng.bit_generator.state = state
        return True
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        _warn_once("bitgen-fail", "bit-generator state NOT restored (%s: %s) -- the run "
                                  "continues from its birth stream" % (type(e).__name__, e))
        return False


def restore_random_state(rnd: random.Random, state) -> bool:
    """The same guard for `random.Random.setstate()` -- the mouth and the Kita world both
    checkpoint one. A HardwareRandom eats any state (and restores nothing); a real
    random.Random would raise on the hardware marker tuple, so it is filtered out here."""
    if not state:
        return False
    try:
        if isinstance(state, (list, tuple)) and state and state[0] == "alma-entropy-hardware":
            _warn_once("randstate-hw", "python RNG state came from a hardware run -- NOT "
                                       "restored (there was never anything to restore)")
            return False
        if isinstance(state, list):                       # a JSON round-trip nests lists
            state = tuple(tuple(x) if isinstance(x, list) else x for x in state)
        rnd.setstate(state)
        return True
    except (AttributeError, IndexError, TypeError, ValueError) as e:
        _warn_once("randstate-fail", "python RNG state NOT restored (%s: %s) -- the run "
                                     "continues from its birth stream" % (type(e).__name__, e))
        return False


# --------------------------------------------------------------------------- the one organ
_PROCESS: "Entropy | None" = None


def get(**kw) -> Entropy:
    """THE organ for this process. ALMA_ENTROPY=hardware|seeded decides where the bits come
    from; every child's call site asks for it here so one process has exactly one source.
    Iddo, 2026-09-21 15:36: bio-pop + hardware RNG in both children, now."""
    global _PROCESS
    if _PROCESS is None:
        _PROCESS = Entropy.from_env(name="process")
    return _PROCESS


# --------------------------------------------------------------------------- CLI
def _main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="ALMA entropy organ -- source report + health.")
    ap.add_argument("--mode", choices=[SEEDED, HARDWARE], default=os.environ.get(
        "ALMA_ENTROPY", SEEDED))
    ap.add_argument("--device", default=None, help="TrueRNG/hwrng path, or 'none'")
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--rekey", type=int, default=None)
    ap.add_argument("--bench", action="store_true", help="measure the hardware-mode overhead")
    a = ap.parse_args(argv)
    ent = Entropy(mode=a.mode, block=a.block, rekey_draws=a.rekey, device=a.device,
                  name="cli")
    rng = ent.numpy(613)
    rng.random(8)                                        # prove the door opens
    print(json.dumps(ent.report(), indent=2, default=str))
    if a.bench:
        base = np.random.default_rng(613)
        for label, g in (("seeded ", base), ("this   ", rng)):
            t0 = time.perf_counter()
            for _ in range(200_000):
                g.random()
            print("%s 200k random() -> %.3f s" % (label, time.perf_counter() - t0))
    return 0


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(_main())
