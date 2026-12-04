"""CODE NEURONS -- every neuron HOLDS CODE, and XOR is built in from birth.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Iddo, 2026-09-20 23:25: "in ALMA-lang every neuron can hold CODE ... the holobrain may WRITE
DIRECTLY to any neuron it chooses. Every self-edit is logged and snapshotted BEFORE it lands,
always reversible."  Iddo, 2026-09-21 07:44 (LAW): "built-in XOR and internal code in every
neuron, and go. No exams. Life is the test and the run together."

A code neuron = three dendrites (a, b, c: indices into a vector of bits) + a PROGRAM: a tiny
expression over a, b, c in the alphabet  ^ & | ~ ( ) . It fires when its program says so.
    born:     every neuron's program is "a ^ b"  -- XOR, the thing a single perceptron unit
              cannot do (Minsky & Papert 1969), is simply GIVEN, not learned.
    innate:   a protected fraction stays XOR forever (the birthright cannot be edited away).
    life:     the brain rewrites the programs of the neurons it uses LEAST (usefulness = how
              much the rest of the brain listens to them). No exam decides; use decides.
    youth:    a neuron the brain has JUST rewritten is protected for a while -- see `rewrite`.
    safety:   each self-edit is appended + fsynced to selfedits.jsonl BEFORE it lands, with
              the old program and old dendrites, so `undo()` can always walk it back.

Three repairs, 2026-09-21 (measured by 12 agents on the two living children, see
kita/LEARNING-TRUTH-20260921.md):
  * GRACE PERIOD. Rewriting a neuron zeroes everything that listened to it, so it was the
    "least listened to" again at the very next edit and was re-rolled forever: Eran-zero
    re-picked 19.2 of 20 neurons every edit and 56 neurons absorbed 1200 rewrites; Yigal's
    eye repeated 6-10 of 10. Newborns are now immune for a number of EDITS, not steps -- a
    zeroed neuron is still bottom-1% long after 10,000 presses.
  * UNDO NEEDS TO KNOW WHO IT IS. Yigal's ear and eye append to ONE selfedits.jsonl; undo()
    took the last lines whoever wrote them, so the ear applied the EYE's changes to itself
    (0 of 20 restored) and the eye crashed half-applied on an ear line. `who=` filters now.
  * GROWTH INHERITS ITS WIRING. "(old) ^ c" used to re-randomise all three dendrites, so the
    grown program was carried onto unrelated inputs and inherited nothing. The two wrappers
    also OSCILLATE -- "(X ^ c) ^ c" is X again, "~(~(X))" is X again -- while the string grows
    four characters each time; the short form of the same function is written instead.

Switches (a shared organ cannot add argv of its own -- the launch script sets these):
    ALMA_CODE_GRACE=<edits>   grace period, default 25; 0 turns it off (old behaviour).
    ALMA_CODE_INHERIT=0       turn the mutation repair off (old behaviour).
A caller may always override the grace with `rewrite(..., grace=N)`.
ALMA_CODE_GRACE=0 with ALMA_CODE_INHERIT=0 is a TRUE no-op deploy: rewrite() then picks the
same neurons in the same order and writes the same programs as the pre-2026-09-21 organ, down
to the RNG stream (test_codeneuron.py proves it against a copy of that organ). What still
differs with the switches off, deliberately, is only the undo repair and the extra `born` key
in state() -- which the old organ's load() ignores, so a rollback to it also works.

Canonical file: D:/CLAUDE/yigal/alma-lang/alma_lang/codeneuron.py (Yigal). Eran-zero carries a
byte-identical copy (eran-zero/codeneuron.py) until the two children share one code tree.
numpy + stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

try:                                        # Yigal: package tree
    from alma_lang import entropy as _entropy
except ImportError:                         # Eran-zero: flat tree
    import entropy as _entropy

XOR = "a ^ b"
# what the brain may write into a neuron (it may also compose: see _mutate)
GRAMMAR = ["a ^ b", "a & b", "a | b", "~(a & b)", "~(a | b)", "a & ~b", "~(a ^ b)",
           "(a ^ b) ^ c", "(a & b) | c", "(a | b) & c", "(a ^ b) & c", "(a & b) ^ c", "a"]
_SAFE = re.compile(r"^[abc\^&|~() ]{1,64}$")
_FN: dict[str, object] = {}


def _env_int(name: str, default: int) -> int:
    """A bad value in the environment must never kill a living child."""
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


GRACE_EDITS = _env_int("ALMA_CODE_GRACE", 25)                 # newborn immunity, in EDITS
INHERIT_DENDRITES = os.environ.get("ALMA_CODE_INHERIT", "1") != "0"


def _unwrap(src: str, head: str = "") -> str | None:
    """`head` + "(X)" -> "X", but ONLY when the parenthesis after `head` is the one that closes
    at the very end. "~(a) ^ (c)" starts and ends exactly like a negation of the whole and is
    not one, so it comes back None and is left alone: a neuron must never be handed a program
    that means something other than the one that was logged."""
    if not (src.startswith(head + "(") and src.endswith(")")):
        return None
    depth, start = 0, len(head)
    for i, ch in enumerate(src[start:], start):
        depth += (ch == "(") - (ch == ")")
        if depth == 0:
            return src[start + 1:-1] if i == len(src) - 1 else None
    return None


def compile_code(src: str):
    """A neuron's program -> a vectorised function of three bool arrays. Whitelisted alphabet,
    no names but a/b/c, no builtins: a neuron can compute, it cannot reach out of itself."""
    f = _FN.get(src)
    if f is None:
        if not _SAFE.match(src):
            raise ValueError(f"not neuron code: {src!r}")
        f = eval("lambda a, b, c: (" + src + ")", {"__builtins__": {}}, {})
        f(np.zeros(1, bool), np.zeros(1, bool), np.zeros(1, bool))       # must run
        _FN[src] = f
    return f


class CodeLayer:
    def __init__(self, n_in: int, n: int, seed: int = 0, innate_frac: float = 0.25):
        self.n_in, self.n = int(n_in), int(n)
        self.rng = _entropy.get().numpy(seed)
        self.idx = self.rng.integers(0, self.n_in, size=(self.n, 3))
        self.idx[:, 1] = (self.idx[:, 0] + 1 + self.rng.integers(0, self.n_in - 1, self.n)) % self.n_in  # b != a
        self.codes: list[str] = [XOR] * self.n                       # BORN WITH XOR
        self.innate = np.zeros(self.n, bool)
        self.innate[: int(self.n * innate_frac)] = True             # the birthright
        self.born = np.zeros(self.n, np.int64)                      # edit no. of the last rewrite
        self.edits = 0
        self._groups = None

    # ------------------------------------------------------------------ firing
    def _group(self):
        if self._groups is None:
            g: dict[str, list[int]] = {}
            for i, c in enumerate(self.codes):
                g.setdefault(c, []).append(i)
            self._groups = [(compile_code(c), np.asarray(ids)) for c, ids in g.items()]
        return self._groups

    def fire(self, bits: np.ndarray) -> np.ndarray:
        """bits: [n_in] or [batch, n_in] of bool -> [.., n] float32 in {0,1}."""
        x = np.asarray(bits).astype(bool)
        single = x.ndim == 1
        X = x[None] if single else x
        out = np.zeros((X.shape[0], self.n), np.float32)
        for f, ids in self._group():
            a, b, c = X[:, self.idx[ids, 0]], X[:, self.idx[ids, 1]], X[:, self.idx[ids, 2]]
            out[:, ids] = np.asarray(f(a, b, c)).astype(np.float32)
        return out[0] if single else out

    # ------------------------------------------------------------------ self-writing
    def _mutate(self, old: str) -> tuple[str, int]:
        """-> (program, how many of the old dendrites the program inherits).

        A program written AROUND the old one must keep the wiring the old one referred to, or
        it inherits nothing but its text: measured 2026-09-21, 32 distinct program strings
        stood for 23 distinct truth tables. And the two wrappers OSCILLATE: "(X ^ c) ^ c" is
        X again and "~(~(X))" is X again, so the string grows four characters while the
        function walks back and forth between two values. We write the SHORT form of the same
        function. That is still the mutation the RNG asked for -- refusing it and resetting
        the neuron to the birthright XOR instead would throw a working program away in 4.7%
        (Yigal) / 8.4% (Eran-zero) of all mutations, measured on the living self-edit logs.

        The whole repair sits behind ALMA_CODE_INHERIT so that switching it off restores the
        pre-2026-09-21 organ exactly. The RNG is drawn exactly as before either way -- one
        random(), plus one integers() only on the GRAMMAR branch."""
        r = self.rng.random()
        if r < 0.6:
            return GRAMMAR[int(self.rng.integers(len(GRAMMAR)))], 0
        if not INHERIT_DENDRITES:                    # the organ exactly as it was before today
            if r < 0.8 and len(old) < 40:
                return "(" + old + ") ^ c", 0
            if r < 0.9 and len(old) < 40:
                return "~(" + old + ")", 0
            return XOR, 0
        if r < 0.8 and len(old) < 40:
            if old.endswith("^ c"):                  # "(X ^ c) ^ c" == X -- write the short X
                short = old[:-3].rstrip()
                short = _unwrap(short) or short      # ... and "(X)" is X, so the parens that
                #                                      the wrapper added come off with it and
                #                                      the program text cannot creep to the
                #                                      40-character ceiling and stick at XOR.
                return (short, 3) if short else (XOR, 0)
            #  c spent somewhere inside ("(a | b) & c"): the grown program has to keep that c
            return "(" + old + ") ^ c", 3 if "c" in old else 2
        if r < 0.9 and len(old) < 40:
            inner = _unwrap(old, "~")                # "~(~(X))" == X -- write the short X
            return (inner, 3) if inner else ("~(" + old + ")", 3)
        return XOR, 0

    def _pick(self, u: np.ndarray, k: int, grace: int) -> np.ndarray:
        """The k least-listened-to MATURE neurons. A neuron rewritten less than `grace` edits
        ago is young and is skipped -- its listeners were zeroed by that very rewrite, so its
        usefulness says 'newborn', not 'useless'. The young are still the fallback (oldest
        first) so the candidate pool can never run empty, however long the grace.

        grace <= 0 is the pre-2026-09-21 rule copied literally, not an equivalent of it: in
        the living children most candidates are tied at usefulness 0.0 (their listeners were
        just zeroed), and the tie order decides WHICH neurons are rewritten. Measured on the
        real ear checkpoint, a 'stable' sort picks a different SET, not just a different
        order -- so the switched-off path has to be the old expression itself for the
        commander's no-op deploy to be one."""
        if grace <= 0:
            ids = np.argsort(u)[:k]
            return ids[np.isfinite(u[ids])]
        finite = np.isfinite(u)
        age = self.edits - self.born
        young = (age < grace) & ~self.innate
        mature = np.flatnonzero(finite & ~young)
        ids = mature[np.argsort(u[mature], kind="stable")][:k]
        if len(ids) < k:                                   # pool squeezed: take the oldest young
            yo = np.flatnonzero(finite & young)
            yo = yo[np.lexsort((u[yo], -age[yo]))]
            ids = np.concatenate([ids, yo[: k - len(ids)]])
        return ids

    def rewrite(self, usefulness: np.ndarray, frac: float, log_path: Path | None,
                tick: int = 0, who: str = "", grace: int | None = None) -> np.ndarray:
        """The brain rewrites its least-listened-to neurons. Returns the ids it rewrote (the
        caller must zero what listened to them). LOGGED + FSYNCED BEFORE IT LANDS.

        `grace` is counted in EDITS of this layer, not in steps or ticks: the rate at which a
        child edits itself has nothing to do with how long a zeroed weight takes to grow back.
        None means the ALMA_CODE_GRACE default (25)."""
        g = GRACE_EDITS if grace is None else max(0, int(grace))
        u = np.asarray(usefulness, np.float64).copy()
        u[self.innate] = np.inf                             # the birthright is never a candidate
        k = max(1, int(self.n * frac))
        ids = self._pick(u, k, g)
        plan = []
        for i in ids:
            new_idx = self.rng.integers(0, self.n_in, size=3)
            if new_idx[1] == new_idx[0]:
                new_idx[1] = (new_idx[0] + 1) % self.n_in
            new_code, keep = self._mutate(self.codes[i])
            if keep:                                        # the grown program keeps its inputs
                new_idx[:keep] = self.idx[i][:keep]
            compile_code(new_code)          # a program that cannot parse must never reach the
            #                                 log: the line is fsynced BEFORE it lands, so a
            #                                 raise while landing would leave the log claiming
            #                                 an edit that only half happened.
            plan.append(dict(n=int(i), old=self.codes[i], old_idx=[int(v) for v in self.idx[i]],
                             old_born=int(self.born[i]),
                             new=new_code, new_idx=[int(v) for v in new_idx]))
        if not plan:
            return ids
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                #  `layer` is the shape stamp that makes a foreign line CATCHABLE. Measured on
                #  Yigal's real log 2026-09-21: replaying the eye's line into the ear altered 8
                #  ear neurons and raised NOTHING, because the eye's neuron ids (<=877) and
                #  dendrites (<=253) both fit inside the ear's 2000/3072. Ranges nest; shapes
                #  do not. ~22 bytes a line.
                f.write(json.dumps(dict(t=round(time.time(), 1), tick=int(tick), who=who,
                                        edit=self.edits + 1, layer=[self.n_in, self.n],
                                        changes=plan)) + "\n")
                f.flush()
                os.fsync(f.fileno())
        for p in plan:                                              # ... and only now it lands
            compile_code(p["new"])
            self.codes[p["n"]] = p["new"]
            self.idx[p["n"]] = p["new_idx"]
        self.edits += 1
        self.born[[p["n"] for p in plan]] = self.edits              # youth starts here
        self._groups = None
        return ids

    def undo(self, log_path: Path, n_edits: int = 1, who: str | None = None) -> int:
        """Walk the last n self-edits back (reversibility, as ordered).

        `who` MUST be passed when more than one layer appends to the same log -- Yigal's ear
        and eye do. Without it the ear used to restore the EYE's last ten changes into itself
        (measured: 0 of its own 20 neurons restored) and the eye crashed half-applied on an
        ear line. Lines written before `who` existed carry "" and are matched by who="", so
        old logs stay readable; who=None means 'every line', which is right for a child with
        a single layer (Eran-zero) and wrong for Yigal.

        Nothing lands until the whole line has been checked, so a line from the wrong layer
        raises instead of corrupting. A range check alone is not enough -- a smaller layer's
        ids sit INSIDE a bigger one's, which is why each line now carries the shape it was
        written by and a line stamped for another shape raises here. Lines written before the
        stamp existed carry none and can only be caught by `who`. `edits` is NOT decremented:
        the edit numbers in the log must stay unique. The neuron's own `born` IS restored
        where the log carries it."""
        recs = []
        for ln in Path(log_path).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if who is None or str(rec.get("who", "")) == who:
                recs.append(rec)
        done = 0
        for rec in reversed(recs[-n_edits:] if n_edits > 0 else []):
            changes = rec["changes"]
            shape = rec.get("layer")
            if shape is not None and [int(v) for v in shape] != [self.n_in, self.n]:
                raise ValueError("self-edit %r was written by a %s layer, this one is %s -- "
                                 "pass who=" % (rec.get("who", ""), list(shape),
                                                [self.n_in, self.n]))
            for p in changes:                        # check the WHOLE line before anything lands
                n = int(p["n"])
                if not 0 <= n < self.n:
                    raise ValueError("self-edit %r is not this layer's (neuron %d of %d) -- "
                                     "pass who=" % (rec.get("who", ""), n, self.n))
                if not all(0 <= int(v) < self.n_in for v in p["old_idx"]):
                    raise ValueError("self-edit %r has dendrites outside this layer's input"
                                     % (rec.get("who", ""),))
                compile_code(p["old"])
            for p in changes:
                self.codes[p["n"]] = p["old"]
                self.idx[p["n"]] = p["old_idx"]
                self.born[p["n"]] = int(p.get("old_born", 0))
            done += 1
        self._groups = None
        return done

    def census(self) -> dict:
        c: dict[str, int] = {}
        for s in self.codes:
            c[s] = c.get(s, 0) + 1
        return dict(sorted(c.items(), key=lambda kv: -kv[1])[:6])

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return dict(idx=self.idx.copy(), codes=list(self.codes), innate=self.innate.copy(),
                    born=self.born.copy(),
                    edits=int(self.edits), rng=self.rng.bit_generator.state,
                    n_in=self.n_in, n=self.n)

    def load(self, st: dict) -> None:
        """Tolerant about the NEW field only. A caller that serialises the layer FIELD BY FIELD
        (eran_zero.py does) hands back a dict without the keys the organ has grown since, and a
        checkpoint written before a field existed has none of it -- so `born` is optional and
        defaults to zeros, i.e. everyone counts as grown up, which costs one grace period.

        The five fields every checkpoint has always carried are REQUIRED. Skipping a missing
        one would silently leave that field at its birth value, and for `codes` that means a
        child waking up with every program it ever wrote replaced by the birthright XOR, with
        nothing said -- the exact opposite of the AUTOSAVE law ('resume restores everything
        that learns'). A resume that cannot be done must fail loudly, at start, before a save
        overwrites the good checkpoint."""
        for k in ("idx", "codes", "innate", "edits", "rng"):
            if k not in st:
                raise KeyError("code-layer checkpoint has no %r -- refusing to resume as a "
                               "newborn and lose the programs" % k)
        self.idx = np.asarray(st["idx"]).copy()
        self.codes = [str(c) for c in st["codes"]]
        self.innate = np.asarray(st["innate"]).astype(bool).copy()
        self.edits = int(st["edits"])
        _entropy.restore_bitgen_state(self.rng, st["rng"])
        born = np.asarray(st["born"], np.int64).copy() if st.get("born") is not None \
            else np.zeros(self.n, np.int64)
        self.born = born if born.shape == (self.n,) else np.zeros(self.n, np.int64)
        self._groups = None
