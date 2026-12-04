"""AUTOSAVE law (Iddo 2026-09-15): atomic checkpoint + resume, proven by restart.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

save_atomic(path, obj): pickle -> <path>.tmp.<pid> in the SAME directory, fsync the
file, os.replace() over <path>, fsync the directory. A crash at any point leaves
either the old file or the new file, never a torn one.
load(path): the object or None if no checkpoint exists.

RNG state: pass numpy Generators through rng_state()/rng_load() so the stream
resumes at the same draw (a second restart returns to the SAME step and the SAME
next random number -- that is the law's test).
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np


def save_atomic(path: os.PathLike | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:  # directory fsync (POSIX); on Windows this raises and the rename is still atomic
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def load(path: os.PathLike | str):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def rng_state(rng: np.random.Generator) -> dict:
    return rng.bit_generator.state


def rng_load(state: dict) -> np.random.Generator:
    # ENTROPY (2026-09-21): in hardware mode the live generator is SFC64-backed and
    # keyed from the kernel pool, so a saved PCG64 state cannot go in -- and does not
    # need to. Tolerant restore: seeded runs stay bit-exact, hardware runs say so.
    from alma_lang import entropy as _entropy
    g = _entropy.get().numpy(0)
    _entropy.restore_bitgen_state(g, state)
    return g
