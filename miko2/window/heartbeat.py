#!/usr/bin/env python3
"""heartbeat.py -- MIKO v2 heartbeat contract + atomic writer/reader (lane M2).

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY.

Brain (K1) writes <run>/heartbeat.json; window + fleet-mode proofs read it.
REQUIRED keys: t pid step mode steps_per_s reward_last reward_ema
  claims_passed claims_rejected ckpt_t_last ckpt_n note
OPTIONAL: restarts domains_new primary_sources dissent_open organ organ_trust
  adapter_version growth_events device box run
mode: awake | rest | asleep | shabbat-listen
Atomic tmp+fsync+replace. Stdlib only. Never imports the brain.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

REQUIRED = ("t", "pid", "step", "mode", "steps_per_s", "reward_last",
            "reward_ema", "claims_passed", "claims_rejected",
            "ckpt_t_last", "ckpt_n", "note")

MODES = ("awake", "rest", "asleep", "shabbat-listen")

HB_NAME = "heartbeat.json"


def _jdump(o) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True) + "\n"


def check_contract(hb: dict) -> list:
    bad = []
    for k in REQUIRED:
        if k not in hb:
            bad.append("missing:%s" % k)
    if hb.get("mode") not in MODES:
        bad.append("bad-mode:%r" % (hb.get("mode"),))
    return bad


def _replace_retry(src, dst, tries=50):
    # Windows: a reader holding dst open makes os.replace raise WinError 5;
    # retry briefly (POSIX never hits this branch).
    import time
    for i in range(tries):
        try:
            os.replace(src, dst); return
        except PermissionError:
            if i == tries - 1: raise
            time.sleep(0.005)


def write_heartbeat(run_dir, payload: dict):
    """Atomically write <run_dir>/heartbeat.json. Returns the final path.

    Raises ValueError on contract violation -- a brain that writes a lying
    heartbeat is a broken window; fail loud, not silent.
    """
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    bad = check_contract(payload)
    if bad:
        raise ValueError("heartbeat contract violated: %s" % ", ".join(bad))
    final = run / HB_NAME
    tmp = run / (HB_NAME + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(_jdump(payload))
        f.flush()
        os.fsync(f.fileno())
    _replace_retry(tmp, final)
    try:
        dfd = os.open(str(run), os.O_RDONLY)
    except OSError:
        dfd = None
    if dfd is not None:
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    return final


def read_heartbeat(run_dir):
    """Read <run_dir>/heartbeat.json. Returns (hb_or_None, error_or_None).

    Never raises on missing/corrupt files: the window must SHOW the outage,
    not crash on it.
    """
    p = Path(run_dir) / HB_NAME
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "missing"
    except OSError as e:
        return None, "unreadable: %s" % e
    try:
        hb = json.loads(raw)
    except ValueError as e:
        return None, "corrupt: %s" % e
    if not isinstance(hb, dict):
        return None, "corrupt: not an object"
    return hb, None


def beat(step: int, mode: str, **kw) -> dict:
    """Build a contract-valid payload with sane defaults (tests/demo)."""
    hb = {"t": time.time(), "pid": os.getpid(), "step": int(step),
          "mode": mode, "steps_per_s": 0.0, "reward_last": 0.0,
          "reward_ema": 0.0, "claims_passed": 0, "claims_rejected": 0,
          "ckpt_t_last": 0.0, "ckpt_n": 0, "note": "miko2"}
    hb.update(kw)
    bad = check_contract(hb)
    if bad:
        raise ValueError("beat() contract violated: %s" % ", ".join(bad))
    return hb
