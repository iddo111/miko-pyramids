#!/usr/bin/env python3
"""prove_resume.py -- TEST-ONLY resume-semantics prover (lane M2).

> NOT A BRAIN. NOT TRAINING. This is a tiny step counter that exercises the
> exact autosave/resume contract the child-miko-brain unit relies on:
> atomic ckpt (tmp+rename) on schedule + on SIGTERM, resume incl. step
> counter + adapter version + restarts. Used by test_m2_window.py on the PC
> and by prove_m2_eran3.sh on the box. Stdlib only.

Ckpt: <run>/state.ckpt (JSON: step, restarts, adapter_version).
Beat: <run>/heartbeat.json via heartbeat.py (M2 contract).
Exit codes: 0 clean stop (SIGTERM/SIGINT or --steps reached).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import heartbeat as HB  # noqa: E402

STOP = {"now": False}


def _on_sig(*_a):
    STOP["now"] = True


def save_ckpt(run: Path, st: dict) -> None:
    tmp = run / "state.ckpt.tmp"
    tmp.write_text(json.dumps(st, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, run / "state.ckpt")


def load_ckpt(run: Path):
    p = run / "state.ckpt"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M2 resume prover (test only, not a brain)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=0, help="0 = run until SIGTERM")
    ap.add_argument("--hb-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--step-ms", type=float, default=5.0)
    a = ap.parse_args(argv)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    for s in ("SIGTERM", "SIGINT"):
        try:
            signal.signal(getattr(signal, s), _on_sig)
        except (AttributeError, ValueError, OSError):
            pass
    old = load_ckpt(run)
    if old is None:
        st = {"step": 0, "restarts": 0, "adapter_version": "v0"}
        print("STARTED fresh run=%s" % run, flush=True)
    else:
        st = {"step": int(old["step"]), "restarts": int(old["restarts"]) + 1,
              "adapter_version": str(old.get("adapter_version", "v0"))}
        print("RESUMED step=%d restarts=%d run=%s" % (st["step"], st["restarts"], run), flush=True)
    t0, step0 = time.time(), st["step"]
    target = None if a.steps <= 0 else step0 + a.steps
    hb_n = ck_n = 0
    while (target is None or st["step"] < target) and not STOP["now"]:
        st["step"] += 1
        if a.step_ms > 0:
            time.sleep(a.step_ms / 1000.0)
        if st["step"] % a.hb_every == 0:
            dt = max(1e-9, time.time() - t0)
            HB.write_heartbeat(run, HB.beat(
                st["step"], "awake", steps_per_s=round((st["step"] - step0) / dt, 2),
                reward_last=round(0.5 + 0.01 * (st["step"] % 7), 4),
                reward_ema=round(0.5 + 0.001 * st["step"], 4),
                claims_passed=st["step"] // 3, claims_rejected=st["step"] // 11,
                ckpt_t_last=time.time(), ckpt_n=ck_n, restarts=st["restarts"],
                adapter_version=st["adapter_version"], note="m2-prover"))
            hb_n += 1
        if st["step"] % a.ckpt_every == 0:
            save_ckpt(run, st)
            ck_n += 1
    save_ckpt(run, st)
    dt = max(1e-9, time.time() - t0)
    HB.write_heartbeat(run, HB.beat(
        st["step"], "awake", steps_per_s=round((st["step"] - step0) / dt, 2),
        ckpt_t_last=time.time(), ckpt_n=ck_n + 1, restarts=st["restarts"],
        adapter_version=st["adapter_version"], note="m2-prover-final"))
    print("FINAL step=%d restarts=%d beats=%d ckpts=%d stopped=%s"
          % (st["step"], st["restarts"], hb_n + 1, ck_n + 1, STOP["now"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
