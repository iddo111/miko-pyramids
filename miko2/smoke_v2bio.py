# -*- coding: utf-8 -*-
"""Tiny CPU smoke for V2-BIO at the REAL default size (no network, no door).
Prints one JSON line: speed, memory, held-out acc (XOR world), sleep effect."""
import json, os, sys, time, tracemalloc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alma_lang.bio_v2 import MikoBrainV2
from baselines import MLPBrain
from test_v2bio import mk_links, awake

def run(seed, n_ep=int(os.environ.get("SMOKE_EP", "150"))):
    rng = np.random.default_rng(seed)
    b = awake(MikoBrainV2(seed=seed)); m = MLPBrain(seed=seed)
    held = [mk_links(np.random.default_rng(5000 + i), 8, hard=True) for i in range(40)]
    def acc(score):
        h = [y[int(np.argmax(score(l)))] > 0 for l, y in held if y.max() > 0]
        return float(np.mean(h))
    sv = lambda l: b.score_links(l)
    sm = lambda l: m._fwd(m._X({"links": l}))[1]
    t0 = time.time()
    for ep in range(n_ep):
        links, y = mk_links(rng, 8, hard=True)
        sp = {"page": {}, "run": {"pages_read": 1, "yield_last3": 1}, "links": links}
        o = b.one_step(sp); om = m.one_step(sp)
        for i in o["rank"][:3]:
            b.credit(o["step_id"], i, {"n_verified": 1, "n_claims": 1} if y[i] > 0 else {"n_claims": 0})
        for i in om["rank"][:3]:
            m.credit(om["step_id"], i, {"n_verified": 1, "n_claims": 1} if y[i] > 0 else {"n_claims": 0})
    dt = (time.time() - t0) / n_ep
    a_wake = acc(sv)
    e0, e1 = b.sleep(512)
    return {"seed": seed, "v2_acc": a_wake, "v2_acc_after_sleep": acc(sv), "mlp_acc": acc(sm),
            "sleep_err": [round(e0, 4), round(e1, 4)], "ms_per_step": round(1000 * dt, 2),
            "surprises": b.surprises, "v2_slots": b.size_slots(), "mlp_params": m.n_params}

tracemalloc.start()
rows = [run(s) for s in (1, 2, 3)]
cur, peak = tracemalloc.get_traced_memory()
out = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in
       ("v2_acc", "v2_acc_after_sleep", "mlp_acc", "ms_per_step")}
out.update({"seeds": 3, "peak_mb": round(peak / 2**20, 1), "rows": rows})
print(json.dumps(out))
