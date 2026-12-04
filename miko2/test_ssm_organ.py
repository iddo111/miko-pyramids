"""SSM organ numeric tests (run on a DGX, not the PC):  python test_ssm_organ.py [1|2|3|all]"""
import sys, time, math, json
import numpy as np, torch, torch.nn as nn
from ssm_organ import SelectiveSSM, SSMOrgan, hash_feats, HASH_DIM
torch.set_num_threads(4)
out = {}

def t1():
    o = SSMOrgan(); rng = np.random.default_rng(0)
    n0 = o.h.numel(); sizes = set(); t0 = time.time()
    for i in range(100_000):
        o.observe({"title_len": int(rng.integers(1, 99)), "dom": "d%d" % rng.integers(0, 500)}, {"pages_read": i})
        if i % 10_000 == 0: sizes.add((tuple(o.h.shape), o.h.numel()))
    fin = bool(torch.isfinite(o.h).all())
    out["t1"] = {"steps": o.steps, "h_shape": list(o.h.shape), "h_numel_start": n0, "h_numel_end": o.h.numel(),
                 "shapes_seen": len(sizes), "finite": fin, "h_absmax": float(o.h.abs().max()), "sec": round(time.time() - t0, 1)}

def t2():
    torch.manual_seed(1)
    m = SelectiveSSM().double(); U = torch.rand(50, HASH_DIM).double()
    y, h = m.scan(U); y[-1].sum().backward()
    g = {n: float(p.grad.abs().sum()) for n, p in m.named_parameters()}
    # finite-difference check on A_log[3,5]
    def f():
        with torch.no_grad(): return float(m.scan(U)[0][-1].sum())
    m.A_log.data[3, 5] += 1e-6; fp = f(); m.A_log.data[3, 5] -= 2e-6; fm = f(); m.A_log.data[3, 5] += 1e-6
    fd = (fp - fm) / 2e-6
    # long-range: grad of last y wrt first input over 10k steps
    m2 = SelectiveSSM(); U2 = torch.rand(10000, HASH_DIM, requires_grad=True)
    y2, _ = m2.scan(U2); y2[-1].sum().backward()
    out["t2"] = {"all_param_grads_nonzero": all(v > 0 for v in g.values()), "grad_abs_sum": g,
                 "A_log_autograd": float(m.A_log.grad[3, 5]), "A_log_finite_diff": fd,
                 "grad_wrt_input_step0_over_10k": float(U2.grad[0].abs().sum()),
                 "grad_wrt_input_step9999": float(U2.grad[-1].abs().sum())}

def make(B, T, rng, K=8):
    X = (rng.random((B, T, HASH_DIM)) < 0.05).astype(np.float32) * rng.random((B, T, HASH_DIM)).astype(np.float32)
    X[:, :, 200:232] = 0                       # reserved key/query lanes
    k = rng.integers(0, K, B)
    X[np.arange(B), 0, 200 + k] = 1.0          # the key, seen at page 0
    X[:, -1, 250] = 1.0                        # the query marker at the very last page
    return torch.from_numpy(X), torch.from_numpy(k)

class SSMNet(nn.Module):
    def __init__(s): super().__init__(); s.m = SelectiveSSM(); s.h = nn.Linear(32, 8)
    def forward(s, X): y, _ = s.m.scan(X); return s.h(y[:, -1])
class GRUNet(nn.Module):   # vanilla gated-RNN baseline, hidden 64 (2k-float state parity ~ 64x32)
    def __init__(s): super().__init__(); s.i = nn.Linear(HASH_DIM, 32); s.g = nn.GRU(32, 64, batch_first=True); s.h = nn.Linear(64, 8)
    def forward(s, X): y, _ = s.g(torch.relu(s.i(X))); return s.h(y[:, -1])
class EMANet(nn.Module):   # the old path's kind of memory: fixed-decay trace (like drives/gist EMAs)
    def __init__(s, decay=0.99): super().__init__(); s.i = nn.Linear(HASH_DIM, 32); s.h = nn.Linear(32, 8); s.d = decay
    def forward(s, X):
        z = torch.relu(s.i(X)); T = z.shape[1]
        w = s.d ** torch.arange(T - 1, -1, -1).float()
        return s.h((z * w[None, :, None]).sum(1) * (1 - s.d))

def run_task(name, net, stages, evalT=10000, seed=0):
    rng = np.random.default_rng(seed); opt = torch.optim.Adam(net.parameters(), lr=3e-3); t0 = time.time()
    for T, iters, B in stages:
        for i in range(iters):
            X, k = make(B, T, rng); loss = nn.functional.cross_entropy(net(X), k)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    with torch.no_grad():
        ok = tot = 0
        for _ in range(5):
            X, k = make(8, evalT, rng); ok += int((net(X).argmax(-1) == k).sum()); tot += 8
    return {"acc_at_%d" % evalT: ok / tot, "final_train_loss": float(loss), "sec": round(time.time() - t0)}

def t3():
    torch.manual_seed(0)
    st = [(100, 200, 16), (1000, 60, 8), (10000, 25, 2)]
    out["t3"] = {"chance": 0.125, "ssm": run_task("ssm", SSMNet(), st),
                 "gru64": run_task("gru", GRUNet(), st), "ema_old_path_style": run_task("ema", EMANet(), st)}

if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, f in (("1", t1), ("2", t2), ("3", t3)):
        if w in (k, "all"): f(); print(json.dumps(out, indent=1), flush=True)
