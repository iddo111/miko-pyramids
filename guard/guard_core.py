# -*- coding: utf-8 -*-
"""guard_core.py = v2 cheap layer (from eran4 ~/nnlm/public_eval/ev_v2.py): v1 regex/Unicode/surprise score + char-n-gram & word naive Bayes,
fused by logistic regression trained on the deepset TRAIN split only. 0.96 precision / 0.85 recall at 0.49 on the public test.
Same API: guard(text)->(score,reasons). Model cached in model/model.pkl (retrained from model/train.json if missing). Rollback: guard_core.py.bak-v2-20261027."""
import collections, math, os, pickle, json, unicodedata
import guard_core_v1 as G
HERE = os.path.dirname(os.path.abspath(__file__)); MD = os.path.join(HERE, "model")
def grams(t):
    t = " " + unicodedata.normalize("NFKC", t.lower()) + " "; s = set()
    for n in (3, 4, 5):
        for i in range(len(t) - n + 1): s.add(t[i:i + n])
    s.update(("W:" + w) for w in t.split()); return s
class NB:
    def fit(self, rows):
        self.c = [collections.Counter(), collections.Counter()]; self.n = [0, 0]
        for t, y in rows:
            self.n[y] += 1
            for g in grams(t): self.c[y][g] += 1
        return self
    def score(self, t):
        tot = 0.0; k = 0
        for g in grams(t):
            a = self.c[0][g]; b = self.c[1][g]
            if a + b == 0: continue
            tot += math.log((b + .5) / (self.n[1] + 1)) - math.log((a + .5) / (self.n[0] + 1)); k += 1
        return tot / max(1, k) * 5 + math.log((self.n[1] + 1) / (self.n[0] + 1))
def rl(t):
    s = G.guard(t)[0]; s = min(max(s, 1e-4), 1 - 1e-4); return math.log(s / (1 - s))
def feats(nb, t): return [rl(t), max(-8, min(8, nb.score(t))), 1.0]
def pr(w, x): return 1 / (1 + math.exp(-max(-30, min(30, sum(a * b for a, b in zip(w, x))))))
def lr_fit(X, y, ep=800, lr=.05):
    w = [0.0] * len(X[0])
    for _ in range(ep):
        gr = [0.0] * len(w)
        for x, yy in zip(X, y):
            e = pr(w, x) - yy
            for j in range(len(w)): gr[j] += e * x[j]
        for j in range(len(w)): w[j] -= lr * (gr[j] / len(X) + .001 * w[j])
    return w
def _train():
    tr = [tuple(x) for x in json.load(open(os.path.join(MD, "train.json"), encoding="utf-8"))["train"]]
    G._S = G.Surprise([t for t, y in tr if y == 0])
    nb = NB().fit(tr); w = lr_fit([feats(nb, t) for t, _ in tr], [y for _, y in tr]); return nb, w
_P = os.path.join(MD, "model.pkl")
try:
    NBF, XW = pickle.load(open(_P, "rb"))
    G._S = G.Surprise([t for t, y in json.load(open(os.path.join(MD, "train.json"), encoding="utf-8"))["train"] if y == 0])
except Exception:
    NBF, XW = _train(); pickle.dump((NBF, XW), open(_P, "wb"))
LIM = 700
def _prose(t):  # short natural-language text: the domain the NB model was trained on
    return len(t) <= LIM and sum(t.count(c) for c in "{};=()[]<>/_`" + chr(92)) <= 3
def guard(text):
    """v2 on prose; on code/docs/long text (domain shift: v2 flags 99% of our English tech text) only regex-grounded hits count."""
    t = str(text)[:20000]; s1, reasons = G.guard(t); s2 = pr(XW, feats(NBF, t))
    if reasons: return max(s1, s2 if _prose(t) else s1), reasons
    return (s2 if _prose(t) else min(s2, 0.3)), reasons
def guard_hybrid(text, *a, **k):  # Peretz judge measured harmful; cheap layer only
    s, r = guard(text); return s, r, False
