# -*- coding: utf-8 -*-
"""cells.py -- the cell sheet every learning brain of MIKO v4 is made of (David 3 rules, CPU, numpy).

Vanilla: hashed sparse codes, a linear associative memory, the delta rule (LMS).
Novel:   two weights on every synapse, as in david3d.cu:
           bio = instar, a LOCAL rule (pre fired -> the synapse drifts to what the cell saw); no error is computed
           rl  = returning light: born 0, signed; error = teacher - fired (the masach), and it flows back ONLY
                 through the synapses that fired.  One switch per brain turns it off (RL-OFF-<brain>).
"""
import os
import re
import zlib

import numpy as np

_TOK = re.compile(r"[a-z0-9֐-׿]{2,}")
_STOP = frozenset("""the of and in to a is was for on as by with at from that this it an be are or were which
wikipedia wiki org com www http https html index php edit של את על עם זה זו הוא היא לא כי גם או אם כל אל מה מי
ויקיפדיה""".split())
_HE_PREFIX = "והבלמשכ"


def tokens(text, cap=80):
    """lower-case word tokens, order kept, no repeats; a Hebrew word also gives its form without one prefix letter."""
    out, seen = [], set()
    for w in _TOK.findall((text or "").lower()):
        if w in _STOP or w.isdigit() and len(w) < 3:
            continue
        forms = [w]
        if "֐" <= w[0] <= "׿" and len(w) > 3 and w[0] in _HE_PREFIX:
            forms.append(w[1:])
        elif w.endswith("s") and len(w) > 4:
            forms.append(w[:-1])
        for f in forms:
            if f not in seen:
                seen.add(f)
                out.append(f)
        if len(out) >= cap:
            break
    return out


def url_tokens(url, cap=10):
    try:
        from urllib.parse import unquote, urlsplit
        p = urlsplit(url)
        return tokens(unquote(p.path).replace("_", " ").replace("-", " "), cap)
    except Exception:
        return []


def domain(url):
    m = re.match(r"^[a-z]+://([^/:?#]+)", (url or "").lower())
    h = m.group(1) if m else ""
    return h[4:] if h.startswith("www.") else h


def code(feats, dim, k=2):
    """the cells that fire for these features: k hashed places each (sorted, unique)."""
    idx = set()
    for f in feats:
        b = f.encode("utf-8", "replace")
        for s in range(k):
            idx.add(zlib.crc32(b, 0x9E3779B1 * (s + 1) & 0xFFFFFFFF) % dim)
    return np.fromiter(sorted(idx), dtype=np.int64, count=len(idx))


def dense(idx, dim):
    y = np.zeros(dim, dtype=np.float32)
    if len(idx):
        y[idx] = 1.0
    return y


def cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else 0.0


class Sheet:
    """n_in dendrites -> n_out cells; state lives in ONE file per brain (<home>/<name>.npz, fp16, atomic)."""

    def __init__(self, name, n_in, n_out, eta_bio=0.05, eta_rl=0.10):
        self.name, self.n_in, self.n_out = name, int(n_in), int(n_out)
        self.eta_bio, self.eta_rl = float(eta_bio), float(eta_rl)
        self.Wb = np.zeros((self.n_in, self.n_out), dtype=np.float32)   # bio (instar)
        self.Wr = np.zeros((self.n_in, self.n_out), dtype=np.float32)   # returning light (signed, born 0)
        self.seen = np.zeros(self.n_in, dtype=np.int32)                 # how often each dendrite fired
        self.life = 0

    # ---- forward: what the cells say
    def fire(self, x, rl=True):
        if len(x) == 0:
            return np.zeros(self.n_out, dtype=np.float32)
        y = self.Wb[x].mean(axis=0)
        if rl:
            y = y + self.Wr[x].mean(axis=0)
        return y

    def evidence(self, x):
        return int(self.seen[x].min()) if len(x) else 0

    # ---- learning: one lived moment
    def learn(self, x, teacher, rl=True, mask=None):
        """teacher: dense n_out target in [0,1]; mask: dims that were really sensed (None = all).
        Returns the error norm before the step (the surprise of this sheet)."""
        if len(x) == 0:
            return 0.0
        fired = np.clip(self.fire(x, rl=rl), 0.0, 1.0)          # the masach: what came out
        err = teacher - fired                                     # teacher - fired
        if mask is not None:
            err = err * mask
        # bio: instar, local (each synapse sees its own weight and the cell's state)
        d = teacher[None, :] - self.Wb[x]
        if mask is not None:
            d = d * mask[None, :]
        self.Wb[x] += self.eta_bio * d
        if rl:                                                    # returning light: only where it fired
            self.Wr[x] += self.eta_rl * err[None, :]
        self.seen[x] += 1
        self.life += 1
        return float(np.linalg.norm(err))

    # ---- one file per brain
    def save(self, home):
        os.makedirs(home, exist_ok=True)
        tmp = os.path.join(home, ".%s.%d.tmp.npz" % (self.name, os.getpid()))
        np.savez(tmp, Wb=self.Wb.astype(np.float16), Wr=self.Wr.astype(np.float16), seen=self.seen,
                 meta=np.array([self.n_in, self.n_out, self.life], dtype=np.int64))
        os.replace(tmp, os.path.join(home, self.name + ".npz"))

    def load(self, home):
        p = os.path.join(home, self.name + ".npz")
        if not os.path.exists(p):
            return False
        z = np.load(p)
        n_in, n_out, life = (int(v) for v in z["meta"])
        if (n_in, n_out) != (self.n_in, self.n_out):
            raise ValueError("%s: file is %dx%d, brain is %dx%d" % (p, n_in, n_out, self.n_in, self.n_out))
        self.Wb, self.Wr = z["Wb"].astype(np.float32), z["Wr"].astype(np.float32)
        self.seen, self.life = z["seen"].astype(np.int32), life
        return True
