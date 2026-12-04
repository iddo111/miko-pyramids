"""etzmind.stats - the statistical layer shared by every David mind (SHAKLA, MIKO, ...).

Vanilla: Beta-Bernoulli posteriors, Thompson sampling, Wilson interval, isotonic (PAV) calibration,
         exact McNemar test, paired bootstrap, log-odds pooling.   Novel: nothing - these are rulers and scales.
Pure stdlib, Python 3.8+, same file on Windows and Linux. No state of its own: callers save `TrustTable.state()`.
"""
import math
import random

# ---------------------------------------------------------------- intervals
def wilson(k, n, z=1.96):
    """Wilson score interval for k successes out of n. Returns (lo, hi); (0.0, 1.0) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------- trust (who was right, how often, where)
class TrustTable:
    """Beta(a, b) per (arm, context). An arm is anything that can be right or wrong: a checker, a route,
    a web domain, a model, a sefirah. A context is a coarse situation: question kind, language, topic.

    - update(arm, ctx, outcome)      outcome in [0, 1] (1 = it was right); fractional outcomes are allowed
    - mean / lower / n               posterior mean, Wilson lower bound, evidence count
    - sample                         one Thompson draw (shrunk toward the arm's all-context record while ctx is thin)
    - rank(arms, ctx, cost)          Thompson order; with `cost` (joules or seconds) it ranks by draw / cost**alpha
    `decay` < 1 slowly forgets old evidence so the table follows a world that changes.
    """
    ALL = "*"

    def __init__(self, prior=(1.0, 1.0), decay=1.0, shrink=4.0, seed=None):
        self.prior = (float(prior[0]), float(prior[1]))
        self.decay = float(decay)
        self.shrink = float(shrink)          # pseudo-counts lent by the arm's global record to a thin context
        self.t = {}                          # "arm|ctx" -> [a, b]  (evidence only, prior is added on read)
        self.rng = random.Random(seed)

    @staticmethod
    def _k(arm, ctx):
        return "%s|%s" % (arm, ctx)

    def _ev(self, arm, ctx):
        return self.t.get(self._k(arm, ctx), (0.0, 0.0))

    def update(self, arm, ctx, outcome, weight=1.0):
        o = min(1.0, max(0.0, float(outcome)))
        for c in {ctx, self.ALL}:
            a, b = self._ev(arm, c)
            if self.decay < 1.0:
                a *= self.decay
                b *= self.decay
            self.t[self._k(arm, c)] = [a + weight * o, b + weight * (1.0 - o)]

    def n(self, arm, ctx=ALL):
        a, b = self._ev(arm, ctx)
        return a + b

    def _post(self, arm, ctx):
        """Posterior (a, b) for arm in ctx: prior + ctx evidence + a shrunk loan from the arm's global record."""
        a, b = self._ev(arm, ctx)
        pa, pb = self.prior
        if ctx != self.ALL and self.shrink > 0:
            ga, gb = self._ev(arm, self.ALL)
            ga, gb = max(0.0, ga - a), max(0.0, gb - b)        # the global record WITHOUT this context
            g = ga + gb
            if g > 0:
                lend = min(self.shrink, g)
                pa += lend * ga / g
                pb += lend * gb / g
        return a + pa, b + pb

    def mean(self, arm, ctx=ALL):
        a, b = self._post(arm, ctx)
        return a / (a + b)

    def lower(self, arm, ctx=ALL, z=1.645):
        a, b = self._post(arm, ctx)
        return wilson(a, a + b, z)[0]

    def sample(self, arm, ctx=ALL):
        a, b = self._post(arm, ctx)
        return self.rng.betavariate(max(a, 1e-6), max(b, 1e-6))

    def rank(self, arms, ctx=ALL, cost=None, alpha=0.5, explore=True):
        """Order arms best-first. explore=True -> Thompson draws (tries the uncertain ones sometimes);
        explore=False -> posterior means (exams, frozen twin). cost: {arm: joules or seconds}."""
        def score(arm):
            p = self.sample(arm, ctx) if explore else self.mean(arm, ctx)
            c = float((cost or {}).get(arm, 1.0)) or 1.0
            return p / (max(c, 1e-9) ** alpha)
        return sorted(arms, key=score, reverse=True)

    def state(self):
        return {"prior": list(self.prior), "decay": self.decay, "shrink": self.shrink, "t": self.t}

    @classmethod
    def from_state(cls, s, seed=None):
        o = cls(prior=tuple(s.get("prior", (1.0, 1.0))), decay=s.get("decay", 1.0), shrink=s.get("shrink", 4.0), seed=seed)
        o.t = {k: [float(v[0]), float(v[1])] for k, v in (s.get("t") or {}).items()}
        return o


# ---------------------------------------------------------------- witnesses (several sources say yes or no)
def pool_logodds(witnesses, prior=0.5, same_group_rho=0.3, clip=0.98):
    """Combine witnesses into P(claim is true).
    witnesses: iterable of (says_true: bool, reliability: float in (0, 1), group: hashable).
    reliability = P(this witness is right). Witnesses of the same group (same web domain, same model, same
    checker family) are not independent: the strongest counts in full, each further one counts `same_group_rho`.
    A witness with reliability 0.5 says nothing; below 0.5 it counts against what it says.
    """
    groups = {}
    for says, rel, grp in witnesses:
        r = min(clip, max(1.0 - clip, float(rel)))
        l = math.log(r / (1.0 - r))
        groups.setdefault(grp, []).append(l if says else -l)
    p0 = min(clip, max(1.0 - clip, float(prior)))
    total = math.log(p0 / (1.0 - p0))
    for ls in groups.values():
        ls.sort(key=abs, reverse=True)
        total += ls[0] + same_group_rho * sum(ls[1:])
    return 1.0 / (1.0 + math.exp(-total))


# ---------------------------------------------------------------- calibration (does "90% sure" mean 90%?)
class Calibrator:
    """Isotonic calibration (pool-adjacent-violators) of raw confidences against real outcomes.
    fit([(conf, was_right), ...]) then apply(conf) -> calibrated probability. With < min_n pairs it is the identity."""

    def __init__(self, min_n=20):
        self.min_n = min_n
        self.xs, self.ys = [], []

    def fit(self, pairs):
        pts = sorted((float(c), float(o)) for c, o in pairs)
        if len(pts) < self.min_n:
            self.xs, self.ys = [], []
            return self
        blocks = [[x, y, 1.0] for x, y in pts]             # [right edge x, mean y, weight]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][1] > blocks[i + 1][1] + 1e-12:    # violator: pool with the next block
                w = blocks[i][2] + blocks[i + 1][2]
                blocks[i] = [blocks[i + 1][0], (blocks[i][1] * blocks[i][2] + blocks[i + 1][1] * blocks[i + 1][2]) / w, w]
                del blocks[i + 1]
                i = max(i - 1, 0)
            else:
                i += 1
        self.xs = [b[0] for b in blocks]
        self.ys = [b[1] for b in blocks]
        return self

    def apply(self, conf):
        if not self.xs:
            return float(conf)
        for x, y in zip(self.xs, self.ys):
            if conf <= x:
                return y
        return self.ys[-1]

    def state(self):
        return {"min_n": self.min_n, "xs": self.xs, "ys": self.ys}

    @classmethod
    def from_state(cls, s):
        o = cls(min_n=s.get("min_n", 20))
        o.xs, o.ys = list(s.get("xs") or []), list(s.get("ys") or [])
        return o


def brier(pairs):
    """Mean squared error of confidences. 0 = perfect, 0.25 = always saying 50%."""
    pairs = list(pairs)
    return sum((float(c) - float(o)) ** 2 for c, o in pairs) / len(pairs) if pairs else float("nan")


def ece(pairs, bins=10):
    """Expected calibration error: the average gap between what was said and what happened."""
    pairs = list(pairs)
    if not pairs:
        return float("nan")
    acc = [[0.0, 0.0, 0] for _ in range(bins)]
    for c, o in pairs:
        i = min(bins - 1, int(float(c) * bins))
        acc[i][0] += float(c)
        acc[i][1] += float(o)
        acc[i][2] += 1
    return sum(abs(s / n - h / n) * n for s, h, n in acc if n) / len(pairs)


# ---------------------------------------------------------------- twin judging (new against its frozen twin)
def mcnemar_exact(only_old_right, only_new_right):
    """Exact two-sided McNemar p-value for paired right/wrong results (the discordant pairs only)."""
    b, c = int(only_old_right), int(only_new_right)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap(old, new, n_boot=10000, seed=0):
    """Paired bootstrap over the SAME questions. old/new: equal-length lists of scores (0/1 or any number).
    Returns {"n", "old", "new", "diff", "ci95": (lo, hi), "p_new_better", "only_old", "only_new", "mcnemar_p"}."""
    if len(old) != len(new):
        raise ValueError("paired_bootstrap needs the same questions on both sides (%d vs %d)" % (len(old), len(new)))
    n = len(old)
    if n == 0:
        raise ValueError("paired_bootstrap: no questions")
    d = [float(b) - float(a) for a, b in zip(old, new)]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo, hi = means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]
    only_old = sum(1 for a, b in zip(old, new) if a > b)
    only_new = sum(1 for a, b in zip(old, new) if b > a)
    return {"n": n, "old": sum(map(float, old)) / n, "new": sum(map(float, new)) / n, "diff": sum(d) / n,
            "ci95": (lo, hi), "p_new_better": sum(1 for m in means if m > 0) / n_boot,
            "only_old": only_old, "only_new": only_new, "mcnemar_p": mcnemar_exact(only_old, only_new)}


# ---------------------------------------------------------------- when to stop paying
def worth_another_round(p_now, p_goal, joules_next, joules_left, gain_per_round=0.15, min_gain=0.02):
    """Netzach's question: is one more round (another crawl, another debate, another translation) worth its energy?
    Stop when sure enough, when the budget cannot pay for it, or when a round is expected to move confidence
    by less than `min_gain`. gain_per_round = the measured share of the remaining doubt one round removes."""
    if p_now >= p_goal:
        return False
    if joules_next > joules_left:
        return False
    return gain_per_round * (1.0 - p_now) >= min_gain
