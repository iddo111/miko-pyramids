# -*- coding: utf-8 -*-
"""numcheck.py -- MIKO checks the numbers of a claim with code (05.12.2026).

Iddo 05.12.2026 08:47: "אתה יכול להוסיף לו לוגיקה באמצעות קוד".

Vanilla: textbook statistics recomputed in plain Python (Student t, F, chi-square, normal, correlation,
         Welch's t from two means), a percentage recomputed from its counts, simple unit sanity rules.
Novel:   nothing. It is a calculator wired into MIKO: where a sentence carries numbers, she recomputes them
         and says whether they add up -- instead of believing the sentence.

Each check returns {"check", "ok": True / False, "note", "gross": bool}. ok False = the numbers in the text do
not fit each other. gross = the conclusion flips (said significant, recomputed not -- or the other way).
Honest limits: it only reads the common ways of writing a statistic; a number it cannot parse is skipped, not
judged. "±" is read as a standard deviation unless the text says SEM / standard error.
stdlib only. Rollback: delete this file.
"""
import math
import re

try:                                    # powers of ten in a p-value are written out first ("p = 1.8 x 10-3")
    from evidence import plain_p as _plain_p
except Exception:                       # the calculator also works alone
    def _plain_p(text):
        return text or ""

# ------------------------------------------------------------------ distributions (stdlib only)


def _betacf(a, b, x):
    """continued fraction for the incomplete beta function (Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / (c if abs(c) > tiny else tiny)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / (c if abs(c) > tiny else tiny)
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-14:
            break
    return h


def betai(a, b, x):
    """regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def gammq(a, x):
    """regularized upper incomplete gamma Q(a, x)."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:                                     # series for P, then Q = 1 - P
        ap, s, de = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1.0
            de *= x / ap
            s += de
            if abs(de) < abs(s) * 3e-14:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    tiny = 1e-300                                       # continued fraction for Q
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / (b if abs(b) > tiny else tiny)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / (c if abs(c) > tiny else tiny)
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-14:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def p_from_t(t, df):
    """two-sided p of Student's t."""
    if df <= 0:
        return None
    return betai(df / 2.0, 0.5, df / (df + t * t))


def p_from_z(z):
    return math.erfc(abs(z) / math.sqrt(2.0))


def p_from_chi2(x, df):
    if df <= 0 or x < 0:
        return None
    return gammq(df / 2.0, x / 2.0)


def p_from_f(f, d1, d2):
    if f < 0 or d1 <= 0 or d2 <= 0:
        return None
    return betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))


def p_from_r(r, n):
    """two-sided p of a Pearson correlation r on n pairs."""
    if n <= 2 or abs(r) >= 1.0:
        return None
    return p_from_t(r * math.sqrt((n - 2) / (1.0 - r * r)), n - 2)


def welch(m1, s1, n1, m2, s2, n2):
    """two means with SD and n -> (t, df, two-sided p, Cohen's d)."""
    if min(n1, n2) < 2 or s1 < 0 or s2 < 0 or (s1 == 0 and s2 == 0):
        return None
    v1, v2 = s1 * s1 / n1, s2 * s2 / n2
    t = (m1 - m2) / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / ((v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1))
    sp = math.sqrt(((n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2) / (n1 + n2 - 2))
    return t, df, p_from_t(t, df), ((m1 - m2) / sp if sp > 0 else None)


def agree(a, ea, b, eb, k=2.0):
    """do two measurements (value, error) agree within k combined errors? Returns (bool, how many errors apart)."""
    err = math.sqrt(ea * ea + eb * eb)
    if err <= 0:
        return (a == b), (0.0 if a == b else float("inf"))
    z = abs(a - b) / err
    return z <= k, round(z, 2)


# ------------------------------------------------------------------ reading the numbers out of a sentence
_NUM = r"(-?\d+(?:\.\d+)?)"
# the "p" stands alone ("step = 0.5" and "gap = 0.0" are not p-values); a value above 1 is read whole ("p = 1.5")
_P_NEAR = re.compile(r"(?<![A-Za-z])[pP]\s*(?:-?\s*values?)?\s*(<=|>=|<|>|=|≤|≥)\s*(0?\.\d+|\d+(?:\.\d+)?)(?!\d|\.\d)")
_T_RE = re.compile(r"(?<![A-Za-z])t\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*" + _NUM)
_F_RE = re.compile(r"(?<![A-Za-z])F\s*\(\s*(\d+)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*" + _NUM)
_CHI_RE = re.compile(r"(?:χ2|χ²|χ\^2|\bchi2|\bchi-?squared?|\bX2|\bX²)\s*\(\s*(\d+)(?:\s*,\s*[Nn]\s*=\s*\d+)?\s*\)\s*=\s*" + _NUM, re.I)
_Z_RE = re.compile(r"(?<![A-Za-z])[zZ]\s*=\s*" + _NUM)
_R_RE = re.compile(r"(?<![A-Za-z])r\s*(?:\(\s*(\d+)\s*\))?\s*=\s*(-?0?\.\d+)")
_D_RE = re.compile(r"(?:Cohen'?s?\s*d|\bd)\s*=\s*(-?\d*\.\d+)")
_N_RE = re.compile(r"(?<![A-Za-z])[nN]\s*=\s*(\d{1,6})\b")
_NPER_RE = re.compile(r"(?<![A-Za-z])[nN]\s*=\s*(\d{1,5})\s*(?:per|in each|each|/)\s*(?:group|condition|arm)", re.I)
_PM_RE = re.compile(_NUM + r"\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)")
_SEM_RE = re.compile(r"\bSEM\b|\bS\.E\.M\b|standard error|\bSE\b")
_PCT_A = re.compile(r"(?<![\d.])(\d{1,6})\s*(?:of|out of|/)\s*(?:the\s+)?(\d{1,6})\s*(?:[A-Za-z-]+\s+){0,4}?\(\s*(\d+(?:\.\d+)?)\s*%\s*\)")
_PCT_B = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%\s*\(\s*(\d{1,6})\s*(?:of|out of|/)\s*(\d{1,6})\s*\)")
_PCT_GROUP = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%\s+of\s+(?:the\s+|all\s+)?(?:participants|subjects|patients|"
                        r"samples|cases|respondents|blades|plants|seeds|animals|volunteers)", re.I)
# a minus sign, not the dash of a range: "100-300 °C" is one hundred to three hundred, not minus 300
_TEMP_C = re.compile(r"(?<![\w.])(-\s?\d+(?:\.\d+)?)\s*°\s?C\b")
_TEMP_K = re.compile(r"(?<![\w.])(-\s?\d+(?:\.\d+)?)\s*K\b")
_PH = re.compile(r"\bpH\s*(?:of|=|was|:|value of)?\s*(\d+(?:\.\d+)?)")
_PZERO = re.compile(r"(?<![A-Za-z])[pP]\s*(?:<|=|≤)\s*0?\.0+(?!\d)")
_STAT_CTX = re.compile(r"significan|p-?\s?values?|ANOVA|t-?test|chi-?squared?|χ|confidence interval", re.I)


def _decimals(txt):
    return len(txt.split(".", 1)[1]) if "." in txt else 0


def _reported_p(text, start, span=70):
    """the p-value written right after a statistic: (op, value, text) or None."""
    m = _P_NEAR.search(text, start, min(len(text), start + span))
    if not m:
        return None
    try:
        return m.group(1), float(m.group(2)), m.group(2)
    except ValueError:
        return None


def _judge(name, stat_txt, p_lo, p_hi, rep):
    """p_lo..p_hi = the recomputed p over the rounding of the printed statistic; rep = the reported p."""
    p_mid = (p_lo + p_hi) / 2.0
    if rep is None:
        return {"check": name, "ok": True, "gross": False,
                "note": "%s gives p = %.3g (the text gives no p next to it)" % (stat_txt, p_mid)}
    op, val, vtxt = rep
    if op in ("<", "≤", "<="):
        ok = p_lo < val or (op != "<" and p_lo <= val)
    elif op in (">", "≥", ">="):
        ok = p_hi > val or (op != ">" and p_hi >= val)
    else:
        half = 0.5 * 10 ** (-_decimals(vtxt))
        ok = (p_lo - half) <= val <= (p_hi + half)
    said_sig = (op in ("<", "≤", "<=", "=") and val <= 0.05)
    said_ns = (op in (">", "≥", ">=") and val >= 0.05) or (op == "=" and val > 0.05)
    gross = (not ok) and ((said_sig and p_lo > 0.05) or (said_ns and p_hi < 0.05))
    return {"check": name, "ok": bool(ok), "gross": bool(gross),
            "note": "%s gives p = %.3g; the text says p %s %s -- %s"
                    % (stat_txt, p_mid, op, vtxt, "fits" if ok else
                       ("does NOT fit, and the conclusion flips" if gross else "does NOT fit"))}


def _range(fn, val_txt):
    """recomputed p at the two ends of the rounding of a printed statistic -> (lo, hi)."""
    v = float(val_txt)
    half = 0.5 * 10 ** (-_decimals(val_txt))
    ps = [fn(abs(v) - half if abs(v) > half else 0.0), fn(abs(v) + half)]
    ps = [p for p in ps if p is not None]
    if not ps:
        return None
    return min(ps), max(ps)


def check_text(text):
    """every numeric check that applies to this text. [] when the text has no checkable number."""
    t = _plain_p(text)
    out = []
    for m in _T_RE.finditer(t):
        df = float(m.group(1))
        r = _range(lambda v: p_from_t(v, df), m.group(2))
        if r:
            out.append(_judge("p from t", "t(%s) = %s" % (m.group(1), m.group(2)), r[0], r[1], _reported_p(t, m.end())))
    for m in _F_RE.finditer(t):
        d1, d2 = float(m.group(1)), float(m.group(2))
        r = _range(lambda v: p_from_f(v, d1, d2), m.group(3))
        if r:
            out.append(_judge("p from F", "F(%s, %s) = %s" % (m.group(1), m.group(2), m.group(3)), r[0], r[1],
                              _reported_p(t, m.end())))
    for m in _CHI_RE.finditer(t):
        df = float(m.group(1))
        r = _range(lambda v: p_from_chi2(v, df), m.group(2))
        if r:
            out.append(_judge("p from chi-square", "chi2(%s) = %s" % (m.group(1), m.group(2)), r[0], r[1],
                              _reported_p(t, m.end())))
    for m in _Z_RE.finditer(t):
        r = _range(p_from_z, m.group(1))
        if r:
            out.append(_judge("p from z", "z = %s" % m.group(1), r[0], r[1], _reported_p(t, m.end())))
    n_all = [int(x) for x in _N_RE.findall(t)]
    for m in _R_RE.finditer(t):
        n = (int(m.group(1)) + 2) if m.group(1) else (max(n_all) if n_all else None)
        if not n:
            continue
        r = _range(lambda v: p_from_r(min(v, 0.9999), n), m.group(2))
        if r:
            out.append(_judge("p from r and n", "r = %s with n = %d" % (m.group(2), n), r[0], r[1],
                              _reported_p(t, m.end())))
    # two means with their spread and the group size: does the claimed significance fit?
    pm = [(float(a), float(b), mm) for mm in _PM_RE.finditer(t) for a, b in [mm.groups()]]
    nper = _NPER_RE.search(t)
    if len(pm) >= 2 and (nper or len(n_all) >= 1):
        if nper:
            n1 = n2 = int(nper.group(1))
        elif len(n_all) >= 2:
            n1, n2 = n_all[0], n_all[1]
        else:
            n1 = n2 = max(n_all[0] // 2, 0)
        (m1, s1, _), (m2, s2, mm2) = pm[0], pm[1]
        sem = bool(_SEM_RE.search(t))
        if sem:
            s1, s2 = s1 * math.sqrt(max(n1, 1)), s2 * math.sqrt(max(n2, 1))
        w = welch(m1, s1, n1, m2, s2, n2) if min(n1, n2) >= 2 else None
        if w:
            tt, df, p, d = w
            j = _judge("p from two means", "%.4g ± %.4g vs %.4g ± %.4g (n = %d and %d, ± read as %s)"
                       % (m1, pm[0][1], m2, pm[1][1], n1, n2, "SEM" if sem else "SD"), p, p,
                       _reported_p(t, mm2.end(), 120))
            if d is not None:
                j["note"] += "; effect size d = %.2f" % d
            out.append(j)
    # an effect size with n: the p it implies (two equal groups)
    for m in _D_RE.finditer(t):
        if not n_all:
            break
        n = max(n_all)
        if n < 4:
            continue
        d = float(m.group(1))
        tt = d * math.sqrt(n / 4.0)
        p = p_from_t(tt, n - 2)
        out.append(_judge("p from effect size and n", "d = %s with n = %d (two equal groups)" % (m.group(1), n), p, p,
                          _reported_p(t, m.end())))
    # a percentage next to its counts
    for rx, order in ((_PCT_A, (0, 1, 2)), (_PCT_B, (1, 2, 0))):
        for m in rx.finditer(t):
            g = m.groups()
            a, b, pct_txt = int(g[order[0]]), int(g[order[1]]), g[order[2]]
            if b <= 0:
                continue
            real = 100.0 * a / b
            tol = 0.5 * 10 ** (-_decimals(pct_txt)) + 0.05
            ok = abs(real - float(pct_txt)) <= tol and a <= b
            out.append({"check": "percentage from counts", "ok": ok, "gross": (not ok) and abs(real - float(pct_txt)) > 5,
                        "note": "%d of %d is %.1f%%; the text says %s%% -- %s"
                                % (a, b, real, pct_txt, "fits" if ok else "does NOT fit")})
    out += sanity(t)
    return out


def sanity(text):
    """unit sanity: numbers that cannot be."""
    t = _plain_p(text)
    out = []
    for m in _PCT_GROUP.finditer(t):
        if float(m.group(1)) > 100.0:
            out.append({"check": "unit sanity", "ok": False, "gross": True,
                        "note": "%s%% of a group cannot be: more than all of it" % m.group(1)})
    for m in _TEMP_C.finditer(t):
        if float(m.group(1).replace(" ", "")) < -273.15:
            out.append({"check": "unit sanity", "ok": False, "gross": True,
                        "note": "%s °C is below absolute zero" % m.group(1)})
    for m in _TEMP_K.finditer(t):
        out.append({"check": "unit sanity", "ok": False, "gross": True,
                    "note": "%s K: a temperature in kelvin cannot be negative" % m.group(1)})
    for m in _PH.finditer(t):
        if float(m.group(1)) > 14.0:
            out.append({"check": "unit sanity", "ok": False, "gross": False,
                        "note": "pH %s is outside the 0-14 scale" % m.group(1)})
    if _PZERO.search(t):
        out.append({"check": "unit sanity", "ok": False, "gross": False,
                    "note": "a p-value is written as zero; a p-value is never exactly 0"})
    if _STAT_CTX.search(t):              # only where the text talks statistics: "P = 5 W" is a power, not a p-value
        for m in _P_NEAR.finditer(t):
            try:
                if m.group(0)[0] == "p" and 1.0 < float(m.group(2)) <= 2.0:
                    out.append({"check": "unit sanity", "ok": False, "gross": True, "note": "p above 1 cannot be"})
            except ValueError:
                pass
    return out


_MEAS_RE = re.compile(_NUM + r"\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)\s*(%|°\s?C|K\b|Hz\b|kHz\b|MHz\b|GHz\b|mV\b|V\b|mT\b|µT\b|nT\b|"
                      r"mg\b|g\b|kg\b|ml\b|mL\b|mm\b|cm\b|nm\b|m\b|days?\b|hours?\b|h\b|min\b|s\b)")


def measurements(text):
    """[(value, error, unit)] for every 'value ± error unit' in the text."""
    return [(float(a), float(b), re.sub(r"\s+", "", u).rstrip("s") if u not in ("s",) else u)
            for a, b, u in _MEAS_RE.findall(text or "")]


def compare_sources(text_a, text_b):
    """two sources that give the same kind of number (same unit) with errors: do they agree?
    Returns a list of {"ok", "note"} -- empty when there is nothing comparable."""
    out = []
    ma, mb = measurements(text_a), measurements(text_b)
    for va, ea, ua in ma:
        for vb, eb, ub in mb:
            if ua != ub:
                continue
            ok, z = agree(va, ea, vb, eb)
            out.append({"check": "two sources, same unit", "ok": ok, "gross": not ok and z > 5,
                        "note": "%g ± %g %s against %g ± %g %s: %s combined errors apart -- %s"
                                % (va, ea, ua, vb, eb, ub, z, "they agree" if ok else "they do NOT agree")})
    return out[:3]


def failed(checks):
    return [c for c in (checks or []) if c.get("ok") is False]


if __name__ == "__main__":
    import sys
    for c in check_text(" ".join(sys.argv[1:]) or
                        "The pyramid group improved, t(38) = 1.20, p < 0.01; 12 of 40 blades (45%) stayed sharp."):
        print(("OK   " if c["ok"] else "FAIL ") + c["check"] + ": " + c["note"])
