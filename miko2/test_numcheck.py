# -*- coding: utf-8 -*-
"""numcheck.py: p-values recomputed from reported statistics, a percentage checked against its counts, unit sanity.

Pure arithmetic, no network. Reference numbers are textbook two-sided critical values (three decimals), so they are
compared with a tolerance of 1e-3 on p; closed forms and cross-checks between two functions are compared tightly.
Run from the repo root:  python -m pytest -q miko2/test_numcheck.py
"""
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numcheck as N  # noqa: E402

TOL = 1e-3      # textbook critical values are rounded to three decimals


def _one(text):
    """the single check this text must produce."""
    out = N.check_text(text)
    assert len(out) == 1, out
    return out[0]


def _flags(check):
    return check["ok"], check["gross"]


# ---------------------------------------------------------------- the distributions
def test_p_from_z_textbook():
    assert N.p_from_z(1.96) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_z(2.576) == pytest.approx(0.01, abs=TOL)
    assert N.p_from_z(1.645) == pytest.approx(0.10, abs=TOL)
    assert N.p_from_z(0) == pytest.approx(1.0)
    assert N.p_from_z(-1.96) == pytest.approx(N.p_from_z(1.96))       # two-sided: the sign does not matter


def test_p_from_t_textbook():
    assert N.p_from_t(2.086, 20) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_t(2.228, 10) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_t(12.706, 1) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_t(63.657, 1) == pytest.approx(0.01, abs=TOL)      # heavy tail at one degree of freedom
    assert N.p_from_t(0, 10) == pytest.approx(1.0)
    assert N.p_from_t(-2.086, 20) == pytest.approx(N.p_from_t(2.086, 20))
    assert N.p_from_t(1.96, 1_000_000) == pytest.approx(N.p_from_z(1.96), abs=1e-4)    # t becomes z as df grows
    assert N.p_from_t(2.0, 0) is None and N.p_from_t(2.0, -3) is None  # no degrees of freedom, no p


def test_p_from_chi2_textbook():
    assert N.p_from_chi2(3.841, 1) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_chi2(6.635, 1) == pytest.approx(0.01, abs=TOL)
    assert N.p_from_chi2(5.991, 2) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_chi2(9.488, 4) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_chi2(2 * math.log(10), 2) == pytest.approx(0.1)   # df = 2 has the closed form exp(-x / 2)
    assert N.p_from_chi2(0, 3) == pytest.approx(1.0)
    assert N.p_from_chi2(-1, 3) is None and N.p_from_chi2(1, 0) is None


def test_p_from_f_textbook():
    assert N.p_from_f(4.351, 1, 20) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_f(3.316, 2, 30) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_f(3.885, 2, 12) == pytest.approx(0.05, abs=TOL)
    assert N.p_from_f(2.5 ** 2, 1, 14) == pytest.approx(N.p_from_t(2.5, 14))    # F(1, df) is t squared
    assert N.p_from_f(0, 2, 30) == pytest.approx(1.0)
    assert N.p_from_f(-1, 2, 30) is None and N.p_from_f(1, 0, 30) is None and N.p_from_f(1, 2, 0) is None


def test_p_from_r_textbook_and_guards():
    assert N.p_from_r(0.381, 27) == pytest.approx(0.05, abs=TOL)      # critical r at 25 degrees of freedom
    assert N.p_from_r(0.632, 10) == pytest.approx(0.05, abs=TOL)      # ... and at 8
    assert N.p_from_r(-0.381, 27) == pytest.approx(N.p_from_r(0.381, 27))
    assert N.p_from_r(0, 10) == pytest.approx(1.0)
    assert N.p_from_r(1.0, 10) is None and N.p_from_r(0.5, 2) is None  # r = 1 and n <= 2 cannot be tested


def test_betai_and_gammq_closed_forms():
    for x in (0.3, 0.8):                                              # both sides of the evaluation switch
        assert N.betai(1, 1, x) == pytest.approx(x)
    assert N.betai(2, 3, 0.5) == pytest.approx(11 / 16)               # a small binomial sum
    assert N.betai(2, 3, 0.2) + N.betai(3, 2, 0.8) == pytest.approx(1.0)    # I_x(a, b) = 1 - I_(1-x)(b, a)
    assert N.betai(2, 3, 0) == 0.0 and N.betai(2, 3, 1) == 1.0
    for x in (0.5, 3.0):                                              # the series and the continued fraction
        assert N.gammq(1, x) == pytest.approx(math.exp(-x))
    assert N.gammq(1, 0) == 1.0


def test_welch_known_values():
    t, df, p, d = N.welch(10, 2, 30, 10, 2, 30)                       # the same means: nothing to see
    assert (t, p, d) == pytest.approx((0.0, 1.0, 0.0))
    t, df, p, d = N.welch(12, 2, 30, 10, 2, 30)                       # equal n and SD: df = n1 + n2 - 2, d = 1
    assert t == pytest.approx(3.873, abs=1e-3) and df == pytest.approx(58.0) and d == pytest.approx(1.0)
    assert p == pytest.approx(2.76e-4, abs=1e-5)
    # unequal n and SD, same as scipy.stats.ttest_ind_from_stats(..., equal_var=False): Welch-Satterthwaite df
    t, df, p, d = N.welch(10, 2, 10, 8, 4, 40)
    assert t == pytest.approx(2.236, abs=1e-3) and df == pytest.approx(29.25, abs=1e-2)
    assert p == pytest.approx(0.0331, abs=1e-4) and d == pytest.approx(0.539, abs=1e-3)
    swapped = N.welch(8, 4, 40, 10, 2, 10)                            # swapping the groups flips t, keeps p
    assert swapped[0] == pytest.approx(-t) and swapped[2] == pytest.approx(p)


def test_welch_refuses_what_it_cannot_judge():
    assert N.welch(12, 2, 1, 10, 2, 30) is None        # a group of one has no spread
    assert N.welch(12, -1, 5, 10, 2, 5) is None        # a negative SD
    assert N.welch(12, 0, 5, 10, 0, 5) is None         # no spread at all


def test_agree_within_k_combined_errors():
    assert N.agree(10, 1, 11, 1) == (True, 0.71)                      # 1 / sqrt(2) errors apart
    assert N.agree(10, 1, 15, 1) == (False, 3.54)
    assert N.agree(0, 3, 10, 4) == (True, 2.0)                        # combined error 5: exactly k = 2 still agrees
    assert N.agree(0, 3, 10.5, 4) == (False, 2.1)
    assert N.agree(1, 1, 5, 1, k=3) == (True, 2.83)                   # a looser k
    assert N.agree(10, 0, 10, 0) == (True, 0.0)                       # no error bars: only equality agrees
    assert N.agree(10, 0, 11, 0) == (False, math.inf)


# ---------------------------------------------------------------- check_text: a statistic and its p
def test_check_text_t_consistent_in_every_spelling():
    c = _one("The groups differed, t(20) = 2.09, p = 0.05.")
    assert (c["check"], c["ok"], c["gross"]) == ("p from t", True, False)
    for text in ("t(20) = 2.09, p = .05", "t(20) = 2.09, p-value = 0.05", "t(20) = 2.09, P = 0.05",
                 "t(20) = 2.09, p < 0.05", "t(20) = 2.09, p <= 0.05", "t(20) = 2.09, p ≤ 0.05",
                 "t(20) = -2.09, p = 0.05", "t(38) = 1.20, p > 0.05", "t(38) = 1.20, p = 0.24",
                 "t(5) = 2.571, p = 0.05"):                          # df 5 is steep: a wrong df would not fit
        assert _one(text)["ok"] is True, text
    # borderline: the rounding of 2.09 allows p just under and just over 0.05, so both claims get the benefit
    assert _one("t(20) = 2.09, p > 0.05")["ok"] is True
    assert _one("t(6) = 2.571, p = 0.05")["ok"] is False             # the same t at df 6 is p = 0.042


def test_check_text_t_inconsistent_flips_the_conclusion():
    c = _one("The pyramid group improved, t(38) = 1.20, p < 0.01.")    # recomputed p is 0.238
    assert _flags(c) == (False, True)
    assert "0.238" in c["note"]                                       # the note carries the recomputed p
    assert _flags(_one("The groups differed, t(38) = 3.50, p > 0.05.")) == (False, True)   # the other way round


def test_check_text_statistic_without_p_or_parsable_input_is_not_judged():
    c = _one("The groups differed, t(38) = 1.20.")
    assert _flags(c) == (True, False) and "0.238" in c["note"]        # nothing to contradict: the p is just shown
    assert N.check_text("r = .90, p = 0.5") == []                     # r without any n: skipped, not judged
    assert N.check_text("t(0) = 2.0, p = 0.05") == []                 # zero degrees of freedom: skipped
    assert N.check_text("d = 0.80, n = 3, p < 0.001") == []           # too few for an effect-size test
    assert N.check_text("") == [] and N.check_text(None) == [] and N.check_text("no numbers at all") == []


def test_check_text_z():
    assert _one("z = 1.96, p = 0.05")["check"] == "p from z"
    assert _one("Z = 1.96, p < 0.05")["ok"] is True
    assert _one("z = 0.50, p > 0.05")["ok"] is True
    assert _flags(_one("z = 1.96, p < 0.001")) == (False, False)      # recomputed 0.05: wrong, still 'significant'
    assert _flags(_one("z = 5.00, p = 0.5")) == (False, True)         # significant said not significant


def test_check_text_chi_square():
    c = _one("chi2(1) = 3.84, p = 0.05")
    assert (c["check"], c["ok"]) == ("p from chi-square", True)
    assert _one("χ²(1, N = 100) = 3.84, p = 0.05")["ok"] is True      # the sample size inside the brackets is fine
    assert _one("chi-square(1) = 10.83, p = 0.001")["ok"] is True
    assert _flags(_one("chi2(2) = 0.50, p < 0.001")) == (False, True)


def test_check_text_f():
    c = _one("F(1, 20) = 4.35, p = 0.05")
    assert (c["check"], c["ok"]) == ("p from F", True)
    assert _one("F(2, 30) = 3.32, p = 0.05")["ok"] is True
    assert _flags(_one("F(1, 20) = 0.10, p < 0.001")) == (False, True)


def test_check_text_correlation_takes_n_from_df_or_from_the_text():
    assert _one("r(25) = .381, p = 0.05")["ok"] is True               # n = df + 2 = 27
    assert _one("r(25) = .45, p = 0.019")["ok"] is True               # 0.0186 on 27 pairs (0.021 on 26, 0.016 on 28)
    assert _one("r = .45, n = 27, p = 0.019")["ok"] is True
    assert _one("r = .45, n = 26, p = 0.019")["ok"] is False
    c = _one("r = .90, n = 10, p = 0.5")                              # r = .90 on ten pairs is p = 0.0004
    assert (c["check"], _flags(c)) == ("p from r and n", (False, True))


# ---------------------------------------------------------------- check_text: counts, means, effect sizes
def test_check_text_percentage_that_matches_its_counts():
    for text in ("12 of 40 blades (30%) stayed sharp.", "30% (12/40) stayed sharp", "30% (12 of 40) stayed sharp",
                 "8 out of 20 patients (40%)", "12/40 samples (30.0%)", "1 of 3 patients (33%)"):
        c = _one(text)
        assert (c["check"], c["ok"], c["gross"]) == ("percentage from counts", True, False), text


def test_check_text_percentage_that_does_not_match():
    assert _flags(_one("12 of 40 blades (45%) stayed sharp.")) == (False, True)     # 30% said 45%: a flip
    assert _flags(_one("45% (12 of 40) stayed sharp")) == (False, True)
    assert _flags(_one("1 of 3 patients (34%)")) == (False, False)                  # 33.3% said 34%: a slip
    assert _one("50 of 40 blades (125%) stayed sharp.")["ok"] is False              # a part cannot exceed the whole


def test_check_text_two_means_reads_plus_minus_as_sd_unless_it_says_sem():
    sd = "Treated 10.0 ± 0.5 vs control 8.0 ± 0.5 (n = 30 per group), p < 0.001"
    c = _one(sd)                                                      # as SD, two points apart is enormous
    assert (c["check"], c["ok"]) == ("p from two means", True)
    assert _flags(_one(sd.replace("(n =", "(SEM; n ="))) == (False, False)   # as SEM the p is 0.0064: not < 0.001
    assert _one(sd.replace("(n =", "(SEM; n =").replace("0.001", "0.01"))["ok"] is True
    flip = _one("Treated 10.0 ± 2.0 vs control 9.9 ± 2.0 (n = 30 per group), p < 0.001")   # real p is 0.85
    assert _flags(flip) == (False, True)
    assert N.check_text("Treated 10.0 ± 0.5 vs control 8.0 ± 0.5, p < 0.001") == []        # no group size: skipped


def test_check_text_effect_size_with_n():
    c = _one("Cohen's d = 0.10, n = 40, p < 0.001")                   # d = 0.1 on 40 people is p = 0.75
    assert (c["check"], _flags(c)) == ("p from effect size and n", (False, True))
    assert _one("d = 0.80, n = 40, p = 0.016")["ok"] is True          # recomputed 0.0157


def test_check_text_collects_every_check_and_failed_keeps_only_the_wrong_ones():
    out = N.check_text("The pyramid group improved, t(38) = 1.20, p < 0.01; 12 of 40 blades (45%) stayed sharp.")
    assert sorted(c["check"] for c in out) == ["p from t", "percentage from counts"]
    assert N.failed(out) == out
    assert N.failed(out + [{"check": "x", "ok": True}, {"check": "y", "ok": None}]) == out    # None = not judged
    assert N.failed([]) == [] and N.failed(None) == []


# ---------------------------------------------------------------- unit sanity, measurements, two sources
def test_sanity_flags_numbers_that_cannot_be():
    impossible = {"150% of participants improved": True, "100.5% of the participants": True,
                  "cooled to -300 °C": True, "at -5 K": True,
                  "pH 15 was measured": False, "p = 0.00": False}      # text -> gross (does it flip a conclusion?)
    for text, gross in impossible.items():
        out = N.sanity(text)
        assert len(out) == 1 and out[0]["check"] == "unit sanity", text
        assert (out[0]["ok"], out[0]["gross"]) == (False, gross), text
    for text in ("100% of participants improved", "99.5% of the patients", "cooled to -273.15 °C", "at -40 °C",
                 "at 5 K", "pH of 7.4", "pH = 14", "p < 0.001", "p = 0.0001"):
        assert N.sanity(text) == [], text
    assert N.sanity("") == [] and N.sanity(None) == []
    assert N.failed(N.check_text("150% of participants improved"))    # check_text runs the sanity rules too


def test_measurements_read_value_error_unit():
    assert N.measurements("Tc = 9.2 ± 0.1 K") == [(9.2, 0.1, "K")]
    assert N.measurements("T 10.5 +/- 0.3 °C") == [(10.5, 0.3, "°C")]
    assert N.measurements("7.0 ± 0.5 mm and 3 ± 1 s") == [(7.0, 0.5, "mm"), (3.0, 1.0, "s")]
    assert N.measurements("10 ± 2 %") == [(10.0, 2.0, "%")]
    assert N.measurements("-5 ± 1 °C") == [(-5.0, 1.0, "°C")]
    assert N.measurements("takes 3 ± 1 days") == [(3.0, 1.0, "day")]  # plural folded, so days and day compare
    assert N.measurements("no numbers here") == [] and N.measurements(None) == []


def test_compare_sources_same_unit_only():
    agree = N.compare_sources("Tc = 9.2 ± 0.1 K", "Tc was 9.25 ± 0.05 K")
    assert len(agree) == 1 and agree[0]["ok"] is True and agree[0]["check"] == "two sources, same unit"
    far = N.compare_sources("Tc = 9.2 ± 0.1 K", "Tc was 7.0 ± 0.1 K")            # 15 combined errors apart
    assert (far[0]["ok"], far[0]["gross"]) == (False, True)
    near = N.compare_sources("5 ± 1 mm", "9 ± 1 mm")                            # 2.8 errors apart: not > 5
    assert (near[0]["ok"], near[0]["gross"]) == (False, False)
    assert N.compare_sources("Tc = 9.2 ± 0.1 K", "Tc was 9.2 ± 0.1 mm") == []   # different units: not comparable
    assert N.compare_sources("3 ± 1 days", "4 ± 1 day")[0]["ok"] is True
    assert N.compare_sources("", None) == []
    many = N.compare_sources("1 ± 0.1 mm; 2 ± 0.1 mm", "1 ± 0.1 mm; 2 ± 0.1 mm; 3 ± 0.1 mm")
    assert len(many) == 3                                                       # six pairs, at most three reported
