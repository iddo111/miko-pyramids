# -*- coding: utf-8 -*-
"""Tests of evidence.py (MIKO's statistical evidence grader). Every sentence below is one she met, or the kind
she meets, on 05.12.2026; the expected grade is what a careful reader would give it. No network, no model."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evidence as EV  # noqa: E402


def g(sentence, scope="page", context=None, meta=None):
    return EV.grade_claim(sentence, context if context is not None else sentence, scope, meta or {})


# ---------------------------------------------------------------- the ladder
def test_definition_is_background_not_a_claim_against():
    ev = g("Pyramid power is the pseudoscientific belief that pyramids can preserve foods and sharpen razor blades.")
    assert ev["grade"] == "background" and "polarity" not in ev and "hearsay" not in ev
    assert g("A straight razor is a razor with a blade that can fold into its handle.")["grade"] == "background"


def test_a_size_is_not_a_sample():
    assert g("The 5/8 inch blade is the most common size for a straight razor.")["grade"] == "background"
    assert g("A set of seven razors was sold in a box.")["grade"] == "background"
    assert g("Three day old seedlings were placed under the pyramid.")["grade"] == "background"
    assert EV.sample_size("a 6 inch blade")[0] is None
    assert EV.sample_size("In 1977 subjects were tested")[0] is None      # a year, not 1977 subjects
    assert EV.sample_size("two layered biosensors")[0] is None            # a small number word is not a sample


def test_say_so_is_an_anecdote_with_its_owner():
    ev = g("Bovis claimed that a pyramid of the same proportions mummified dead cats.")
    assert ev["grade"] == "anecdote" and ev["owner"] == "Bovis"
    ev = g("According to Flanagan, pyramids generate energy that preserves food.")
    assert ev["grade"] == "anecdote" and ev["owner"] == "Flanagan"
    ev = g("Proponents claim milk stays fresh longer under a pyramid than in a box.")
    assert ev["grade"] == "anecdote" and ev.get("hearsay") is True       # nobody is named
    # the law of reflection is nobody's say-so
    assert g("According to the law of reflection, a curved surface focuses incoming waves.")["grade"] == "background"


def test_a_common_noun_is_not_an_owner():
    assert EV.owner_of("Believers reported that controlled experiments showed an effect.") is None
    assert EV.owner_of("Seedlings showed faster growth under the pyramid.") is None
    assert EV.owner_of("MythBusters tested pyramid power in 2005.") == "MythBusters"


def test_uncontrolled_controlled_blinded():
    ev = g("MythBusters tested pyramid power in 2005 and found no effect on razor blades, food or flowers.")
    assert (ev["grade"], ev["polarity"]) == ("uncontrolled", "against")
    ev = g("Blades kept under the pyramid were no sharper than blades kept under a cube.")
    assert (ev["grade"], ev["polarity"]) == ("controlled", "against")
    ev = g("Twenty seedlings grew faster under the pyramid than under the box.")
    assert (ev["grade"], ev["polarity"], ev["n"]) == ("controlled", "for", 20)
    ev = g("In a blind test, 15 volunteers could not tell which razor blades had been kept under the pyramid.")
    assert (ev["grade"], ev["polarity"], ev["n"]) == ("blinded", "against", 15)
    ev = g("In a controlled test of 20 razor blades kept under a pyramid and 20 under a cube, edge sharpness did "
           "not differ (p = 0.41).")
    assert (ev["grade"], ev["polarity"], ev["p"], ev["sig"]) == ("controlled", "against", 0.41, False)


def test_a_page_sentence_is_graded_on_its_own_words_only():
    # the neighbour sentence is about another, double-blind study: its design must not leak in
    page = ("In 2005, an episode of MythBusters tested pyramid power and found no effect on razor blade sharpness. "
            "In a double-blind trial with 40 participants, the pyramid group did not differ from the cube group.")
    ev = g("In 2005, an episode of MythBusters tested pyramid power and found no effect on razor blade sharpness.",
           "page", page)
    assert ev["grade"] == "uncontrolled"


def test_a_paper_lends_its_design_to_its_result_sentences():
    abstract = ("Sixty patients were randomly assigned to qigong or a waiting list. "
                "Pain decreased significantly in the qigong group compared with controls (p < 0.01).")
    ev = g("Pain decreased significantly in the qigong group compared with controls (p < 0.01).", "work", abstract)
    assert (ev["grade"], ev["n"], ev["p"], ev["polarity"]) == ("controlled", 60, 0.01, "for")
    assert "randomised" in ev["tags"]


def test_the_library_label_of_a_trial_counts_as_its_design():
    s = "Pain was lower after treatment than before (p = 0.03)."
    assert g(s, "work", s)["grade"] == "uncontrolled"
    ev = g(s, "work", s, {"type": "Journal Article; Randomized Controlled Trial"})
    assert ev["grade"] == "controlled" and "randomised" in ev["tags"]


def test_participants_reported_is_a_result_not_hearsay():
    s = "Students under pyramids reported less stress than controls, but the difference was not significant."
    ev = g(s, "work", s)
    assert (ev["grade"], ev["polarity"], ev["sig"]) == ("controlled", "against", False)


def test_a_plan_is_not_a_result():
    s = "Sharpness will be measured after 30 days in 40 blades under a pyramid and 40 under a cube."
    ev = g(s, "work", s)
    assert ev["grade"] == "theory" and "a plan, not run" in ev["tags"]


def test_retracted_and_question():
    assert "RETRACTED" in g("The pyramid group improved (p < 0.01).", "work", None, {"retracted": True})["tags"]
    assert g("Did the pyramid group improve significantly (p < 0.01)?")["grade"] == "background"


# ---------------------------------------------------------------- p-values and significance
def test_p_values_plain_and_powers_of_ten():
    assert EV.p_values("the groups differed (p < 0.01)") == (0.01, True)
    assert EV.p_values("no difference was seen (p = 0.18)") == (0.18, False)
    p, sig = EV.p_values("p = 1.8 × 10−3 was obtained")            # was read as p = 1.8 on a real paper page
    assert abs(p - 0.0018) < 1e-9 and sig is True
    p, sig = EV.p_values("the effect was detected (p = 6.0 x 10-4; Welch's t-test)")
    assert abs(p - 0.0006) < 1e-9 and sig is True
    assert EV.plain_p("p < 2e-5")[:12] == "p < 0.00002"


def test_everyday_significantly_is_not_statistics():
    s = "Estimates significantly narrowed in the 20th century, most being within 250 years of each other."
    f = EV.features(s)
    assert "sig" not in f and "polarity" not in f
    assert g(s)["grade"] == "background"


def test_significance_that_did_not_come():
    s = "However, a statistically significant difference could not be obtained (p = 0.18)."
    ev = g(s, "work", s)
    assert (ev["polarity"], ev["sig"], ev["p"]) == ("against", False, 0.18)
    s = "The number of data was n = 468, but we expected that statistical significance would appear with more data."
    ev = g(s, "work", s)
    assert ev["polarity"] == "against" and ev["sig"] is False


def test_comparatives_and_their_negation():
    assert EV.polarity_of("The milk under the pyramid stayed fresh longer than the milk in the box.") == "for"
    assert EV.polarity_of("Seedlings under the pyramid did not grow faster than those under the cube.") == "against"
    assert EV.polarity_of("There were more than 20 patients in the trial.") is None


# ---------------------------------------------------------------- the causal part and the tag
def test_confounders_for_a_sharpness_test():
    named, missing = EV.confounders("Twenty blades from a single batch were kept under a pyramid or a cube and "
                                    "scored blind under a microscope.", "sharpness")
    assert "same-volume control of another shape" in named and "blind assessment" in named
    assert "humidity / rust" in missing
    assert EV.causal_line({"grade": "anecdote"}) == ""            # only experiments get the line


def test_tag_reads_like_a_label():
    ev = g("In a controlled test of 20 razor blades kept under a pyramid and 20 under a cube, edge sharpness did "
           "not differ (p = 0.41).")
    t = EV.tag(ev, {"authors": ["A. Tester", "B. Other"], "year": 2020})
    assert t.startswith("[controlled | n=20 | p=0.41 | against the claim") and "A. Tester et al. 2020" in t
    assert "not verified" in EV.tag({"grade": "anecdote"}, None, verified=False)


# ---------------------------------------------------------------- belief (odds-form Bayes)
def test_belief_moves_with_measurements_only():
    b = EV.belief([{"grade": "anecdote", "polarity": "against", "label": "an encyclopedia's say-so"}])
    assert b["posterior"] == 0.5 and b["n_for"] == b["n_against"] == 0
    assert "no number" in EV.belief_line(b)
    b = EV.belief([{"grade": "controlled", "polarity": "against", "label": "x"}])
    assert b["posterior"] == 0.25 and b["n_against"] == 1
    b = EV.belief([{"grade": "controlled", "polarity": "against"}, {"grade": "controlled", "polarity": "for"}])
    assert b["posterior"] == 0.5


def test_belief_trusts_the_same_group_less_and_counts_it_once():
    one = EV.belief([{"grade": "controlled", "polarity": "for"}])
    two = EV.belief([{"grade": "controlled", "polarity": "for"},
                     {"grade": "controlled", "polarity": "for", "same_group": True}])
    indep = EV.belief([{"grade": "controlled", "polarity": "for"}, {"grade": "controlled", "polarity": "for"}])
    assert one["posterior"] < two["posterior"] < indep["posterior"]
    assert two["n_for"] == 1 and indep["n_for"] == 2
    assert EV.belief([{"grade": "blinded", "polarity": "for", "retracted": True}])["posterior"] == 0.5


# ---------------------------------------------------------------- one study, one kind of outcome
def test_a_paper_is_about_the_kind_of_thing_it_names_most():
    abstract = ("We used cucumber sections as biosensors and measured the gas emitted by the biosensors at the apex "
                "and at a calibration control point. The biosensors showed a significant difference (p < 0.01). "
                "The effect on the biosensors changed when the test subject went from a sleep state to an awake state.")
    assert EV.dominant_outcome(abstract) == "biosensor"
    ev = g("A change was detected during the transition from a sleep state to an awake state (p < 0.01).",
           "work", abstract)
    assert ev["outcome"] == "biosensor"                     # not 'health' because one sentence says 'sleep'
    assert EV.dominant_outcome("Razor blades, milk, seeds and plants were all said to be affected.") is None
    # a web page talks about many things: the sentence keeps its own kind
    assert g("Seedlings under the pyramid grew faster than seedlings under the box.", "page", abstract)["outcome"] == "growth"


def test_potential_power_is_a_name_not_a_hedge():
    s = "The presence of the potential power of the pyramidal structure was demonstrated with 1% significance."
    assert "hedged" not in (g(s, "work", s).get("tags") or [])
    s = "Pyramids may improve sleep, and this has the potential to help patients (p = 0.04)."
    assert "hedged" in (g(s, "work", s).get("tags") or [])


# ---------------------------------------------------------------- the cloud's first graded finding (05.12.2026)
def test_a_named_owner_who_believes_it_is_on_the_for_side():
    ev = g("Golod believes that the pyramid shape channels Earth's magnetic fields and creates positive energy "
           "fields that can be harnessed and controlled for man's use.")
    assert (ev["grade"], ev["owner"], ev["polarity"]) == ("anecdote", "Golod", "for") and "hearsay" not in ev
    ev = g("Bovis claimed that a pyramid of the same proportions mummified dead cats.")
    assert ev["polarity"] == "for"
    ev = g("Randi said that the pyramid claims are nonsense.")
    assert ev.get("polarity") != "for"


def test_the_word_folklore_is_not_a_say_so():
    s = ("It then focuses on Elena Polenova's concept of children's book illustrations, which reflected her "
         "profound knowledge of Russian crafts and folklore.")
    assert g(s, "work", s)["grade"] == "background"
    assert g("According to legend, the pyramid kept the pharaoh's food fresh.")["grade"] == "anecdote"


def test_an_enzyme_under_a_microscope_is_its_own_kind_of_outcome():
    """05.12.2026: an AFM study of an enzyme near a pyramid was filed as 'biosensor' and counted as an independent
    repeat of a cucumber-gas experiment. It is another measurement."""
    s = ("By AFM, we have revealed an increase in the relative content of HRP oligomers adsorbed onto mica "
         "substrates after the incubation of the HRP solutions below the apex in comparison with the control "
         "HRP solution.")
    assert EV.outcome_of(s) == "enzyme"
    assert EV.outcome_of("The pyramid effects on the biosensors were significant.") == "biosensor"
    assert EV.outcome_of("The CHRPS index rose.") is None                         # HRP only as a whole word
    ev = EV.grade_claim(s, s, "work", {})
    assert ev["outcome"] == "enzyme" and "same-volume control of another shape" in ev["conf_missing"]
    assert "a control sample away from the object" in ev["conf_named"]
