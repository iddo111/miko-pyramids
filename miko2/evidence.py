# -*- coding: utf-8 -*-
"""evidence.py -- MIKO's statistical evidence grader (05.12.2026).

Iddo 05.12.2026 08:33: "תפעיל את פייבל מקס על מיקו, תקן אותו, לעשות אותו חכם באמת" + "תוסיף לו, יש AI סטטיסטי".

Vanilla: regular expressions, a rule ladder, odds-form Bayes with HAND-SET likelihood ratios, a
         confounder checklist per outcome type (the causal part).
Novel:   nothing in this file. It is classical statistics, wired into MIKO so that every sentence she keeps
         gets an EVIDENCE GRADE (how strong is the experiment behind it), not only "true to its page".

Grades, weakest to strongest:
  background    true to the page, no evidence in it (a definition, history, a title)
  theory        a model, a simulation, a proposal, a protocol -- nothing was measured
  anecdote      someone reports or claims an effect, no data
  uncontrolled  something was measured, no control group named
  controlled    a control / placebo / sham / comparison group, or random assignment
  blinded       controlled and blind (single / double)
  replicated    an independent group repeated it, or a meta-analysis / systematic review pooled trials

Honest limits: a regex reads words, not meaning. "controlled" means the text NAMES a control, not that the
control was good. The belief number uses hand-set weights (LR below); it is a rule of thumb, never a
meta-analysis. stdlib only. Rollback: delete this file and restore door_search.py.bak-smart-20261205.
"""
import math
import re

GRADES = ("background", "theory", "anecdote", "uncontrolled", "controlled", "blinded", "replicated")
RANK = {g: i for i, g in enumerate(GRADES)}
EVIDENCE_FROM = RANK["anecdote"]          # grades from here up are shown as evidence
EMPIRICAL_FROM = RANK["uncontrolled"]     # grades from here up carry a measurement

# how much one independent study of this grade moves the odds that the claimed effect is real.
# Hand-set (a rule of thumb): a say-so moves nothing (only a measurement counts), a replicated result moves most.
LR = {"background": 1.0, "theory": 1.0, "anecdote": 1.0, "uncontrolled": 1.5,
      "controlled": 3.0, "blinded": 5.0, "replicated": 8.0}

_NUM_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
              "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}
_UNIT_N = (r"(?:participants?|subjects?|patients?|volunteers?|students?|people|persons?|adults?|children|"
           r"women|men|males?|females?|rats?|mice|animals?|rabbits?|dogs?|pigs?|chicks?|fish|plants?|seeds?|"
           r"seedlings?|samples?|specimens?|blades?|razors?|eggs?|cases?|individuals?|respondents?|healers?|"
           r"practitioners?|cultures?|replicates?|measurements?|sessions?|households?|workers?|athletes?|"
           r"infants?|newborns?|pairs?|trees?|flowers?|tomatoes|leaves|tubes|flasks|dishes|plates|biosensors?)")
_K_UNIT = r"(?:studies|trials|RCTs|experiments|papers|articles|publications|reports)"
_N_EQ_RE = re.compile(r"(?<![A-Za-z])[nN]\s*=\s*(\d{1,6})\b")
# a number in front of a unit of measure is a size, not a count: "a 6 inch blade", "5/8 inch blades", "3 day old plants"
_NOT_COUNT = (r"inch(?:es)?|mm|cm|km|kg|mg|ml|m|g|l|years?|yrs?|days?|weeks?|months?|hours?|hrs?|min(?:ute)?s?|"
              r"sec(?:ond)?s?|percent|degrees?|foot|feet|ft|met(?:er|re)s?|times|fold|k?hz|volts?|watts?|grams?|"
              r"lit(?:er|re)s?")
_N_UNIT_RE = re.compile(r"(?<![\w.,%/-])(\d{1,3}(?:,\d{3})+|\d{1,6})(?!\s*%|\.\d|,\d|/\d)\s+"
                        r"(?:(?!(?:and|or|of|in|to|" + _NOT_COUNT + r")\b)[A-Za-z-]+\s+){0,4}?" + _UNIT_N + r"\b", re.I)
_N_WORD_RE = re.compile(r"\b(" + "|".join(_NUM_WORDS) + r")\s+(?:(?!(?:and|or|of|" + _NOT_COUNT + r")\b)[A-Za-z-]+\s+){0,3}?"
                        + _UNIT_N + r"\b", re.I)
_K_RE = re.compile(r"(?<![\w.,%/-])(\d{1,4})\s+(?:[A-Za-z-]+\s+){0,3}?" + _K_UNIT + r"\b", re.I)
_YEAR_CTX_RE = re.compile(r"\b(?:in|since|during|from|by|until|after|before|circa|early|late|the)\s*$", re.I)

_CONTROL_NO_RE = re.compile(r"\b(?:no|without(?: an?y?)?|lack(?:ed|ing|s)?(?: of)?(?: an?y?)?|absence of(?: an?y?)?)\s+"
                            r"(?:proper |adequate |appropriate )?(?:controls?|control groups?|comparison groups?)\b|"
                            r"\buncontrolled\b|\bnot controlled\b", re.I)
_CONTROL_RE = re.compile(r"\bcontrol(?:s|led)?\b(?!\s+(?:of|over|system|theory|unit|panel|signal|scheme))|\bplacebo\b|"
                         r"\bsham\b|\buntreated\b|\bcomparison groups?\b|\bcompared (?:with|to) (?:an? |the )?(?:identical|"
                         r"same|similar|non-|cub|box|square|ordinary|normal|standard|conventional|usual)|"
                         r"\bwait(?:ing)?[- ]list\b|\bcrossover\b|\bcross-over\b|"
                         r"\bthan (?:\w+ ){0,4}?(?:box(?:es)?|cub(?:e|es|oid)|controls?|placebo|untreated)\b", re.I)
_COMPARATIVE = r"(?:faster|slower|longer|shorter|sharper|duller|fresher|better|worse|taller|larger|smaller|heavier|" \
               r"lighter|greater|higher|lower|more|less|fewer)"
_BLIND_NO_RE = re.compile(r"\b(?:not|non|un)[- ]?blind(?:ed)?\b|\bopen[- ]label\b|\bunblinded\b", re.I)
_BLIND_RE = re.compile(r"\b(?:double|single|triple)[- ]blind(?:ed|ing)?\b|\bblind(?:ed|ly)\b|\bblind (?:test|trial|study|"
                       r"experiment|protocol|condition|assess|evaluat|scor|cod|rat|to)|\bmasked\b", re.I)
_RANDOM_RE = re.compile(r"\brandomi[sz]ed\b|\brandomly (?:assigned|allocated|divided|selected|distributed|chosen|placed)|"
                        r"\brandom (?:assignment|allocation)\b|\bRCTs?\b", re.I)
_P_RE = re.compile(r"(?<![A-Za-z])[pP]\s*(?:-?\s*values?)?\s*(?:of\s*)?(<=|>=|=<|<|>|=|≤|≥)\s*"
                   r"(0?\.\d+|1(?:\.0+)?|0)(?!\d)")
_SIGLEVEL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:level of\s+)?significance|"
                          r"\bat the\s+(\d+(?:\.\d+)?)\s*%\s*(?:significance\s+)?level", re.I)
_SIG_NO_RE = re.compile(r"\b(?:not|no|non|without|lack of|absence of)[- ]?(?:a |any |statistically |a statistically |"
                        r"exhibit |show |find |have )?significan|\binsignifican|"
                        r"\bdid not reach (?:statistical )?significance|\bn\.s\.|"
                        # "a significant difference could not be obtained", "significance would appear with more data"
                        r"\bsignifican(?:t|ce) (?:\w+ ){0,3}?(?:could not|was not|were not|did not|has not|have not|"
                        r"cannot|would)\b", re.I)
# statistical significance, not the everyday word ("estimates significantly narrowed in the 20th century")
_SIG_WORDS = (r"higher|lower|more|less|greater|smaller|larger|better|worse|increased?|decreased?|reduced?|improved?|"
              r"different|differed|longer|shorter|faster|slower|enhanced?|inhibited|delayed|prolonged|affected|"
              r"changed|correlated|associated|elevated|raised|lowered|accelerated|suppressed")
_SIG_RE = re.compile(
    r"\bstatistical(?:ly)? significan(?:t|ce)\b|\bsignificance\b|"
    r"\bsignifican(?:t|ce) (?:\w+ ){0,2}?(?:differences?|effects?|increase|decrease|improvements?|reductions?|changes?|"
    r"correlations?|associations?|interactions?|levels?|results?|at\b|\()|"
    r"\b(?:highly |very )?significantly (?:\w+ )?(?:" + _SIG_WORDS + r")\b|"
    r"\b(?:" + _SIG_WORDS + r"|rose|fell|dropped|declined|grew) significantly\b|"
    r"\b(?:was|were|is|are|reached|remained|proved) (?:\w+ )?significant\b", re.I)
_CI_RE = re.compile(r"\b9[059]\s*%\s*(?:CI|confidence)|\bconfidence intervals?\b", re.I)
_EFFECT_RE = re.compile(r"\bCohen'?s?\s*d\b|\beffect sizes?\b|\b(?:odds|risk|hazard) ratios?\b|"
                        r"\b(?:OR|RR|HR|SMD|MD)\s*[=:]\s*-?\d|\bstandardi[sz]ed mean difference|\bmean difference\b|"
                        r"\b\d+(?:\.\d+)?\s*-?\s*fold\b|\bby\s+\d+(?:\.\d+)?\s*%|"
                        r"\b\d+(?:\.\d+)?\s*%\s+(?:increase|decrease|reduction|improvement|higher|lower|more|less|"
                        r"faster|slower|longer|shorter|greater)|\bcorrelation coefficient\b|"
                        r"(?<![A-Za-z])r\s*=\s*-?0?\.\d+", re.I)
_REPL_NEG_RE = re.compile(r"\b(?:fail(?:ed|s|ure)? to|could not|cannot|unable to|did not|not been|never been|"
                          r"have not been|has not been|were not|was not)\s+(?:be\s+)?(?:independently\s+)?(?:replicat|"
                          r"reproduc|confirm|verif|substantiat|corroborat)|\b(?:non|un)[- ]?(?:replicable|reproducible)\b|"
                          r"\bno (?:independent )?(?:replication|confirmation)", re.I)
_REPL_POS_RE = re.compile(r"\b(?:independently|successfully|subsequently)\s+(?:replicat|reproduc|confirm|verif)|"
                          r"\b(?:replicat|reproduc)(?:ed|es|ion|ions)\b|\bindependent (?:replication|confirmation|"
                          r"laborator|groups?|teams?)|\bconfirmed by (?:other|independent|several|later|subsequent)", re.I)
_POOLED_RE = re.compile(r"\bmeta-?analys[ei]s\b|\bsystematic(?:ally)? review|\bCochrane\b|"
                        r"\bpooled (?:analysis|data|estimate)", re.I)
_UNIT_NUM_RE = re.compile(
    r"(?<![\w.])-?\d+(?:[.,]\d+)?\s*(?:±\s*\d+(?:\.\d+)?\s*)?"
    r"(?:%|°\s?[CFK]\b|K\b|Hz\b|kHz\b|MHz\b|GHz\b|mV\b|µV\b|μV\b|kV\b|V\b|µT\b|μT\b|mT\b|nT\b|T\b|mG\b|"
    r"mg\b|µg\b|μg\b|kg\b|g\b|ml\b|mL\b|µl\b|L\b|mm\b|cm\b|nm\b|µm\b|μm\b|km\b|m\b|"
    r"ppm\b|ppb\b|dB\b|mW\b|kW\b|W\b|mA\b|µA\b|A\b|J\b|eV\b|keV\b|lux\b|rpm\b|bpm\b|pH\b|mol\b|mM\b|µM\b|"
    r"days?\b|hours?\b|hrs?\b|h\b|min(?:utes?)?\b|sec(?:onds?)?\b|weeks?\b|months?\b|years?\b|"
    r"times\b|fold\b|degrees?\b|percent\b)")
_STAT_RE = re.compile(r"\bANOVA\b|\bt-?tests?\b|\bchi-?squared?\b|\bregression\b|\bMann[- ]Whitney|\bWilcoxon|"
                      r"\bstandard deviation\b|\bSEM\b|\bmean\s*±|±\s*\d|\bKruskal|\bFisher'?s exact|"
                      r"\bBonferroni|\bconfidence interval|\bstatistical(?:ly)? (?:analysis|accuracy|test)", re.I)
_EMPIRICAL_RE = re.compile(
    r"\bexperiment(?:s|al|ally)?\b|\btrials?\b|\btested\b|\bwe tested\b|\bmeasur(?:ed|ements?|ing)\b|\bassay(?:s|ed)?\b|"
    r"\bexposed\b|\bexposure\b|\btreated\b|\bobserv(?:ed|ations?)\b|"
    r"\bresults? (?:show|indicate|suggest|reveal|demonstrate)|\bwe found\b|\b(?:was|were) found\b|"
    r"\bfindings? (?:show|indicate|suggest|reveal|demonstrate|confirm|support|were|was|are|is)\b|"
    r"\bdata (?:show|indicate|suggest|were|was)|\bgroups?\b|\bcompared\b|\binvestigat(?:ed|ion)\b|\bexamined\b|"
    r"\bevaluated\b|\banaly[sz]ed\b|\brecorded\b|\bmonitored\b|\bsamples? (?:were|was)\b|\bin vitro\b|\bin vivo\b|"
    r"\bcase series\b|\bcohort\b|\bsurvey(?:ed)?\b|\bpilot study\b|\bdetected\b|\bdemonstrated\b|"
    r"\b(?:blind|blinded|controlled|laboratory|lab|field|taste|sharpness)\s+tests?\b|"
    r"\btests? (?:showed|found|revealed|were|was)\b", re.I)
_RESULT_VERB_RE = re.compile(
    r"\b(?:increased|decreased|improved|reduced|enhanced|inhibited|preserved|prolonged|accelerated|delayed|lowered|"
    r"raised|stimulated|suppressed|promoted|protected|counteract(?:ed|s)?|prevented|sharpen(?:ed|s)?|extended|"
    r"remained|differed|changed|affected|altered|slowed|grew|decayed|dehydrated|mummified|spoiled|germinated|"
    r"healed|recovered|declined|rose|fell|dropped|doubled|halved|stayed|became)\b", re.I)
# "legend has it", "according to folklore": a say-so. "her knowledge of crafts and folklore" is not one.
_LORE = (r"\b(?:legend|folklore|tradition) (?:has it|says|holds|tells)\b|"
         r"\b(?:in|from|according to) (?:popular |local |ancient )?(?:legend|folklore)\b")
_ANECDOTE_RE = re.compile(
    r"\bclaim(?:ed|s|ing)?\b|\breported(?:ly)?\b|\balleged(?:ly)?\b|\bpurported(?:ly)?\b|\bsupposed(?:ly)?\b|"
    r"\bsaid to\b|\bbelieved to\b|\bbelie(?:f|ve[sd]?) that\b|\btestimon|\banecdot|\bproponents?\b|\badvocates?\b|"
    r"\bbelievers?\b|\benthusiasts?\b|\bit is said\b|\bnoticed that\b|\baccording to (?:him|her|them|proponents|"
    r"believers|the authors?|his|her|some|many|critics|skeptics|sceptics|supporters|advocates|legend|reports?|"
    r"(?-i:(?:Dr\.? |Prof\.? )?[A-Z][a-z]+))|\basserted\b|\bassert(?:s|ion)\b|\bcontend(?:s|ed)\b|\bmaintain(?:s|ed) that\b|"
    r"\bcase reports?\b|\bstor(?:y|ies) of\b|" + _LORE + r"|\bpopulari[sz]ed\b|\bpromot(?:ed|es|ing)\b|"
    r"\breputed\b|\bso-called\b|\bregarded as\b|\brecogni[sz]ed as\b|\bdismissed as\b", re.I)
_SAYSO_STRONG_RE = re.compile(
    r"\bclaim(?:ed|s|ing)?\b|\balleged(?:ly)?\b|\bpurported(?:ly)?\b|\bsupposed(?:ly)?\b|\bsaid to\b|"
    r"\bbelieved to\b|\bbelie(?:f|ve[sd]?) that\b|\btestimon|\banecdot|\bproponents?\b|\badvocates?\b|"
    r"\bbelievers?\b|\benthusiasts?\b|\bit is said\b|\basserted\b|\bassert(?:s|ion)\b|\bcontend(?:s|ed)\b|"
    r"\bmaintain(?:s|ed) that\b|" + _LORE + r"|\breputed\b|\bso-called\b", re.I)
# a named owner who CLAIMS an effect ("Golod believes that the shape channels ...") is on the 'for' side even
# when no result word is in the sentence -- unless the sentence is his denial
_CLAIMS_RE = re.compile(r"\b(?:claim(?:ed|s)?|believe[sd]?|assert(?:ed|s)?|maintain(?:ed|s)?|contend(?:ed|s)?|"
                        r"insist(?:ed|s)?|allege[sd]?|argue[sd]?|promote[sd]?|sa(?:id|ys)|state[sd]?|reported|"
                        r"propose[sd]?|suggest(?:ed|s)?)\s+(?:that\b|to have\b)", re.I)
_DENIES_RE = re.compile(r"\b(?:not|never|no|nothing|denie[sd]|den(?:y|ies)|reject(?:s|ed)?|doubt(?:s|ed)?|"
                        r"dispute[sd]?|dismiss(?:es|ed)?|nonsense|baseless|false|untrue|bogus|wrong|mistaken|"
                        r"skeptic\w*|sceptic\w*|critic\w*)\b", re.I)
_THEORY_RE = re.compile(
    r"\bpropos(?:e|es|ed|al)\b|\bhypothes[ie][sz]?(?:e[sd]?)?\b|\btheoretical(?:ly)?\b|\btheor(?:y|ies|i[sz]e[sd]?)\b|"
    r"\bsimulat(?:ed?|ions?|ing)\b|\bnumerical(?:ly)?\b|\bmathematical(?:ly)?\b|\bformali[sz]e[sd]?\b|\bframework\b|"
    r"\bspeculat|\bconjectur|\bpostulat|\bprotocol\b|\bwe suggest\b|\bmay explain\b|\bcould explain\b|"
    r"\bmultipole analysis\b|\bcalculat(?:ed|ions?)\b|\bmodel(?:ed|led|ing|ling)\b|\bconceptual\b|"
    r"\bis assumed\b|\bit is assumed\b|\bmay act as\b", re.I)
# the sentence says in its own words that the work is a calculation: its numbers were computed, not measured
# (05.12.2026: "the resonant response of the Great Pyramid (wavelength 200-600 m) is theoretically investigated"
# was filed 'measured')
_COMPUTED_RE = re.compile(r"\btheoretical(?:ly)?\b|\bnumerical(?:ly)?\b|\bsimulat(?:ed?|ions?|ing)\b|"
                          r"\bmultipole (?:analysis|decomposition)\b|\bfinite[- ]element\b|\bfirst[- ]principles\b", re.I)
_LAB_WORD_RE = re.compile(r"\bexperiment|\bmeasur(?:ed|ements?)\b", re.I)
# the sentence says what a text is ABOUT, not what was found (05.12.2026: "this book examines the existence of
# conflicting forms of knowledge within public bureaucracies ..." stood as 'controlled, against the claim')
_OUTLINE_RE = re.compile(
    r"\b(?:this|the present|our) (?:book|chapter|paper|article|essay|review|presentation|volume|thesis|study|work|"
    r"report|research|project) (?:\w+ly )?(?:examines?|explores?|discuss(?:es)?|presents?|describes?|reviews?|"
    r"offers?|argues?|considers?|address(?:es)?|outlines?|investigates?|aims?|seeks?|proposes?|introduces?|"
    r"provides?|focus(?:es)?|deals?|surveys?|analy[sz]es?|concerns?)\b|"
    r"\b(?:we|I) (?:review|discuss|outline|survey|describe)\b", re.I)
# a plan is not a result: a protocol / pre-registration / "will be measured"
_PLANNED_RE = re.compile(
    r"\bprotocol\b|\bpre-?regist|\bwill be (?:measured|tested|assessed|randomi[sz]ed|conducted|performed|compared|"
    r"recruited|evaluated|analy[sz]ed)|\bwe propose to\b|\bproposed (?:study|experiment|trial)\b|"
    r"\bthat will be assessed\b|\baims? to (?:detect|test|measure|investigate|evaluate)\b|\bmandates\b|"
    # "this is my proposal for an experiment", a title "Experimental Proposal Testing the ..." (05.12.2026: kept
    # as a measurement on physics)
    r"\b(?:my|our|a|this|the) proposal (?:for|of) an? (?:experiment|study|trial|test)\b|\bexperimental proposal\b|"
    r"\bproposal (?:testing|to test)\b|\btestable (?:hypothes[ie]s|predictions?)\b|\bfalsification criteri", re.I)

_AGAINST_RE = re.compile(
    r"\bno (?:statistically |scientific |credible |convincing |reliable |empirical |clear |real |such |measurable |"
    r"detectable |discernible |observable |appreciable |significant |consistent |robust |good |solid |strong )*"
    r"(?:effects?|differences?|changes?|evidence|benefits?|improvements?|support|basis|influence|advantage|impact|"
    r"correlation|relationship|proof|increase|decrease|reduction|association)\b|"
    r"\b(?:did|does|do|could|can|was|were|is|are|has|have|had) not (?:\w+ ){0,3}?(?:differ|affect|improve|show|find|"
    r"support|confirm|work|sharpen|preserve|produce|demonstrate|exist|change|influence|detect|observe|found|shown|"
    r"tell|distinguish|discriminate|identify|grow|last|help|reduce|increase|prevent|slow|"
    r"supported|confirmed|demonstrated|observed|detected|any)|"
    r"\b(?:did|does|do|was|were|is|are) not (?:\w+ ){0,3}?" + _COMPARATIVE + r"\b|\bno " + _COMPARATIVE + r"\b|"
    r"\bfail(?:ed|s|ure)? to\b|\bnot (?:statistically )?significan|\binsignifican|\bnon-?significan|"
    r"\bsignifican(?:t|ce) (?:\w+ ){0,3}?(?:could not|was not|were not|did not|has not|have not|cannot|would)\b|"
    r"\bdebunk|\brefut(?:e[sd]?|ing)\b|\bdisprov|\bpseudo-?scien|\bno better than\b|\bineffective\b|\bunfounded\b|\bunsupported\b|"
    r"\bdiscredit|\bfraud|\bhoax\b|\bquack|\bcould not be (?:replicated|reproduced|confirmed|verified)|"
    r"\bnot (?:been )?(?:replicated|reproduced|confirmed|supported|verified|substantiated|demonstrated|proven|validated)|"
    r"\black(?:s|ed|ing)? (?:of )?(?:any )?(?:scientific |empirical |credible )?(?:evidence|support|basis|validity|plausib)|"
    r"\bnull results?\b|\bnegative results?\b|\bwithout (?:any )?(?:scientific )?(?:evidence|basis|merit|foundation)\b|"
    r"\bimplausible\b|\bfound nothing\b|\bno such\b|\bunverified\b|\bmyth\b|\bbusted\b|\bsuperstition", re.I)
_FOR_RE = re.compile(
    r"\bsignifican(?:t|tly) (?:\w+ ){0,3}?(?:increase|decrease|improve|reduc|higher|lower|faster|slower|more|less|"
    r"greater|better|enhance|inhibit|longer|shorter|differen|effect|change|delay|prolong|counteract)|"
    r"(?<!\bto )\b(?:showed|shows|show|shown|demonstrated?|demonstrates|revealed?|reveals|found|observed|produced?|"
    r"resulted in|led to|exhibited?|indicate[sd]?|confirm(?:ed|s)?|clarified|verified|discovered)\s+(?:that\s+)?"
    r"(?:\w+\s+){0,5}?(?:increase|decrease|improvement|reduction|effects?|difference|enhancement|inhibition|benefit|"
    r"higher|lower|better|longer|slower|faster|existence|phenomenon|power)|"
    # a result told in words, no number: "we have demonstrated that the incubation ... near the pyramid's apex ...
    # influences the properties of the protein" (05.12.2026: the abstract of a Scientific Reports paper gave 0 lines)
    r"\b(?:demonstrated|shown|showed|revealed|found|observed|established)\s+that\s+(?:[\w'’-]+,?\s+){0,30}?"
    r"(?:influences?|affects?|alters?|changes|modifies|increases|decreases|enhances|reduces|improves|inhibits|"
    r"accelerates|stimulates|promotes)\b(?!\s+(?:were|was|are|is|in|of|nothing|no|none|neither|little|not)\b)|"
    # (not: 'the changes in weight were ...', 'the device changes nothing')
    r"\b(?:was|were|is|are|proved|proven|found to be)\s+(?:\w+\s+)?(?:effective|efficacious|beneficial)\b|"
    r"\bcounteract(?:s|ed)?\b|\bsuccessfully (?:\w+ )?(?:replicat|reproduc|demonstrat|preserv|sharpen|treat)|"
    r"\b(?:became|stayed|remained) (?:sharp|fresh|in good condition)|\bmuch longer than expected\b|"
    r"\b(?:grew|lasted|stayed|remained|kept|germinated|dried|healed|recovered|was|were)\s+(?:\w+\s+){0,2}?"
    + _COMPARATIVE + r"\s+(?:\w+\s+){0,5}?than\b(?!\s+\d)", re.I)

# who says it: "Bovis claimed ...", "according to Flanagan", "Golod et al. reported"
_OWNER_RE = re.compile(
    r"(?<![\w-])((?:[A-Z][a-zA-Z'’\-]+\.?\s+){0,2}[A-Z][a-zA-Z'’\-]{2,})(?:\s+et al\.?)?,?\s+(?:has |have |had |also |"
    r"later |first |himself |herself )?(?:claimed|claims|reported|reports|found|showed|shows|stated|states|asserted|"
    r"asserts|proposed|proposes|suggested|suggests|observed|demonstrated|argued|argues|concluded|tested|measured|"
    r"built|patented|wrote|noticed|discovered|did a|conducted|carried out|performed|ran|believes|believed|"
    r"maintains|maintained|contends|contended|insists|insisted|alleges|alleged|says|said|promoted|promotes)\b")
_OWNER2_RE = re.compile(r"\b[Aa]ccording to\s+((?:[A-Z][a-zA-Z'’\-]+\.?\s+){0,2}[A-Z][a-zA-Z'’\-]{2,})")
_NOT_A_NAME = frozenset(("The", "This", "These", "Those", "That", "It", "They", "We", "He", "She", "In", "On", "At",
                         "A", "An", "Our", "Their", "His", "Her", "Some", "Many", "Several", "Results", "Studies",
                         "Researchers", "Scientists", "Authors", "Experiments", "Evidence", "Research", "Tests", "Data",
                         "Analysis", "One", "Two", "Proponents", "Critics", "Skeptics", "Others", "However", "Although",
                         "Furthermore", "Thus", "Therefore", "Here", "There", "Both", "Each", "Such", "Most", "All",
                         # sentence-opening common nouns and linking words that are not a person or a group's name
                         "Believers", "Supporters", "Advocates", "Enthusiasts", "Practitioners", "Participants",
                         "Patients", "Students", "Volunteers", "Subjects", "Seedlings", "Plants", "Blades", "Razors",
                         "Samples", "Rats", "Mice", "Animals", "Groups", "Controls", "Experimenters", "Investigators",
                         "Reviewers", "Trials", "Reports", "Observations", "Measurements", "Findings", "Pyramids",
                         "Pyramid", "Food", "Milk", "Water", "Healers", "Sceptics", "Physicists", "Engineers",
                         "Doctors", "People", "Nobody", "Everyone", "Someone", "No", "Not", "But", "And", "Also",
                         "Later", "Earlier", "Recently", "Subsequent", "Further", "Independent", "Controlled",
                         "Double", "Blind", "Early", "Other", "Another", "Few", "None", "Neither", "Either", "Which",
                         "What", "When", "While", "After", "Before", "Since", "Because", "If", "As", "By", "For",
                         "From", "With", "Without", "During", "Using", "Based", "Nothing", "Follow-up", "Laboratory",
                         "Study", "Test", "Experiment", "Review", "Report", "Science", "Scientific", "Modern"))
# "potential power", "action potential", "potential energy" are names of things, not hedges
_HEDGE_RE = re.compile(r"\bmay\b|\bmight\b|\bcould\b|\bpossibly\b|\bperhaps\b|\bappears? to\b|\bseems? to\b|"
                       r"\bsuggests?\b|\bpreliminary\b|\bpotentially\b|\bis considered\b|\bwe expect\b|"
                       r"\bpotential (?:benefits?|effects?|roles?|uses?|links?|risks?|mechanisms?|explanations?|"
                       r"influences?|impacts?|applications?|for|to)\b", re.I)

# the causal part: what kind of thing was measured -> the confounders an experiment on it must control
OUTCOMES = (
    ("enzyme", r"enzym|peroxidase|\bHRP\b|oligomer|protein aggregat|\bAFM\b|atomic force microscop"),
    ("biosensor", r"biosensors?|volatile components?|gas concentrations?|gas emitted|emission of gas"),
    ("sharpness", r"razor|blade|sharp|dull|cutting edge|shav"),
    ("preservation", r"preserv|spoil|decay|decompos|mummif|dehydrat|rot\b|rotting|putref|shelf[- ]life|microbial|"
                     r"bacteri|milk|meat|fruit|food|ferment|freshness"),
    # 'yield strength', 'a power plant', 'the quantum yield' are no plants growing (05.12.2026: a paper on the
    # building phases of the Great Pyramid was filed under growth for one such word of its abstract)
    ("growth", r"germinat|seedling|plant growth|growth of plants|\bcrops?\b|(?:crop|grain|seed|fruit|plant) yield|"
               r"sprout|root length|\bshoots?\b|biomass|\bseeds?\b|"
               r"(?<!power )(?<!nuclear )(?<!treatment )(?<!processing )\bplants?\b|cucumber"),
    ("health", r"patient|therap|pain|stress|cortisol|oxidative|wound|heal|blood|sleep|anxiety|depress|clinical|"
               r"symptom|disease|immun|rats?\b|mice\b|neuroendocrine|well-?being|fatigue|EEG|heart rate|meditat"),
    ("physics", r"electromagnet|magnetic|resonan|radio|frequency|field strength|ionization|ionisation|radiation|"
                r"voltage|current|capacit|charge|temperature difference|thermal|acoustic|vibration|photon|torsion|"
                r"gravity|weight|energy density|scatter"),
    ("water", r"water structure|structured water|\bpH\b|crystal|surface tension|conductivity|evaporat"),
)
_OUTCOME_RES = tuple((k, re.compile(p, re.I)) for k, p in OUTCOMES)
_SHAPE_CTRL = (r"\bcub(?:e|ic|oid)|\bbox(?:es)?\b|non-?pyramid|other shapes?|different shapes?|control shape|"
               r"rectangular|spher|cylind|sham ")
CONFOUNDERS = {
    "enzyme": (("temperature", r"temperature|°\s?C|thermal|thermostat"),
               ("same preparation of every sample", r"same (?:batch|solution|stock)|single batch|identical|"
                r"standardi[sz]ed|aliquot"),
               ("a control sample away from the object", r"control (?:solution|sample|experiment|group)s?|"
                r"control HRP|control enzyme"),
               ("same-volume control of another shape", _SHAPE_CTRL),
               ("blind analysis", r"blind|masked"),
               ("electromagnetic background", r"shield|faraday|background field|ambient field|"
                r"electromagnetic background")),
    "biosensor": (("temperature", r"temperature|°\s?C|thermal|thermostat|incubat"),
                  ("humidity / airflow", r"humidit|moisture|air ?flow|ventilat|sealed|airtight"),
                  ("same preparation of every sample", r"evenly cut|same batch|single batch|identical|standardi[sz]ed"),
                  ("a control point away from the object", r"control point|calibration control|control (?:group|sample)"),
                  ("same-volume control of another shape", _SHAPE_CTRL),
                  ("blind analysis", r"blind|masked"),
                  ("season / time of day", r"season|circadian|diurnal|time of day")),
    "preservation": (("temperature", r"temperature|°\s?C|thermal|thermostat|incubat"),
                     ("humidity", r"humidit|moisture|water activity"),
                     ("airflow", r"air ?flow|ventilat|air circulation|evaporat|draft|draught|sealed|airtight"),
                     ("same-volume control of another shape", _SHAPE_CTRL),
                     ("container material", r"\bmaterial|cardboard|plastic|glass|metal|wood|copper|alumin|acrylic"),
                     ("blind assessment", r"blind|masked")),
    "sharpness": (("objective sharpness measure", r"microscop|\bSEM\b|profilomet|edge radius|cutting force|"
                   r"sharpness test|edge width|micrograph"),
                  ("several blades per condition", r"\b\d+\s+(?:\w+\s+){0,2}blades|\bblades were\b|single batch"),
                  ("humidity / rust", r"humidit|rust|corros|oxidat|moisture"),
                  ("same-volume control of another shape", _SHAPE_CTRL),
                  ("blind assessment", r"blind|masked")),
    "growth": (("light", r"\blight|lux|photoperiod|illuminat|shade"),
               ("water", r"\bwater(?:ed|ing)?\b|irrigat|moisture"),
               ("temperature", r"temperature|°\s?C|thermal"),
               ("soil / substrate", r"\bsoil|substrate|compost|growth medium|potting"),
               ("position / orientation", r"position|orientation|north|aligned|placement|location"),
               ("same-volume control of another shape", _SHAPE_CTRL),
               ("random assignment", r"random")),
    "health": (("placebo / sham control", r"placebo|sham|control group|controls\b"),
               ("blinding (expectation)", r"blind|masked"),
               ("random assignment", r"random"),
               ("natural course / regression to the mean", r"baseline|follow-?up|natural course|wait(?:ing)?[- ]list|"
                r"spontaneous|regression to the mean"),
               ("objective outcome measure", r"blood|serum|plasma|cortisol|EEG|heart rate|biomarker|enzyme|histolog|"
                r"assay|level of|levels of")),
    "physics": (("instrument calibration / noise", r"calibrat|noise|uncertaint|error bars?|sensitivity|resolution"),
                ("electromagnetic interference / shielding", r"shield|faraday|interference|background field|ambient"),
                ("temperature drift", r"thermal|temperature|drift"),
                ("independent instrument or lab", r"independent|second (?:instrument|sensor|lab)|another lab|other lab"),
                ("blank / empty control run", r"\bblank|empty|control (?:run|measurement|point)|without the|baseline")),
    "water": (("temperature", r"temperature|°\s?C|thermal"),
              ("container material / contamination", r"contaminat|container|glass|plastic|leach"),
              ("blind assessment", r"blind|masked"),
              ("evaporation", r"evaporat|sealed|humidit"),
              ("instrument calibration", r"calibrat|uncertaint|error")),
}
_CONF_RES = {k: tuple((name, re.compile(p, re.I)) for name, p in v) for k, v in CONFOUNDERS.items()}
_CONF_GENERIC = (("control group", _CONTROL_RE), ("blinding (expectation)", _BLIND_RE),
                 ("random assignment", _RANDOM_RE))


def _to_int(s):
    try:
        return int(s.replace(",", ""))
    except (TypeError, ValueError):
        return None


def sample_size(text):
    """(n, k): the largest sample size named, and the number of pooled studies (reviews). None when absent."""
    t = text or ""
    ns, ks = [], []
    for m in _N_EQ_RE.finditer(t):
        v = _to_int(m.group(1))
        if v:
            ns.append(v)
    for m in _N_UNIT_RE.finditer(t):
        v = _to_int(m.group(1))
        if not v:
            continue
        if 1500 <= v <= 2100 and "," not in m.group(1) and _YEAR_CTX_RE.search(t[max(0, m.start() - 12):m.start()]):
            continue                                   # "in 1977 subjects were ..." is a year
        ns.append(v)
    for m in _N_WORD_RE.finditer(t):
        if _NUM_WORDS[m.group(1).lower()] >= 4:        # "two layered biosensors", "three cases": not a sample size
            ns.append(_NUM_WORDS[m.group(1).lower()])
    for m in _K_RE.finditer(t):
        v = _to_int(m.group(1))
        if v and not 1500 <= v <= 2100:
            ks.append(v)
    return (max(ns) if ns else None), (max(ks) if ks else None)


# "p = 1.8 × 10−3", "p = 6.0 x 10-4", "p < 2e-5": powers of ten are written out before the p-values are read
# (measured 05.12.2026 on a real paper page: "p = 1.8 × 10−3" was read as p = 1.8)
_P_SCI_RE = re.compile(r"(?<![A-Za-z])([pP]\s*(?:-?\s*values?)?\s*(?:of\s*)?(?:<=|>=|=<|<|>|=|≤|≥)\s*)(\d+(?:\.\d+)?)\s*"
                       r"(?:[×x*·]\s*10\s*(?:\^|\*\*)?\s*[-−–‐]\s*(\d{1,2})|[eE]\s*[-−–]\s*(\d{1,2}))")


def plain_p(text):
    """the text with every power-of-ten p-value written as a plain decimal ('p = 1.8 × 10−3' -> 'p = 0.0018')."""
    def _one(m):
        try:
            v = float(m.group(2)) * 10.0 ** (-int(m.group(3) or m.group(4)))
        except (TypeError, ValueError):
            return m.group(0)
        return m.group(1) + ("%.15f" % v).rstrip("0")
    return _P_SCI_RE.sub(_one, text or "")


def p_values(text):
    """(smallest p said to be below a bound, significant: True / False / None)."""
    t = plain_p(text)
    best, sig = None, None
    for m in _P_RE.finditer(t):
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        op = m.group(1)
        if op in ("<", "<=", "=<", "≤", "="):
            best = v if best is None else min(best, v)
            if v <= 0.05:
                sig = True
            elif sig is None and op == "=":
                sig = False
        elif v >= 0.05 and sig is None:                # p > 0.05
            sig = False
            best = v if best is None else best
    for m in _SIGLEVEL_RE.finditer(t):                 # "(1% significance)", "at the 5% level"
        try:
            v = float(m.group(1) or m.group(2)) / 100.0
        except (TypeError, ValueError):
            continue
        pw = re.search(r"10\s*[-\u2212\u2013]\s*$", t[max(0, m.start() - 6):m.start()])
        if pw and m.group(1) and m.group(1).isdigit():  # "10-3% significance" = ten to the minus three percent
            v = 10.0 ** (-int(m.group(1))) / 100.0
        if 0.0 < v <= 0.1:
            best = v if best is None else min(best, v)
            sig = True if sig is None else sig
    if sig is None:
        if _SIG_NO_RE.search(t):
            sig = False
        elif _SIG_RE.search(t):
            sig = True
    return best, sig


def features(text):
    """The statistical features a text names. Presence only: a missing key is 'not said', never 'no'."""
    t = text or ""
    f = {}
    n, k = sample_size(t)
    if n:
        f["n"] = n
    if k:
        f["k"] = k
    if _CONTROL_NO_RE.search(t):
        f["control"] = False
    elif _CONTROL_RE.search(t):
        f["control"] = True
    if _BLIND_NO_RE.search(t):
        f["blinded"] = False
    elif _BLIND_RE.search(t):
        f["blinded"] = True
    if _RANDOM_RE.search(t):
        f["randomized"] = True
    p, sig = p_values(t)
    if p is not None:
        f["p"] = p
    if sig is not None:
        f["sig"] = sig
    if _CI_RE.search(t):
        f["ci"] = True
    m = _EFFECT_RE.search(t)
    if m:
        f["effect"] = " ".join(m.group(0).split())[:40]
    if _REPL_NEG_RE.search(t):
        f["replication"] = "failed"
    elif _REPL_POS_RE.search(t):
        f["replication"] = "yes"
    if _POOLED_RE.search(t):
        f["pooled"] = True
    units = _UNIT_NUM_RE.findall(t)
    if units:
        f["numbers"] = len(units)
    if _STAT_RE.search(t):
        f["stats"] = True
    if _EMPIRICAL_RE.search(t):
        f["empirical"] = True
    if _RESULT_VERB_RE.search(t):
        f["result"] = True
    if _ANECDOTE_RE.search(t):
        f["anecdote"] = True
    if _THEORY_RE.search(t):
        f["theory"] = True
    if _PLANNED_RE.search(t):
        f["planned"] = True
    if _HEDGE_RE.search(t):
        f["hedged"] = True
    pol = polarity_of(t)
    if pol is None and not _AGAINST_RE.search(t):
        if f.get("sig") is False or f.get("replication") == "failed":
            pol = "against"
        elif f.get("sig") is True:
            pol = "for"
    if pol:
        f["polarity"] = pol
    return f


_REPORTED_VIEW_RE = re.compile(r"(?:recogni[sz]ed as|regarded as|considered|dismissed as|thought to|believed to|"
                               r"said to|so-called|previously|formerly|often|generally|widely)\W+(?:\w+\W+){0,4}$", re.I)


# "the effect was detected only at the apex and was not detected at the calibration control point": the null
# belongs to the CONTROL, so the sentence reports the effect (05.12.2026: such a line was filed 'against').
_NOT_SEEN_RE = re.compile(r"\bnot (?:\w+ ){0,2}?(?:detect|observ|found|seen|present|measur)", re.I)
_AT_CONTROL_RE = re.compile(r"^\w*\W+(?:in|at|for|on|under|among|from|with)\b(?:\W+\w+){0,8}?\W+"
                            r"(?:controls?|calibration|placebo|sham|reference (?:point|group|sample)s?)\b", re.I)
_SEEN_RE = re.compile(r"\b(?:was|were|is|are) (?:\w+ )?(?:detected|found|observed|seen|measured|present)\b|"
                      r"\bonly (?:in|at|for|on|under|inside|within)\b", re.I)


def polarity_of(text):
    """'for' / 'against' / None. None also when the sentence pulls both ways ("affected A and did not affect B"):
    a direction is only given when the words are one-sided."""
    t = text or ""
    m = _AGAINST_RE.search(t)
    if not m:
        return "for" if _FOR_RE.search(t) else None
    rest = _AGAINST_RE.sub(" ", t)                     # is there a positive finding besides the negative words?
    pre = t[:m.start()]
    if _NOT_SEEN_RE.search(m.group(0)) and _AT_CONTROL_RE.search(t[m.end():]) and _SEEN_RE.search(pre) \
            and not _AGAINST_RE.search(pre):
        return "for"                                   # seen at the object, not seen at the control
    if _FOR_RE.search(rest):
        return "for" if _REPORTED_VIEW_RE.search(pre) else None      # "we showed X, often regarded as having no basis"
    if _RESULT_VERB_RE.search(pre) and re.search(r"\b(?:and|but|while|whereas)\s*$", pre):
        return None
    return "against"


def computed_not_measured(sentence, fs=None):
    """the sentence says in its own words that the work is a calculation (a model, a simulation) and carries
    nothing of an experiment's statistics: its numbers were computed, not measured."""
    fs = features(sentence) if fs is None else fs
    return bool(_COMPUTED_RE.search(sentence or "")) and not _LAB_WORD_RE.search(sentence or "") \
        and fs.get("p") is None and fs.get("sig") is None and not fs.get("n") and not fs.get("stats") \
        and fs.get("control") is not True and fs.get("blinded") is not True and not fs.get("randomized")


def outline_only(sentence, fs=None):
    """the sentence says what a paper or a book is ABOUT ('this book examines ...') and carries no number of a
    result: what a text is about is not what it found."""
    fs = features(sentence) if fs is None else fs
    return bool(_OUTLINE_RE.search(sentence or "")) and fs.get("p") is None and fs.get("sig") is None \
        and not fs.get("n") and not fs.get("numbers")


OUTLINE_TAG = "an outline, not a result"


def not_a_measurement(sentence):
    """a sentence kept as evidence that today's rules read as an outline, a model's result or a plan -> its tag,
    else None (the knowledge base asks this of what it kept before the rule)."""
    fs = features(sentence)
    if outline_only(sentence, fs):
        return OUTLINE_TAG
    if computed_not_measured(sentence, fs):
        return "computed, not measured"
    if fs.get("planned") and fs.get("p") is None:
        return "a plan, not run"
    return None


def number_alone_has_a_side(sentence, outcome):
    """May a measured sentence keep its direction? Yes when its WORDS give one ("no sharper than", "grew
    faster than"). A direction read from a p-value alone ("p < 0.05": for) is kept only when the sentence or its
    study names a kind of thing the claim is about: a significant result on another matter says nothing on the
    claim (05.12.2026: the statistics of a paper on the building phases of the Great Pyramid were filed
    'supports the claim')."""
    return bool(outcome) or polarity_of(sentence) is not None


def _measured(f):
    """Does the text itself carry a measurement (not only a word like 'study')? A count alone is not one:
    'a set of seven razors' names a number of things, nothing was measured on them."""
    counted = f.get("n") and (f.get("empirical") or f.get("result") or f.get("polarity"))
    return bool(counted or f.get("p") is not None or f.get("stats") or f.get("ci") or f.get("effect")
                or (f.get("numbers") and (f.get("empirical") or f.get("result")))
                or (f.get("empirical") and f.get("result")) or (f.get("sig") is not None and f.get("empirical"))
                or (f.get("empirical") and f.get("polarity"))
                # a comparison with a named control that came out one way ("no sharper than blades under a cube")
                or (f.get("control") is True and (f.get("polarity") or f.get("result")))
                or (f.get("n") and (f.get("control") is True or f.get("blinded") is True or f.get("randomized"))))


def evidence_score(sentence):
    """How much evidence character a sentence has -- used to PICK sentences from a page (higher = better)."""
    f = features(sentence)
    s = 0.0
    s += 3.0 if (f.get("p") is not None or f.get("stats") or f.get("ci")) else 0.0
    s += 2.0 if f.get("n") else 0.0
    s += 2.0 if (f.get("control") or f.get("blinded") or f.get("randomized")) else 0.0
    s += 1.5 if f.get("numbers") else 0.0
    s += 1.5 if f.get("effect") else 0.0
    s += 1.0 if f.get("empirical") else 0.0
    s += 1.0 if f.get("result") else 0.0
    s += 1.5 if f.get("replication") or f.get("pooled") else 0.0
    s += 1.0 if f.get("polarity") else 0.0
    s += 0.5 if f.get("anecdote") else 0.0
    s += 1.0 if f.get("sig") is not None else 0.0
    return s


def outcomes_of(text, min_count=1):
    """Every kind of thing the text talks about measuring (keys of OUTCOMES), the most-named kind first.
    min_count: a kind named fewer times than this is not counted."""
    hits = [(-len(rx.findall(text or "")), i, k) for i, (k, rx) in enumerate(_OUTCOME_RES)]
    return [k for n, _, k in sorted(hits) if n <= -min_count]


def names_kind(kind, text):
    """do these words name this kind of thing measured?"""
    rx = dict(_OUTCOME_RES).get(kind)
    return bool(rx and rx.search(text or ""))


_EN_WORDS = frozenset("the of and in to a was were is are that with for on by as at from this these we it be not no "
                      "than between after there which had has have an or did does but their its our".split())


_HEBREW_RE = re.compile("[%s-%s]" % (chr(0x590), chr(0x5FF)))      # any Hebrew letter or point


def readable(text):
    """Is the sentence in a language she can grade (English, or Hebrew)? Eight words or more with hardly one
    English function word, no Hebrew letter and no number is another language: its words cannot be graded
    (05.12.2026: a Latin motto was filed 'measured, against the claim' for its word 'refutatione')."""
    t = text or ""
    if _HEBREW_RE.search(t) or _P_RE.search(t) or _N_EQ_RE.search(t) or _UNIT_NUM_RE.search(t):
        return True
    words = re.findall(r"[A-Za-z']+", t.lower())
    if len(words) < 8:
        return True
    return len(set(words) & _EN_WORDS) >= (3 if len(words) >= 16 else 2)


def still_evidence(sentence):
    """Read alone with today's rules, does the sentence still carry anything of a finding or a say-so (a
    direction, a number, a statistic, a result, an empirical word, somebody's claim)? A fact kept from an
    older reading of the rules is dropped when it does not."""
    f = features(sentence)
    return bool(f.get("polarity") or f.get("p") is not None or f.get("sig") is not None or f.get("numbers")
                or f.get("n") or f.get("stats") or f.get("effect") or f.get("result") or f.get("empirical")
                or f.get("anecdote") or f.get("theory") or f.get("replication") or f.get("pooled"))


def outcome_of(text):
    """The kind of thing that was measured (first match in OUTCOMES), or None."""
    got = outcomes_of(text)
    return got[0] if got else None


def dominant_outcome(text):
    """The ONE kind of thing a study measured, when its text is clear about it: named at least 3 times and at
    least 3 times as often as any other kind. A paper on gas from cucumber slices that once says 'sleep' is
    still a biosensor study. None when the text is a mix (a review)."""
    counts = sorted(((len(rx.findall(text or "")), -i, k) for i, (k, rx) in enumerate(_OUTCOME_RES)), reverse=True)
    if not counts or counts[0][0] < 3:
        return None
    second = counts[1][0] if len(counts) > 1 else 0
    return counts[0][2] if counts[0][0] >= 3 * second else None


# ---- the causal reading of a TITLE: is the question's subject the TREATMENT, and one of the claims' kinds the outcome?
_TREAT_RE = (r"\b(?P<how>near|under|underneath|beneath|inside|within|below|(?:applied|exposed|exposure|subjected)\s+to|"
             r"(?:effects?|influence|impact|action)\s+of)\s+(?P<gap>(?:[\w-]+\s+){0,3}?)(?P<head>%s\w*)(?P<after>[\s\S]{0,14})")
_TREAT_NAME_RE = r"\b%s\w*(?:[\s-]+shaped?)?[\s-]+(?:power|effects?|energy)\b"
_TREAT_GAP_STOP = frozenset("of on in to for with by from at and or as into onto over than that which".split())
# after the subject's word: the end, a mark, a joining word, or a word that keeps it an object ('pyramidal
# structure'). 'pyramidal neurons', 'pyramid schemes', 'a pyramid solar still' are other things.
_TREAT_AFTER_RE = re.compile(r"^\s*(?:$|[,.:;)\]?!]|(?:structures?|models?|replicas?|on|and|or|for|in|of|as|with|during|"
                             r"after|upon)\b)", re.I)
_TREAT_KINDS_NOT = ("physics",)      # a void found 'inside the Great Pyramid' is no test of a claim
_TREAT_NOT_OBJECTS = frozenset("power energy effect effects shape shapes geometry force field".split())
# the claim's NAME in a title is not yet a test of it: 'Pyramid Power: A Guide To Healthy Eating' is the food
# pyramid of the nutrition columns (it carries the name and a health word)
_TREAT_OTHER_RE = re.compile(r"\b(?:eating|diets?|dietary|nutrition\w*|food guide|food pyramid|servings?)\b", re.I)


def subject_is_treatment(title, heads):
    """RULE (causal; it decides before the small model is asked). A paper's own TITLE says the question's
    subject was the TREATMENT of a test and names the OUTCOME: something was put near / under / inside the
    subject or exposed to it, or the title speaks of 'the effect of' it or of 'its effect' ('pyramid effect',
    'pyramid power'), and the same title names one of the kinds of thing the claims are about (an enzyme, a
    blade, food, seeds, patients...). Then the paper is a test of the claim, whatever a small model makes of it.
    Measured 05.12.2026: the 1.7b judge said NO to three experiments on an enzyme kept near a pyramidal
    structure (one in Scientific Reports) and to 'Pyramid Shape Power as a ... Food Preservation ... Technique'.
    heads: the question's head words. Returns (the words of the title that say so, the kind) or None."""
    t = re.sub("[\"'%s%s%s%s%s%s]" % tuple(chr(c) for c in (0x201C, 0x201D, 0x2018, 0x2019, 0xAB, 0xBB)), "",
               title or "")
    kinds = [k for k in outcomes_of(t) if k not in _TREAT_KINDS_NOT]
    if not kinds or _TREAT_OTHER_RE.search(t):
        return None
    for h in heads or ():
        stem = re.sub(r"(?:al|es|s)$", "", (h or "").lower())
        if len(stem) < 4 or (h or "").lower() in _TREAT_NOT_OBJECTS:
            continue
        m = re.search(_TREAT_NAME_RE % re.escape(stem), t, re.I)
        if m:
            return " ".join(m.group(0).split()), kinds[0]
        for m in re.finditer(_TREAT_RE % re.escape(stem), t, re.I):
            gap = m.group("gap").lower().split()
            if set(gap) & _TREAT_GAP_STOP or not _TREAT_AFTER_RE.match(m.group("after")):
                continue
            return " ".join(("%s %s%s" % (m.group("how"), m.group("gap"), m.group("head"))).split()), kinds[0]
    return None


def confounders(text, outcome=None):
    """The causal part. For an experiment on `outcome`, which known confounders does the text NAME and which not.
    'named' is not 'controlled well' -- it only says the authors thought of it. Returns (named, not_named)."""
    table = _CONF_RES.get(outcome or outcome_of(text) or "", ())
    seen, named, missing = set(), [], []
    for name, rx in tuple(table) + _CONF_GENERIC:
        if name in seen:
            continue
        seen.add(name)
        (named if rx.search(text or "") else missing).append(name)
    return named, missing


def owner_of(sentence):
    """Who the sentence says made the claim or ran the test ('Bovis claimed ...'), or None."""
    for rx in (_OWNER_RE, _OWNER2_RE):
        for m in rx.finditer(sentence or ""):
            name = " ".join(w for w in m.group(1).split() if w not in _NOT_A_NAME).strip(" ,.")
            if name and name.split()[0] not in _NOT_A_NAME and len(name) >= 3:
                return name
    return None


# "Pyramid power is the belief that ...", "Orgone is a pseudoscientific concept ...": the page says what the
# thing IS. That is background (it names the claim), not somebody's report and not evidence against it.
_DEFINITION_RE = re.compile(r"^\W*(?:The |A |An )?[A-Z][^.;:!?]{1,70}?\s(?:is|are|was|were|refers to|describes|denotes)"
                            r"\s+(?:a|an|the|any|one of)\b")
# what the medical library says a paper IS (its publication types) -> the design the abstract may not spell out
_TYPE_RCT_RE = re.compile(r"randomi[sz]ed controlled trial", re.I)
_TYPE_CTRL_RE = re.compile(r"controlled clinical trial", re.I)
_TYPE_POOLED_RE = re.compile(r"meta-analysis|systematic review", re.I)
_TYPE_PLAN_RE = re.compile(r"clinical trial protocol|study protocol", re.I)


def grade_claim(sentence, context="", scope="page", meta=None):
    """Grade one kept sentence. scope='work': the context is ONE study's abstract, so its design (control,
    blinding, n) belongs to every RESULT sentence of it. scope='page': a web page may talk about many studies
    (the next sentence can be about another one), so only the sentence's OWN words count: the grade next to a
    line must be justified by that line. The direction (for / against) and the p-value are only ever the
    sentence's own. meta: what the index knows about the work (authors, funders ...).
    Returns a JSON-safe dict: grade, polarity, n, p, sig, tags, outcome, conf_named, conf_missing, owner."""
    meta = meta or {}
    sentence = sentence or ""
    fs = features(sentence)
    ctx = context if scope == "work" else sentence
    fc = features(ctx) if ctx and ctx != sentence else dict(fs)
    ptype = meta.get("type") or ""
    if isinstance(ptype, (list, tuple)):
        ptype = "; ".join(str(x) for x in ptype)
    if scope == "work" and ptype:                       # the library's own label for the paper's design
        if _TYPE_RCT_RE.search(ptype):
            fc["randomized"] = True
            fc.setdefault("control", True)
        elif _TYPE_CTRL_RE.search(ptype):
            fc.setdefault("control", True)
        if _TYPE_POOLED_RE.search(ptype):
            fc["pooled"] = True
        if _TYPE_PLAN_RE.search(ptype):
            fc["planned"] = True
    question_form = sentence.rstrip().endswith("?")
    if scope == "work":      # a result sentence of a study that measured something inherits the study's design
        is_result = bool(fs.get("polarity") or fs.get("p") is not None or fs.get("sig") is not None
                         or fs.get("effect") or (fs.get("numbers") and (fs.get("result") or fs.get("empirical")))
                         or (fs.get("stats") and fs.get("result")))
        measured = is_result and (_measured(fs) or _measured(fc))
    else:
        measured = _measured(fs)
    design = dict(fc)
    design.update({k: v for k, v in fs.items() if k in ("control", "blinded", "randomized", "pooled", "replication")})
    tags = []
    own = owner_of(sentence)
    m_say = _ANECDOTE_RE.search(sentence)
    strong = bool(m_say and _SAYSO_STRONG_RE.search(sentence))
    # a weak attribution word ("reported", "regarded as", "according to") makes a say-so only when the sentence
    # also carries a claim: a direction, a result, or a named owner. ("were reported as eleven papers" is not one.)
    sayso = bool(m_say) and (strong or bool(fs.get("polarity") or fs.get("result") or own))
    # "we reported ..." is the authors' own account; "... regarded as baseless, other than our papers" is not
    ours = bool(m_say and re.search(r"\b(?:we|our)\b", sentence[:m_say.start()], re.I))
    said_by_others = sayso and not ours
    # "participants reported less stress than controls (not significant)" is a study's result, not hearsay
    weak_sayso = said_by_others and not strong
    computed = computed_not_measured(sentence, fs)
    if meta.get("retracted"):
        grade = "background"
        tags.append("RETRACTED")
    elif question_form:
        grade = "background"                            # a question is not a finding
    elif not readable(sentence):
        grade = "background"                            # another language: its words cannot be graded
    elif _DEFINITION_RE.search(sentence) and not measured and fs.get("p") is None and not own:
        grade = "background"                            # the page says what the thing IS: it names the claim
    elif said_by_others and not (fs.get("p") is not None or fs.get("n") or fs.get("stats")) and not (
            weak_sayso and (fs.get("sig") is not None or fs.get("control") is True or fs.get("blinded") is True
                            or fs.get("randomized"))):
        grade = "anecdote"                              # "X is reputed / claimed to ..." -- somebody's say-so
    elif (fs.get("pooled") or (scope == "work" and fc.get("pooled"))) and (measured or fs.get("polarity")):
        grade = "replicated"
        tags.append("pooled review")
    elif fs.get("replication") == "yes" and (measured or fs.get("polarity") or fs.get("empirical")):
        grade = "replicated"
    elif measured and not computed:
        if design.get("blinded") is True and design.get("control") is not False:
            grade = "blinded"
        elif design.get("control") is True or design.get("randomized"):
            grade = "controlled"
        else:
            grade = "uncontrolled"
    elif fs.get("theory") and not sayso:
        grade = "theory"
    elif sayso or fs.get("polarity") or (fs.get("result") and scope == "work"):
        grade = "anecdote"                              # a say-so (either direction), no number behind it here
    elif fs.get("theory"):
        grade = "theory"
    else:
        grade = "background"
    if RANK[grade] >= EVIDENCE_FROM and outline_only(sentence, fs):
        grade = "theory" if fs.get("theory") else "background"      # what a text is about is not what it found
        if grade == "theory":
            tags.append(OUTLINE_TAG)
    planned = bool(fs.get("planned") or (scope == "work" and (
        fc.get("planned") or _PLANNED_RE.search(meta.get("title") or ""))))
    if planned and fs.get("p") is None and (RANK[grade] >= EMPIRICAL_FROM
                                            or (grade == "anecdote" and not said_by_others)):
        grade = "theory"                                # a plan is not a result
        tags.append("a plan, not run")
    if computed and grade == "theory":
        tags.append("computed, not measured")
    polarity = None if question_form else fs.get("polarity")
    if polarity is None and grade == "anecdote" and own and not question_form \
            and _CLAIMS_RE.search(sentence) and not _DENIES_RE.search(sentence):
        polarity = "for"                                # the owner's claim: he says the thing does something
    if fs.get("replication") == "failed":
        tags.append("failed replication")
    n = fs.get("n") or (fc.get("n") if scope == "work" else None)
    out = {"grade": grade}
    if polarity and RANK[grade] >= EVIDENCE_FROM:
        out["polarity"] = polarity
    if RANK[grade] >= EMPIRICAL_FROM:
        if n:
            out["n"] = n
            if n < 10:
                tags.append("small sample")
        if fs.get("p") is not None:
            out["p"] = fs["p"]
        if fs.get("sig") is not None:
            out["sig"] = fs["sig"]
        if design.get("randomized") and RANK[grade] >= RANK["controlled"]:
            tags.append("randomised")
        if fs.get("effect"):
            out["effect"] = fs["effect"]
        if fs.get("ci"):
            tags.append("CI given")
    if RANK[grade] >= EVIDENCE_FROM:
        # the sentence's own kind; else the study's, when its abstract names that kind at least twice (one
        # stray word of an abstract is no kind)
        ocs = outcomes_of(sentence) or (outcomes_of(ctx, 2)[:1] if scope == "work" else [])
        top = dominant_outcome(ctx) if scope == "work" else None
        if top:                                         # one study measures one kind of thing
            ocs = [top] + [k for k in ocs if k != top]
        if ocs:
            out["outcome"] = ocs[0]
            if len(ocs) > 1:
                out["outcomes"] = ocs
    if out.get("polarity") and RANK[grade] >= EMPIRICAL_FROM and not number_alone_has_a_side(sentence, out.get("outcome")):
        del out["polarity"]                             # "p < 0.05" on another matter says nothing on the claim
    if RANK[grade] >= EMPIRICAL_FROM:
        named, missing = confounders(ctx, out.get("outcome"))
        out["conf_named"], out["conf_missing"] = named, missing
    if fs.get("hedged") and RANK[grade] >= EVIDENCE_FROM:
        tags.append("hedged")
    if meta.get("preprint") and RANK[grade] >= EVIDENCE_FROM:
        tags.append("not peer reviewed")
    if own:
        out["owner"] = own
    elif said_by_others and grade == "anecdote":
        out["hearsay"] = True                           # "is reputed / alleged to": nobody is named
    if tags:
        out["tags"] = tags
    return out


def page_design(text):
    """One line of design facts for a whole work (its abstract): used for the knowledge base."""
    f = features(text)
    return {k: f[k] for k in ("n", "k", "control", "blinded", "randomized", "p", "sig", "pooled", "replication")
            if k in f}


def who_ran(meta):
    """'who ran it / who paid' from the index record of a work, as one short text."""
    meta = meta or {}
    au, inst, fund = meta.get("authors") or [], meta.get("institutions") or [], meta.get("funders") or []
    bits = []
    if au:
        bits.append("%s%s%s" % (au[0], " et al." if len(au) > 1 else "",
                                " %s" % meta["year"] if meta.get("year") else ""))
    if inst:
        bits.append(inst[0])
    if fund:
        bits.append("funder: " + fund[0])
    return ", ".join(bits)


def tag(ev, meta=None, verified=None):
    """The grade tag that goes next to a line in the finding."""
    if not ev:
        return ""
    bits = [ev.get("grade", "background")]
    if ev.get("n"):
        bits.append("n=%d" % ev["n"])
    if ev.get("p") is not None:
        bits.append(("p<%g" if ev.get("sig") is not False else "p=%g") % ev["p"])
    elif ev.get("sig") is True:
        bits.append("significant")
    elif ev.get("sig") is False:
        bits.append("not significant")
    if ev.get("effect"):
        bits.append("effect: " + ev["effect"])
    if ev.get("polarity") == "for":
        bits.append("supports the claim")
    elif ev.get("polarity") == "against":
        bits.append("against the claim")
    bits += list(ev.get("tags") or [])
    w = who_ran(meta)
    if w:
        bits.append(w)
    if verified is False:
        bits.append("not verified")
    return "[" + " | ".join(bits) + "]"


def causal_line(ev):
    """One plain line: which confounders the text names. Empty for non-experiments."""
    if not ev or RANK.get(ev.get("grade"), 0) < EMPIRICAL_FROM:
        return ""
    named, missing = ev.get("conf_named") or [], ev.get("conf_missing") or []
    if not named and not missing:
        return ""
    return "confounders named: %s; not named: %s" % (", ".join(named) or "none", ", ".join(missing) or "none")


# ------------------------------------------------------------------ belief (odds-form Bayes)
def study_weight(study):
    """Exponent on the LR: 1 = a full independent study. Halved for each reason to trust it less."""
    w = float(study.get("w", 1.0))
    for flag in ("preprint", "coi", "same_group"):
        if study.get(flag):
            w *= 0.5
    if study.get("n") and study["n"] < 10:
        w *= 0.5
    if study.get("retracted"):
        w = 0.0
    return w


def belief(studies, prior=0.5):
    """Odds-form Bayes over studies (one entry per study: its strongest directional claim).
    studies: [{"grade", "polarity", "n", "preprint", "coi", "same_group", "retracted", "label"}].
    Returns {"prior", "posterior", "n_for", "n_against", "ledger": [(label, grade, polarity, factor)]}."""
    odds = prior / (1.0 - prior)
    ledger, n_for, n_against = [], 0, 0
    for s in studies:
        pol, g = s.get("polarity"), s.get("grade", "background")
        if pol not in ("for", "against") or LR.get(g, 1.0) == 1.0:
            continue
        factor = LR[g] ** study_weight(s)
        if factor == 1.0:
            continue
        fresh = 0 if s.get("same_group") else 1         # "the same people again" moves the odds, not the count
        if pol == "against":
            factor = 1.0 / factor
            n_against += fresh
        else:
            n_for += fresh
        odds *= factor
        ledger.append((s.get("label", "?"), g, pol, round(factor, 3)))
    odds = min(max(odds, 1e-6), 1e6)
    return {"prior": prior, "posterior": round(odds / (1.0 + odds), 3), "n_for": n_for,
            "n_against": n_against, "ledger": ledger, "log_odds": round(math.log(odds), 3)}


def belief_line(b, about=""):
    what = "the claimed effect%s is real" % ((" on " + about) if about else "")
    if not b or not (b["n_for"] or b["n_against"]):
        return ("BELIEF that %s: no number -- I found no study with a direction (for or against) to weigh." % what)
    return ("BELIEF that %s: %.2f (start %.2f; %d independent group(s) for, %d against; "
            "hand-set weights, a rule of thumb, not a meta-analysis)"
            % (what, b["posterior"], b["prior"], b["n_for"], b["n_against"]))
