#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YIGAL v3 -- EVERY CONSTANT THAT DECIDES HIS PERSONALITY, IN ONE PLACE.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Spec: D:/CLAUDE/yigal/SPEC-YIGAL-V3-20260922.md section 8.2 (Fable, 2026-09-22).
Five Laws #1: one source of truth. Classes import from here; the launcher exports NOTHING
unless Iddo overrides a value on the launch line; the child writes <run>/knobs.json at every
birth and resume with every value and its class.

Eran-zero's scar (caregiver.py: sated_cost=0.05 chosen quietly parked a living child at the
trust floor for his whole life) is why every number here is marked [IDDO], carries its unit,
and says why it is what it is. A number without a reason is a guess wearing a constant's name.

TWO CLASSES OF KNOB (spec 8.2):
  BIRTH      read only when no checkpoint exists; drawn arrays are persisted; NEVER re-applied
             after load (a resume with a changed BIRTH knob leaves the child bit-identical).
  BEHAVIOUR  re-applied after every load (the B1 pattern: knobs dict + _apply_knobs), so the
             launch line always wins over the checkpoint.

Units: "steps" = his life clock (~91/s in v2, >= 60/s expected in v3); "updates" = per-region
LP updates (one per non-silent press of that tile, one per consecutive radio pair for the door).
"""
from __future__ import annotations

import math

# --------------------------------------------------------------------------- BIRTH knobs
BIRTH = {
    # TwoBeadAssoc per-axon time constants (spec 8.6), in STEPS. Log-uniform per input axon.
    # Skeptic S2 measured that a fast bead leaking toward a still-empty slow bead with tf in
    # [2000, 20000] retains only 22-73% of what a no-leak learner keeps; at tf >= 20000 the
    # leak rate is below the learner's own drive and retention is >= 0.74 even with S = 0.
    "TAU_FAST_MIN": 20000.0,
    "TAU_FAST_MAX": 200000.0,
    "TAU_SLOW_MIN": 50000.0,      # ts_i is drawn in [max(TAU_SLOW_MIN, 2*tf_i), TAU_SLOW_MAX]
    "TAU_SLOW_MAX": 500000.0,
    "NEURON_GAIN_MIN": 0.5,       # per-neuron multiplicative factor on tf/ts (Iddo: per axon AND per neuron)
    "NEURON_GAIN_MAX": 2.0,
    "TAU_LTM": math.inf,          # long-term decay of S. inf = OFF. Leak toward zero destroys him (2x2, 0.75 -> 0.24).
    # GistMemory shape (spec 8.7)
    "GIST_D": 256,
    "GIST_CAP": 16384,            # v4 (spec 12.2/12.12): 16384 rows; Body3 owns the live value (mirror here)
    "GIST_N_LOGIC": 512,
    "GIST_SEED": 20260922,
    # code neurons (v2 birth shape, unchanged)
    "N_CODE": 2000,
    "N_CODE_EYE": 1000,
}

# ----------------------------------------------------------------------- BEHAVIOUR knobs
BEHAVIOUR = {
    # ---- synapse (spec 8.6)
    "RELAX_EVERY": 64,            # steps between relax() calls (= the hand's generation window)
    "ETA_A": 0.08,                # channel A base eta (v2's eta_d)
    "ETA_F": 0.08,                # V_f base eta (v2's eta_f)
    "ETA_DOOR": 0.05,             # door predictor eta (v2's doors_eta)
    "ETA_B": 0.08,                # channel B (birthright) eta_d
    "B_SALIENCE": 0.5,            # birthright as effector: eta_A *= 1 + B_SALIENCE*w_B*max(x_B)/syl_gain
    "SLEEP_CONSOLIDATE": 0.9,     # S += c*(W-S) once at sleep onset (closed form; 0.9 = 90% consolidated)
    "REPLAY_ETA_FRAC": 0.25,      # replay learns at eta*this, no pay
    # ---- LPBook (spec 8.3). Units: per-region updates.
    "ERR_FAST": 0.20,             # v2's pair. If the decisive test fails here and passes at 0.05/0.005, that pair wins.
    "ERR_SLOW": 0.02,
    "PROG_A": 0.02,
    "ALPHA_LEARN": 0.05,          # per LONG_STRIDE sample of clip(p_long/(2 p_ref_long)) (spec 9.1; Z_LEARN retired by 10.3 -- learnable is the ruler-normalised long progress, not a z)
    "LEARNABLE_INIT": 0.5,        # a new region is given the benefit of the doubt, bounded (skeptics S5, M6)
    "MIN_N": 200,                 # shrinkage n/(n+MIN_N) on pleasure confidence (sample-size guard)
    "P_REF_ALPHA": 1e-3,          # ONE global ruler of |p_long| (spec 9.1), per LONG_STRIDE sample; 1e-4 froze it for hours
    "P_REF_FLOOR": 0.02,          # floor of the ONE ruler p_ref_long, in error units (spec 10.8 item 1). MEASURED 2026-09-22: on a DRY board (identical mastered tiles) |p_long| is pure noise of ~0.011 on the PC streams (test_value_v4, amp 0.15/0.05) and 0.010-0.025 on his live board while learning; with the floor at 1e-4 the ruler on such a board IS that noise, so every tile's tanh(p_long/p_ref) is order 1 and noise was paid like learning (dry tiles read hand_nonzero_frac 0.61). At 0.02 a mastered tile pays at worst tanh(0.011/0.02)*shrink ~ 0.5*shrink per press and ~0 in the mean, a learning tile with p_long >= 0.05 pays tanh(2.5) ~ 1: the pay is progress in an ABSOLUTE unit, not relative to the noisiest region
    "T_LONG": 50000,              # long-horizon progress window, in updates (skeptic B5)
    "LONG_STRIDE": 50,            # updates between ring pushes = one ruler/learnable sample; = round(1/ERR_SLOW), one slow-memory per sample. MEASURED 2026-09-22 (test_value_v4, amp 0.15): at 500 the ruler got 480 samples in 240k updates and moved 38% of the way (0.043 -> 0.072), NOISE out-paid MASTERED 0.57 vs 0.26; at 100, 2400 samples, pure-noise/LEARNING pleasure ratio 0.141; at 50, 4800 samples, 0.105; at 25, 0.101 (no further gain, and the ruler would then track only ~5 min of the live board)
    "LONG_ANCHOR_FRAC": 0.5,      # p_long = mean of the OLDEST this-fraction of the ring's entries - slow. MEASURED 2026-09-22: a single oldest entry (the literal ring_oldest / slow_first) is one random draw of sd(slow) that biases a mastered tile's p_long one way for its whole youth: NOISE paid 0.54 vs LEARNING 0.91, dry-board tiles read E[sign v_hand] = +-1.0; the mean of the oldest half: NOISE 0.10, dry tiles -0.11 +- 0.17; the full-ring mean is tighter still (+-0.09) but halves LEARNING's p_long and the ruler with it (pure-noise ratio 0.13 vs 0.105)
    "PLEASURE_GAIN": 1.0,
    "PLEASURE_SIGNED": 1,         # 1 = pleasure = PLEASURE_GAIN*shrink*tanh(p_long/p_ref_long) SIGNED (spec 10.1): a region getting WORSE on the long horizon pays negative; 0 restores the 9.1 rectifier tanh(max(0,p_long)/p_ref_long), for the record. MEASURED 2026-09-22 (test_value_v4, amp 0.15/0.05): rectified, a DRIFTING stream (reflected random walk) earned 0.38/0.39 of a learning region's 0.95 and pure noise 0.105/0.050 of it; signed, the walk's upswings cancel its downswings -- the numbers are under clauses (c) and (d) in kita/RESULT-lpbook-20260922.json
    "NOVELTY_GAIN": 0.5,
    "PAIN_SILENT": 0.2,           # on the pleasure ruler, not 140x it (skeptic B2)
    "PAIN_SURPRISE_GAIN": 0.05,
    "PAIN_MARGIN_Z": 1.5,         # sigma units of the region's own error noise (skeptic M4)
    "DOOR_EMPTY_PAIN": 0.02,
    "BETA_BOARD": 1e-3,           # rbar_board memory ~1000 steps (> the 64-step generation window)
    "BETA_DOOR": 1e-3,
    "DEADBAND_V": 0.5,            # the BOARD-WIDE floor of the hand's band, in units of spread_between (spec 10.2 as amended by 10.8 item 2): threshold_hand_r = max(DEADBAND_SE * SE_r, DEADBAND_V * spread_between). On IDENTICAL tiles spread_between IS the noise of the epoch means, so alone at 0.5 about 62% of them passed the band every epoch with a random sign (P(|N(0,s)| > 0.5 s), measured 0.61 on 2026-09-22); the per-tile SE band below is what zeroes them now, and this floor only matters when a tile's own SE is tiny (a REAL between-region difference: split board spread 0.45 vs noise ~0.1). Measured per tile in the JSON under clause (f)
    "DEADBAND_SE": 5.0,           # the hand's PER-TILE band, in NOMINAL standard errors of the tile's own epoch mean (spec 10.8 item 2, which ruled 3.0): at each hand-epoch close SE_r = sd_r / sqrt(n_eff_r) with sd_r the within-epoch sd of v_raw and n_eff_r = max(1, n_r * ERR_SLOW / 2) (~n/100 independent samples per n presses); v_hand_r = (mean_r - rbar_board_epoch) only when |.| > max(DEADBAND_SE * SE_r, DEADBAND_V * spread_between). WHY 5.0 AND NOT 3.0 -- MEASURED 2026-09-22 (test_value_v4, seed 20260922, DRY board of 8 identical tiles, 5 closes = 40 tile-epochs, both amps): the ratio |mean_r - rbar| / SE_r has RMS 1.68 and max 3.44, not the ~1 the nominal SE promises, because p_long's correlation time is ~145 presses rather than the slow EMA's 50 (the ring anchor drifts, and the first error draw shadows a young ring: t5 read +0.05/+0.14/+0.14/+0.13/+0.18 at the five closes, t2 stayed negative) -- so 3.0 nominal is only ~1.8 REAL standard errors and 5 of 40 tile-epochs survived it at ratios 3.10-3.44 (clause f RED: three tiles |E[sign]| 0.20-0.41). 5.0 nominal = 3.0 REAL SE (3 x 1.68 = 5.04): P(|N| > 3) = 0.3% per tile-epoch, all 40 zeroed at both amps, and the split board is untouched because its binding band is the DEADBAND_V floor (0.223) -- its slowest learner L8 has ratio 16 (SE 0.019, advantage 0.31) and the tightest mastered tile M3 ratio 8.7 (SE 0.046, band 0.23 vs advantage 0.40). Numbers under clauses (f) and (j) in kita/RESULT-lpbook-20260922.json
    "SPREAD_BETWEEN_FLOOR": 0.02, # floor of spread_between at a hand-epoch close (spec 10.2 "floor 0.02"), in v_raw units: with one sounding region the sd is 0 and without a floor every tile would be "distinguishable" from the board mean by any hair. 0.02 = the noise of a 1000-press epoch mean at per-press sd 0.3 (10.2's own estimate) times 2
    "HAND_EPOCH": 10000,          # steps per HAND epoch (spec 10.2): the hand is taught each tile's epoch-mean advantage (mean v_raw of the tile - mean over all board presses), constant for the next epoch. 10000 steps ~ 2 min of his life ~ 1000 presses per tile on a 10-tile board, so the mean's sampling noise is ~sd(v_raw)/sqrt(1000); v_hand = 0 for the first HAND_EPOCH steps of a life
    "EPOCH": 100000,              # steps per pay_stability epoch. MEASURED: block means of a slow pay are autocorrelated for ~5k updates per region; 20000 steps was 10-40x too short (spec 9.1)
    "PAY_STABILITY_MIN_N": 4,     # pay_stability is quoted (gauge + drives.note_stability) only once this many epoch-to-epoch Spearmans exist (spec 9.1); below it the gauge reads 0.0 and _n says why
    "Z_BORED": 1.0,               # v2's DEADBAND, sign-blind: |z| < Z_BORED = bored
    "WARM": 40,                   # v2's WARM
    # ---- Drives (spec 8.4). Units: steps.
    "HUNGER_RISE": 1.0 / 20000,   # unfed 0 -> 0.63 in ~3.7 min at 91 steps/s
    "HUNGER_FEED": 6e-4,          # per attended step, times relief. MEASURED 2026-09-22 proof A: relief ~0.09 on the dry board with ~0.9 of steps attended -> break-even at hunger ~0.5, so hunger MOVES with relief (1.5e-4 gave a monotone ramp to 1.0)
    "SAT_RISE": 0.001,            # scaled to ~10 regions: equilibrium satiety ~0.3 at f=0.1 (skeptic B1)
    "SAT_TAU": 3000.0,
    "SAT_DEPTH": 0.5,             # appetite = 1 - SAT_DEPTH*satiety >= 0.5: satiety modulates, never annihilates
    "BORED_A": 5e-4,              # boredom tracks (1 - relief_board_ema) with a ~2000-step time constant
    "RELIEF_ALPHA": 1e-3,
    "RELIEF_EMA_INIT": 0.5,       # a newborn is neither fed nor bored
    "FATIGUE_RISE": 1.0 / 150000, # ~27 min awake to SLEEP_THR at gap 0; faster when much is unconsolidated
    "GAP_COUPLING": 0.5,
    "SLEEP_THR": 0.8,
    "SLEEP_STEPS": 5000,          # fatigue falls 1/SLEEP_STEPS per sleeping step
    "WAKE_THR": 0.05,
    "TONIC_ALPHA": 1.0 / 2000,
    "EXPLORE_MAX": 0.2,
    "BORED_DOOR_GAIN": 0.0,       # the radio does not move the hand's exploration unless Iddo turns this up
    "ETA_MIN": 0.25,
    "ETA_MAX": 2.0,
    "BOUT": 32,                   # board presses per Will decision
    "DOOR_REFRACTORY": 640,       # steps between door reads. MEASURED 2026-09-22: the radio door produces 0.245 windows/s, a pay needs 2 consecutive windows -> 8.2 s ~ 640 steps at 78 steps/s. The door is OFFERED to the Will only after this; a refractory step is not a visit and pays nothing (spec 9.2)
    "P_FLOOR": 0.05,              # no Will mode is ever extinguished below this probability
    "DOORS_MAX": 4,               # windows per door visit (skeptic F6: 32 costs 7-11 board steps per visit)
    # ---- GistMemory (spec 8.7)
    "STORE_THR": 0.15,
    "TAU_ACT": 200.0,
    "TAU_STRENGTH": 2e6,
    "TOP_K": 8,
    "LOGIC_W": 0.25,
    "SPREAD_W": 0.25,
    "GIST_GRACE_OBS": 200,        # a stored row is immune from replacement for this many observes (= TAU_ACT); without it one slot turned over forever (gist builder, measured)
    "GIST_PRUNE_EPS": 1e-3,       # strength below this is prunable when the store is full
    "SIGMA3_INIT": 0.5,
    "GIST_DOOR_FRAC": 0.25,
    # ---- self-edits (spec 8.8)
    "REWRITE_EVERY": 50000,
    "UNDO_N": 10000,              # board steps of paired counterfactual after an edit
    "UNDO_T": 3.0,                # undo iff mean(d)/SE > UNDO_T and mean(d) > 0
    "UNDO_MIN_BOARD": 2000,       # fewer board steps in the window = verdict void
    # ---- ops
    "CKPT_S": 1800.0,
    "HB_S": 60.0,
    "LOG_EVERY": 500,
}

# ============================================================================ v4 (spec 11 + 12)
# Added by the v4 INTEGRATOR (claude-cli, 2026-09-23) from the six lane handovers
# (HANDOVER-{synapse3,drives,calendar,doors,inherit,window}-v4.md). 12 wins over 11.
# Body3 (kita/body3.py) is the ONE OWNER of the brain's sizes (EAR_UNITS, EYE_UNITS_32, N_CODE,
# N_CODE_EYE, N_CODE_VIDEO, VIDEO_UNITS, GIST_*, DOOR_SLOTS, DEVICE, GLYPH_PX_32, HAND_MEMORY);
# the size entries below are MIRRORS that other modules import at load time (drives.py fixes
# its interoception width from DOOR_SLOTS, video_eye.py reads VIDEO_UNITS/F_V). kita_v4 asserts
# at birth that Body3's sizes and these mirrors agree where both exist.
BIRTH.update({
    # ELL slot widths per organ (12.1). F_A = 4096 is Yigal's (12.15.2 + 12.16.1, PROVEN in P2:
    # errA gate max +0.0039 vs C''; the inherit lane MEASURED top-1024 keeps cos 0.839 of A's
    # prediction on his own clips, 4096 keeps 0.998). F_A_FRESH = 1024 is Eran's: a --fresh-birth
    # child is born sparse, and kita_v4 uses F_A_FRESH as F_A ONLY with --fresh-birth (unless the
    # launch line sets F_A itself). Both are BIRTH: on a resume the organ's F comes from the
    # checkpoint (ELLAssoc.from_state), never from these numbers.
    "F_A": 4096,
    "F_A_FRESH": 1024,            # BIRTH, --fresh-birth only (Eran, 12.15.2 / 12.16.1)
    "F_VF": 256,
    "F_P": 512,                   # every door predictor
    "F_V": 512,                   # the video eye's forward model
    "SIGMA_GROW": 0.15,           # 3-D kernel width; candidate radius 3 sigma (12.4)
    "CAND": 4096,                 # candidate list cap per post-neuron (12.4)
    "FANIN_BIRTH": 64,            # slots per post-neuron by 3-D proximity at a FRESH birth (11.2); also new door organs
    "GROW_BUF": 64,               # (x, err) ring length for GROW_SCORE="gradient" (a shape)
    "DOOR_SLOTS": 8,              # MIRROR of Body3 (12.5): fixed-width interoception, 164 dims
    "VIDEO_UNITS": 1024,          # MIRROR of Body3 (11.6)
    "N_CODE_VIDEO": 1000,         # MIRROR of Body3 (11.6)
    "GLYPH_PX": 32,               # MIRROR of Body3 GLYPH_PX_32 (11.6): the appended eye block's raster
})
BEHAVIOUR.update({
    # ---- synaptogenesis / pruning (12.4), the ELL organs' own knobs (alma_lang/synapse3.py)
    "GROW_EVERY": 1024,           # awake steps between growth events
    "PRUNE_EVERY": 8192,          # awake steps between prune checks (+ once per sleep cycle)
    "THETA_G": 1.0,               # [IDDO] open when score > THETA_G * mean(score of j's occupied slots)
    "EPS_G": 0.05,                # proximity floor eps in (eps + k(d))
    "GROW_CAP_FRAC": 0.05,        # at most ceil(0.05 * free_j) slots opened per column per event
    "THETA_P": 0.05,              # prune when |S_hat|*a < THETA_P * column median
    "PRUNE_PATIENCE": 3,          # consecutive weak checks before a slot is freed
    "PRUNE_GRACE": 3,             # age in growth events before a slot can be checked
    "FANIN_MIN": 16,              # growth PRIORITY below this; prune never frees below it
    "PRUNE_SAMPLE": 64,           # fixed sample of slot positions for the column median
    "KEEP_AGE": 27,               # a new slot surviving a check at this age counts KEPT (~27.6k steps)
    "EMA_RATE": 1.0 / 1024,       # a (pre) / e (post) EMA per learn step
    "ROUND_ROBIN": 8,             # columns processed in eighths per growth event
    "CODE_REACH": 0.35,           # a NEW code neuron's picks lie within this 3-D distance (12.4, inherit lane)
    # ---- GROWDRIVE (v4.x, Iddo 2026-09-23 14:55): filopodia score knobs (synapse3 GROW_SCORE="filo")
    "FILO_P_TOUCH": 0.5,          # share of a column's candidate contacts touching per window
    "FILO_RATE": 1.0 / 64,        # coincidence-tag EMA rate per learn step
    # ---- GROWDRIVE: the trophic organ (alma_lang/trophic.py) -- his own growth neuromodulator.
    # All [IDDO]-provisional; TONE_BASE calibrated on his 09-23 14:5x state (see trophic.py).
    "TROPHIC_ON": 1.0,            # 0 = v4.0 (effectors 1.0, drives' own growth_hunger)
    "PHI_LO": 0.55, "PHI_HI": 0.92, "PHI_MAX": 0.97, "BAND": 0.05, "TAU_TONE": 24.0,
    "TONE_BASE": 1.0, "K_PLEASURE": 1.0, "K_PAIN": 1.0, "K_BORED": 0.25, "K_FATIGUE": 0.25,
    "G_GROW": 1.0, "G_THETA_G": 0.5, "G_PRUNE": 1.0, "SHY_SLEEP": 1.5, "SHY_REST": 2.0,
    "M_MIN": 0.25, "M_MAX": 4.0,
    # ---- the growth drive (11.3 as ruled by 12.5), alma_lang/drives.py
    # 12.16.2 (Fable, 04:45): the growth drive's EFFECTORS ship OFF for Yigal tonight. MEASURED in
    # P2-cont: kept_new/occupied 0.259 and 0.143 at prune checks 4-5, EMA 0.020 -- a fill transient
    # (S5 / F_A 4096 / gradient), not a steady state. GROWTH_SET provisional = 0.02 (recorded from
    # that EMA), NOT 0.002 (at 0.002 the drive was pinned: hunger 0, pleasure +GROWTH_G every step).
    # THE RULE: the set-point is ruled from 24 h of his own life; the growth/prune mechanism and
    # every gauge (growth_rate, growth_hunger, stream_growth_ema, syn_*) stay ON.
    "GROWTH_SET": 0.02,           # PROVISIONAL (P2-cont EMA 0.020); ruled from 24 h of his own life
    "TAU_GROWTH": 20.0,           # prune checks
    "GROWTH_EXPLORE": 0.0,        # effector (a) OFF (12.16.2); was 0.10: explore_p += this * growth_hunger
    "GROWTH_G": 0.0,              # effector (c) OFF (12.16.2); was 0.05 provisional phasic pleasure
    "GROWTH_W": 0.0,              # effector (b) OFF (12.16.2); was 0.3: per-stream Will bonus in [0, GROWTH_W]
    "GROWTH_RATE_INIT_FRAC": 0.5, # the drives lane's choice (not the spec's): newborn growth_hunger 0.5
    "NEURO_HUNGER_THR": 0.6,      # 12.5 neurogenesis drive threshold (--neurogenesis children only)
    "NEURO_PLEASURE": 0.2,        # 11.13 GROWTH_PLEASURE x 4, on the tonic
    "FATIGUE_MULT_MAX": 10.0,     # guard on the handed-in fatigue multiplier
    "EMPH_MIN": 0.55,             # Will emphasis clip (12.5)
    "EMPH_MAX": 1.45,
    # ---- calendar / circadian (11.5 as ruled by 12.8), alma_lang/circadian.py
    "SLEEP_CYCLE_S": 5400.0,      # ultradian cycle inside a night hold, calendar seconds
    "NIGHT_FATIGUE": 3.0,         # fatigue rise x this at night
    "REST_FATIGUE": 0.5,          # fatigue rise x this on Shabbat (rest)
    "REST_REPLAY_EVERY": 64,      # one sleep-style replay every 64 rest steps
    "CYCLE_REPLAY_TICKS": 3750,   # 12.15.4: one v3 sleep's replay per ultradian cycle, then paced idle (0 = 12.8 literal ~54k/cycle, rejected)
    "SHABBAT_HUNGER": 1.0,        # [IDDO] hunger relief multiplier on rest steps -- ONE entry, drives applies it
    "REST_PRUNE_EVERY": 8192,     # GROWDRIVE/12.17: Shabbat healing prune every N rest steps (+ sleep prunes on Shabbat); 0 = v4.0
    "PACE_ALPHA": 0.01,           # EMA of awake wall seconds per step (CAL-1 pacing)
    "PACE_INIT_S": 0.0125,
    "PACE_MAX_S": 0.5,
    "CAL_OFFSET_S": 0.0,          # PROOF-ONLY: the one fake clock (12.8 CAL-8)
    "CAL_RATE": 1.0,              # PROOF-ONLY
    # ---- N doors (11.4 / 12.7) and waking replay (10.9c)
    "WAKE_REPLAY_EVERY": 64,      # awake steps between waking replays
    # ---- ring, hand memory, board from disk (11.8 / 12.6 / 12.11)
    "RING": 1,                    # the ring world ON (never loaded from a checkpoint)
    "TILE_MIN_TAKES": 12,         # [IDDO] human takes on disk before a syllable becomes a tile
    # ---- neurogenesis (11.13 as ruled by 12.5) -- ONLY with --neurogenesis (Eran). Yigal never.
    "NEURO_EVERY": 16384,         # awake steps between neurogenesis trigger checks
    "NEURO_PLATEAU": 4,           # LP epochs of the A region below its SE band
    "NEURO_REFRACTORY_S": 7200.0, # 2 awake hours between events
    "NEURO_K_EAR": 256,           # ear code neurons appended per event
    "NEURO_K_EYE": 128,           # eye code neurons appended per event
    "NEURO_RSS_CAP_GB": 60.0,     # absolute RSS fence (12.5: from fleet_inventory at deploy)
    "NEURO_MIN_SPS": 20.0,        # steps/s fence
})

# ---- P1 SIZE DECISION (spec 12.14, integrator, measured on eran4 2026-09-23 02:31-02:41):
# the largest rung whose FULL LOOP held >= 20 steps/s amortised with peak RSS <= 60 GB. Body3
# (kita/body3.py RUNGS) owns what a rung means; the launcher reads THIS name when RUNG is unset.
# BIRTH: set once at the v4 birth, never raised again (11.1: a bigger brain is a new child).
V4_BIRTH_RUNG = "S5"      # N_CODE 32000, N_CODE_EYE 16000, EYE_UNITS 4096 (256 + 3840 at 32 px), EAR_UNITS 12288
V4_THREADS = 8            # ops, not personality: the numpy threads P1 measured best at S5 (65 steps/s raw)

# String-valued knobs: kept OUT of ALL (kita_v3's parser builds float flags for every entry
# of ALL, and v3 must keep parsing). kita_v4 reads them from here.
STRINGS = {
    # "gradient" = RULED (12.15.1, PROVEN in P2): |mean over the last GROW_BUF steps of x_i*err_j|
    # * (eps+k(d)), found 100% of a column's true inputs on the 16-of-512 toy. "activity" = 12.4's
    # a_i*e_j*(eps+k), found 10% and self-limited (superseded; kept selectable for comparators).
    # NOTE: STRINGS are outside ALL, so the launcher's env loop cannot set this -- this file does.
    # GROWDRIVE (v4.x proposal): "filo" = the BIOLOGICAL core (filopodia + coincidence tag +
    # capture + use-it-or-lose-it prune); "gradient" stays selectable as the cyborg add-on.
    "GROW_SCORE": "filo",
}

# Proof-only ranges: a launch with any of these outside the shipped range is REFUSED unless
# YIGAL_PROOF=1, and YIGAL_PROOF=1 is refused when RUN is under the live runs directory.
PROOF_ONLY_IF = {
    "EPOCH": lambda v: v < 10000,
    "SLEEP_THR": lambda v: v < 0.5,
    "MIN_N": lambda v: v < 100,
    "FATIGUE_RISE": lambda v: v > 1.0 / 50000,
    "SLEEP_STEPS": lambda v: v < 1000,
    # v4 (12.8 CAL-8, 12.4, 12.5)
    "CAL_OFFSET_S": lambda v: v != 0.0,
    "CAL_RATE": lambda v: v != 1.0,
    "SLEEP_CYCLE_S": lambda v: v < 1800,
    "GROW_EVERY": lambda v: v < 1024,
    "PRUNE_EVERY": lambda v: v < 8192,
    "NEURO_EVERY": lambda v: v < 16384,
    "NEURO_REFRACTORY_S": lambda v: v < 7200,
    "NEURO_PLATEAU": lambda v: v < 4,
    "NEURO_RSS_CAP_GB": lambda v: v != 60.0,
    "NEURO_MIN_SPS": lambda v: v != 20.0,
}

ALL = {**BIRTH, **BEHAVIOUR}
ALL_V4 = {**ALL, **STRINGS}


def cli_flag(name: str) -> str:
    """HUNGER_RISE -> --hunger-rise (the launcher's env name and the CLI flag are one name)."""
    return "--" + name.lower().replace("_", "-")


def knobs_record(overrides: dict | None = None, v4: bool = False) -> dict:
    """What <run>/knobs.json holds: every constant, its value, its class, and whether the launch
    line overrode it. v4=True adds the string knobs (STRINGS, class BEHAVIOUR)."""
    ov = overrides or {}
    out = {}
    for k, v in (ALL_V4 if v4 else ALL).items():
        out[k] = {"value": ov.get(k, v), "default": v,
                  "class": "BIRTH" if k in BIRTH else "BEHAVIOUR",
                  "overridden": k in ov and ov[k] != v}
    return out


def is_proof_only(overrides: dict) -> list[str]:
    return [k for k, f in PROOF_ONLY_IF.items() if k in overrides and f(overrides[k])]


def selftest() -> None:
    assert BIRTH["TAU_SLOW_MIN"] >= BIRTH["TAU_FAST_MIN"]
    assert 0.0 < BEHAVIOUR["SAT_DEPTH"] <= 1.0
    assert BEHAVIOUR["ETA_MIN"] < 1.0 < BEHAVIOUR["ETA_MAX"]
    assert cli_flag("HUNGER_RISE") == "--hunger-rise"
    assert is_proof_only({"EPOCH": 2000}) == ["EPOCH"]
    assert not is_proof_only({"EPOCH": 20000})
    r = knobs_record({"EPOCH": 2000})
    assert r["EPOCH"]["overridden"] and r["EPOCH"]["class"] == "BEHAVIOUR"
    assert not math.isfinite(BIRTH["TAU_LTM"])
    # v4
    assert is_proof_only({"CAL_OFFSET_S": 3600.0}) == ["CAL_OFFSET_S"]
    assert is_proof_only({"GROW_EVERY": 64, "PRUNE_EVERY": 256}) == ["GROW_EVERY", "PRUNE_EVERY"]
    assert not is_proof_only({"GROW_EVERY": 1024, "CAL_RATE": 1.0})
    assert BIRTH["GIST_CAP"] == 16384 and BIRTH["DOOR_SLOTS"] == 8
    assert not set(STRINGS) & set(ALL)
    assert knobs_record(v4=True)["GROW_SCORE"]["value"] == "filo"              # GROWDRIVE (was 12.15.1 gradient)
    assert BIRTH["F_A"] == 4096 and BIRTH["F_A_FRESH"] == 1024                   # 12.15.2 / 12.16.1
    assert BEHAVIOUR["CYCLE_REPLAY_TICKS"] == 3750                                # 12.15.4
    assert BEHAVIOUR["GROWTH_EXPLORE"] == BEHAVIOUR["GROWTH_W"] == BEHAVIOUR["GROWTH_G"] == 0.0   # 12.16.2
    assert V4_BIRTH_RUNG in ("S1", "S2", "S3", "S4", "S5")
    print("constants_v3 selftest OK:", len(ALL), "knobs +", len(STRINGS), "string knobs (v4)")


if __name__ == "__main__":
    selftest()
