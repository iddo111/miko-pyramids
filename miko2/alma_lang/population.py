"""ALMA-neuronal v0.13 -- STOCHASTIC units + MASSIVELY PARALLEL population search on the GPU.

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

Iddo 2026-09-19 04:32 (via coordinator): "use the DGX hardware for stochasticity and
neurons that fire randomly". This file is that requirement as code:
  (a) units are STOCHASTIC: fire ~ Bernoulli(sigmoid((pot - theta)/tau)); noise is a
      feature. `stochastic=False` gives the deterministic twin (fire = pot >= theta) for
      the measurable comparison.
  (b) a POPULATION of P variants (weights AND structure masks) is evaluated in ONE batched
      pass per beat on the GPU (torch; CPU fallback identical in math). Structure search =
      mutation + truncation selection on the VERDICT only; weights also settle by the
      local three-factor rule (pre * signed-post eligibility * sign(verdict)) -- both
      switchable so each ingredient is measured alone.
  (c) Rosenblatt ch.13 thm 1 / s26.4 (ROSENBLATT-DIGEST-20260919.md): deterministic
      local credit assignment can fail on symmetric units; randomness is required.
      Here randomness enters twice: firing (a) and mutation (b).

BIAS DECLARED: I expect BOTH twins to solve XOR with population search; I expect the
stochastic twin to be SLOWER on XOR (noise costs verdicts) and to earn its keep only
where exploration matters (Kita Aleph). The fingerprint is built to show that, not to
crown a winner.

PRE-REGISTERED FALSIFIERS (tests/test_population_xor.py; T=1 XOR, verdict-only, budget
16000 episodes per individual, P=256, 8 starts x 3 seeds, start solved = >= 2/3 seeds):
  F1  v0.13-stochastic (search+local, stochastic units) < 6/8 starts  => v0.13 WRONG.
  F2  stochastic mean episodes-to-solve > 2x deterministic on >= 5/8 starts
      => "stochastic firing costs on XOR" is signed; keep it only if Kita shows a gain.
Yigal's law: live hidden units (any incoming strand) = his size; masks = his shape.
ANTI-CHEAT: no autograd, no target read; only the verdict scalar per individual.
"""
from __future__ import annotations

import torch

try:                                        # Yigal: package tree
    from alma_lang import entropy as _entropy
except ImportError:                         # Eran-zero: flat tree
    import entropy as _entropy

ALLOWED = None  # built per shape


def _allowed_mask(n_in: int, n_hid: int, n_out: int, device) -> torch.Tensor:
    """[N, N] bool: src->dst allowed for in->hid, in->out, hid->out (2-beat net)."""
    n = n_in + n_hid + n_out
    m = torch.zeros(n, n, dtype=torch.bool, device=device)
    m[:n_in, n_in:n_in + n_hid] = True
    m[:n_in, n_in + n_hid:] = True
    m[n_in:n_in + n_hid, n_in + n_hid:] = True
    return m


class Population:
    """G worlds x P individuals, each an (N x N) masked weight matrix + thresholds."""

    def __init__(self, n_in: int, n_out: int, n_hid: int = 8, P: int = 256, G: int = 1,
                 seed: int = 0, stochastic: bool = True, tau: float = 0.25, theta: float = 0.5,
                 use_search: bool = True, use_local: bool = True, window: int = 4,
                 elite_frac: float = 0.25, sigma: float = 0.5, p_flip: float = 0.02,
                 eta: float = 0.05, lam: float = 0.9, density: float = 0.7,
                 fit_decay: float = 0.0, device: str | None = None,
                 fit_n_floor: float = 1.0, w_clip: float = 0.0, w_decay: float = 0.0,
                 whip_seed: int = 9091):
        # fit_decay (added 2026-09-21 for Kita v2, RC2): how much of the fitness evidence
        # survives a generation. 0.0 = the original behaviour (wipe: fitness is the mean of
        # at most `window` verdicts, which on a noisy verdict is a coin flip). >0 keeps a
        # decaying memory so selection sees more than one window of evidence.
        # THREE KNOBS ADDED 2026-09-21 (Yigal chain 2), every one of them defaulting to the
        # behaviour this file already had, so no existing caller changes by loading it:
        #   fit_n_floor  the divisor floor in _generation. 1.0 is what was written here, and
        #                it was written for INTEGER counts: with fit_decay=0.9 fit_n is
        #                fractional, and below 1 the "mean" silently becomes a SUM, so an
        #                individual with almost no evidence scores near 0 and outranks a
        #                tested one under all-negative evidence ("least-tested wins").
        #                A small floor (1e-6) makes it a real mean again.
        #   w_clip       hard bound on |W| after every update (0 = unbounded, as before).
        #   w_decay      multiplicative decay of W once per generation (0 = none, as before).
        #                Nothing bounded W: the local rule and the mutation both only ADD, so
        #                the hand hardens with age (mutation sigma and the local step shrink
        #                in relative terms). A decay is the gentle form; a clip is a cliff.
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # ENTROPY (Iddo 2026-09-21): in hardware mode this generator is re-keyed from
        # the kernel pool every ALMA_ENTROPY_REKEY ticks; in seeded mode it is
        # bit-identical to `torch.Generator(...).manual_seed(seed)`.
        self._ts = _entropy.get().torch_stream(int(seed), self.dev)
        self.gen = self._ts.gen
        self.n_in, self.n_hid, self.n_out = int(n_in), int(n_hid), int(n_out)
        self.N = self.n_in + self.n_hid + self.n_out
        self.P, self.G = int(P), int(G)
        self.stochastic, self.tau, self.theta = bool(stochastic), float(tau), float(theta)
        self.use_search, self.use_local = bool(use_search), bool(use_local)
        self.window, self.k_elite = int(window), max(1, int(P * elite_frac))
        self.sigma, self.p_flip, self.eta, self.lam = float(sigma), float(p_flip), float(eta), float(lam)
        self.fit_decay = float(fit_decay)
        self.fit_n_floor = max(1e-12, float(fit_n_floor))
        self.w_clip, self.w_decay = float(w_clip), float(w_decay)
        self.allowed = _allowed_mask(self.n_in, self.n_hid, self.n_out, self.dev)
        shape = (self.G, self.P, self.N, self.N)
        self.W = torch.randn(shape, generator=self.gen, device=self.dev)
        self.M = (torch.rand(shape, generator=self.gen, device=self.dev) < density) & self.allowed
        self.E = torch.zeros(shape, device=self.dev)                 # eligibility
        self.fit_sum = torch.zeros(self.G, self.P, device=self.dev)
        self.fit_n = torch.zeros(self.G, self.P, device=self.dev)
        self.fitness = torch.zeros(self.G, self.P, device=self.dev)
        self.step = 0
        self.generations = 0
        self._last_act = None
        self.stats = {"accepted_children": 0}
        # -------------------------------------------------------------- WHIPLASH (2026-09-21)
        # Every field here is INERT until whiplash() is called, and every one of them is
        # bit-identical-to-today when it is: tau_whip multiplies tau by exactly 1.0, refuge_mask
        # is None so `consequence` takes the same branch it always did, juv_until < 0 so
        # `_generation` truncates as it always did, and leader() IS best(). The whip generator
        # is built but never drawn from, so no existing stream moves. Design:
        # kita/WHIPLASH-DESIGN-20260921.md sections 4 and 9.
        self.whip_seed = int(whip_seed)
        self._wsrc = _entropy.get().torch_stream(self.whip_seed, self.dev)
        self.whip_gen = self._wsrc.gen           # NEVER an existing stream (design s3)
        self.tau_whip = 1.0                      # firing-temperature gain, 1.0 = off
        self.refuge_mask = None                  # [G,P] bool: frozen from the LOCAL rule
        self.juv_from = -1                       # generation the juvenile period began
        self.juv_until = -1                      # ... and the generation it ends (inclusive)
        self.lead_p = 0.0                        # rotating-leadership probability at juv_from
        self.whips = 0                           # cracks this population has taken

    # ------------------------------------------------------------- forward
    def _fire(self, pot: torch.Tensor, stochastic: bool) -> torch.Tensor:
        if stochastic:
            self._ts.tick()
            # tau_whip is 1.0 unless a whiplash is healing. `self.tau * 1.0` is exactly
            # self.tau in IEEE754, so the off path is bit-identical -- and a gain applied here
            # instead of overwriting self.tau means the BASE tau can never be lost through a
            # checkpoint taken mid-juvenile (it lives in cfg and is never rewritten).
            p = torch.sigmoid((pot - self.theta) / (self.tau * self.tau_whip))
            return (torch.rand(p.shape, generator=self.gen, device=self.dev) < p).float()
        return (pot >= self.theta).float()

    def rand(self, shape) -> torch.Tensor:
        """A uniform draw on THIS population's stream, with the hardware re-key clock advanced.

        Callers outside this file (kita_v2's HandPop draws the argmax tie-break noise for every
        press) used `torch.rand(..., generator=pop.gen)` directly, which takes hardware bits but
        never ticks the stream -- so a press could not move the re-key clock and, on a hand that
        presses far more often than it fires a generation, the pool was re-keyed later than the
        rekey_draws setting says. tick() is an integer increment in seeded mode and never
        touches the generator, so this is bit-identical to the direct call there."""
        self._ts.tick()
        return torch.rand(shape, generator=self.gen, device=self.dev)

    def forward(self, x: torch.Tensor, stochastic: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [G, n_in] (one input per world). Returns act [G,P,N] and out potential [G,P,n_out]."""
        st = self.stochastic if stochastic is None else stochastic
        Wm = self.W * self.M
        act = torch.zeros(self.G, self.P, self.N, device=self.dev)
        act[:, :, :self.n_in] = (x.to(self.dev).float() > 0.5).float()[:, None, :]
        pot_h = torch.einsum("gpi,gpih->gph", act[:, :, :self.n_in], Wm[:, :, :self.n_in, self.n_in:self.n_in + self.n_hid])
        act[:, :, self.n_in:self.n_in + self.n_hid] = self._fire(pot_h, st)
        pre = act[:, :, :self.n_in + self.n_hid]
        pot_o = torch.einsum("gps,gpso->gpo", pre, Wm[:, :, :self.n_in + self.n_hid, self.n_in + self.n_hid:])
        act[:, :, self.n_in + self.n_hid:] = self._fire(pot_o, st)
        self._last_act = act
        return act, pot_o

    def act_index(self, x: torch.Tensor) -> torch.Tensor:
        """Per individual: chosen output index [G,P] (argmax of potential, random tie-break)."""
        act, pot = self.forward(x)
        if self.n_out == 1:
            return act[:, :, -1].long()
        noise = self.rand(pot.shape) * 1e-6
        return torch.argmax(pot + noise, dim=-1)

    def best(self) -> torch.Tensor:
        """Index of the fittest individual per world [G]."""
        return torch.argmax(self.fitness, dim=-1)

    def leader(self) -> torch.Tensor:
        """WHO SPEAKS FOR THE POPULATION [G]. best() outside a juvenile period -- and outside
        one this draws nothing at all, so a run with whiplash off is bit-identical.

        Inside one, a uniformly random individual leads with probability lead_p*(1-progress),
        decaying linearly to 0 at the end of the period. Without this, truncation's leader is
        an elder whose lineage just filled the population, and a newcomer that proposes a
        different tile never gets to press it -- evidence only reaches individuals who agreed
        with whoever pressed (population law 6), so an unheard newcomer is unmeasurable and
        deleted. The landing is the decay: by the end of the juvenile period the leader is the
        fittest again, on evidence that the newcomers were actually given a chance to earn."""
        if self.juv_until < 0 or self.generations > self.juv_until:
            return self.best()
        span = max(1, self.juv_until - self.juv_from)
        progress = min(1.0, max(0.0, (self.generations - self.juv_from) / span))
        p = self.lead_p * (1.0 - progress)
        if p <= 0.0:
            return self.best()
        self._wsrc.tick()
        take = torch.rand(self.G, generator=self.whip_gen, device=self.dev) < p
        rnd = torch.randint(0, self.P, (self.G,), generator=self.whip_gen, device=self.dev)
        return torch.where(take, rnd, self.best())

    def predict_best(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic read of each world's best individual: output index [G]."""
        act, pot = self.forward(x, stochastic=False)
        b = self.best()
        gi = torch.arange(self.G, device=self.dev)
        if self.n_out == 1:                                    # single output unit: did it fire?
            return act[gi, b, -1].long()
        return torch.argmax(pot[gi, b], dim=-1)

    # ------------------------------------------------------------ learning
    def consequence(self, verdict: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """verdict [G,P] in [-1,1] (0 = no evidence); mask [G,P] bool: who received one."""
        v = verdict.to(self.dev).float()
        got = torch.ones_like(v, dtype=torch.bool) if mask is None else mask.to(self.dev)
        self.step += 1
        if self.use_local and self._last_act is not None:
            a = self._last_act
            post = 2.0 * a - 1.0
            outer = a[:, :, :, None] * post[:, :, None, :]                       # pre_i * signed post_j
            self.E = self.lam * self.E + outer * self.M
            dw = self.eta * torch.sign(v)[:, :, None, None] * self.E
            # THE REFUGE IS FROZEN while a crack heals. The elder and its five neighbours are
            # the living backup of whatever the hand had learned; the local rule would drag
            # them along with the shocked majority, which is the one thing the refuge exists to
            # prevent. Their FITNESS evidence still accrues (they must stay rankable) -- only
            # their weights stand still. refuge_mask is None whenever whiplash is off, so this
            # is the same expression it has always been.
            gl = got if self.refuge_mask is None else (got & ~self.refuge_mask)
            self.W = self.W + dw * gl[:, :, None, None].float()
            if self.w_clip > 0.0:
                self.W.clamp_(-self.w_clip, self.w_clip)
        self.fit_sum += v * got.float()
        self.fit_n += got.float()
        if self.use_search and self.step % self.window == 0:
            self._generation()

    def _generation(self) -> None:
        self.generations += 1
        self.fitness = torch.where(self.fit_n > 0,
                                   self.fit_sum / self.fit_n.clamp(min=self.fit_n_floor),
                                   self.fitness)
        if self.juv_until >= 0:
            if self.generations <= self.juv_until:
                # JUVENILE: SELECTION IS SUSPENDED. Truncation overwrites the bottom 36 every
                # `window` steps unconditionally, and a newcomer needs many windows before its
                # fitness means anything -- so without this the 42 individuals a crack created
                # are deleted within one or two generations and the crack is a blip. Fitness,
                # the eligibility wipe and the evidence decay all still happen, so ckpt_ready()
                # keeps its promise (E is zero on a boundary) and the juveniles accumulate the
                # evidence that will rank them when selection comes back.
                self._roll_evidence(None, None, None)
                return
            self._end_juvenile()
        order = torch.argsort(self.fitness, dim=-1, descending=True)                # [G,P]
        elite = order[:, :self.k_elite]
        n_child = self.P - self.k_elite
        parents = elite[:, torch.randint(0, self.k_elite, (n_child,), generator=self.gen, device=self.dev)]
        gi = torch.arange(self.G, device=self.dev)[:, None]
        Wp = self.W[gi, parents]                                                     # [G,n_child,N,N]
        Mp = self.M[gi, parents]
        self._ts.tick()
        noise = torch.randn(Wp.shape, generator=self.gen, device=self.dev) * self.sigma
        hit = torch.rand(Wp.shape, generator=self.gen, device=self.dev) < 0.3
        Wc = Wp + noise * hit.float()
        flip = (torch.rand(Mp.shape, generator=self.gen, device=self.dev) < self.p_flip) & self.allowed
        Mc = Mp ^ flip
        newW = self.W.clone()
        newM = self.M.clone()
        child_slots = order[:, self.k_elite:]
        newW[gi, child_slots] = Wc
        newM[gi, child_slots] = Mc
        self.W, self.M = newW, newM
        if self.w_decay > 0.0:
            self.W = self.W * (1.0 - self.w_decay)
        if self.w_clip > 0.0:
            self.W.clamp_(-self.w_clip, self.w_clip)
        self._roll_evidence(gi, child_slots, parents)
        self.stats["accepted_children"] += int(n_child) * self.G

    def _roll_evidence(self, gi, child_slots, parents) -> None:
        """The end-of-generation bookkeeping, lifted out of _generation UNCHANGED so the
        juvenile path can do exactly it and nothing else. gi=None means no children were made
        (juvenile), so there is nothing to inherit."""
        self.E = torch.zeros_like(self.E)
        if self.fit_decay > 0.0:
            # children inherit their parent's evidence (decayed), elites keep their own
            fs, fn = self.fit_sum.clone(), self.fit_n.clone()
            if gi is not None:
                fs[gi, child_slots] = self.fit_sum[gi, parents]
                fn[gi, child_slots] = self.fit_n[gi, parents]
            self.fit_sum, self.fit_n = fs * self.fit_decay, fn * self.fit_decay
        else:
            self.fit_sum = torch.zeros_like(self.fit_sum)
            self.fit_n = torch.zeros_like(self.fit_n)

    def _end_juvenile(self) -> None:
        """The landing. Selection, the local rule on the refuge and the firing temperature all
        come back to exactly what they were; nothing about the population is left marked."""
        self.juv_from = self.juv_until = -1
        self.refuge_mask = None
        self.tau_whip = 1.0
        self.lead_p = 0.0

    # ----------------------------------------------------------- WHIPLASH
    def _rms_live(self, W: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        """RMS of the LIVE strands per individual [G,P]. Over the live ones, not over the whole
        matrix: a mask at 70% density would otherwise report a scale 16% low for no reason, and
        the number this is compared against (the birth scale, N(0,1)) is a live-strand scale."""
        n = M.sum(dim=(-2, -1)).clamp(min=1).float()
        s = ((W * M.float()) ** 2).sum(dim=(-2, -1))
        return torch.sqrt(s / n)

    def whiplash(self, refuge: int = 6, immigrants: int = 12, kappa: float = 1.0,
                 hit: float = 0.5, p_flip: float = 0.15, target_rms: float = 1.0,
                 tau_gain: float = 2.0, juvenile: int = 100, lead_p: float = 0.5) -> dict:
        """ONE CRACK on this population. Returns a small dict for the life log.

        WHY AT ALL (design section 4): the set "everyone proposes the same tile" is invariant
        under every smooth operator this population has. The local rule gives the same
        eta*sign(v)*E step to everyone who agrees, and clones always agree; children are copies
        of elites; and the mutation sigma is ABSOLUTE (0.5) while the weights the live hand
        carries are measured in the thousands -- 0.02% of the weight scale. Nothing smooth
        leaves a clone set, and nothing in this file ever shrank a weight, so the stochastic
        firing the design calls a feature is pinned: at |pot-theta| of 10^2 tau the sigmoid is
        0 or 1 and the stochastic twin has silently become the deterministic one.

        SO THE CRACK IS RELATIVE TO THE ORGAN'S OWN SCALE, and the recoil is a sign-preserving
        down-scaling to the birth scale, which is what re-opens the stochastic regime.

        WHAT IS NEVER TOUCHED: the elder (rank 0) -- bit-identical weights, mask and evidence.
        It is the living backup of the only thing this hand ever learned, and the reason a
        crack is survivable without an automatic rollback.

        CALL ONLY ON A GENERATION BOUNDARY (ckpt_ready()), where E is exactly zero -- otherwise
        the eligibility trace of the individuals that no longer exist writes into the ones that
        replaced them on the very next verdict."""
        G, P = self.G, self.P
        refuge = max(1, min(int(refuge), P - 1))
        immigrants = max(0, min(int(immigrants), P - refuge))
        order = torch.argsort(self.fitness, dim=-1, descending=True)          # [G,P]
        gi = torch.arange(G, device=self.dev)[:, None]
        ref_slots = order[:, :refuge]                                         # elder + neighbours
        imm_slots = order[:, P - immigrants:] if immigrants else order[:, P:P]
        mut_slots = order[:, refuge:P - immigrants]
        rms0 = self._rms_live(self.W, self.M)
        W, M = self.W.clone(), self.M.clone()

        # 1. THE REFUGE: rescaled only (and the elder not even that).
        scale = (target_rms / rms0.clamp(min=1e-12)).clamp(max=1.0) if target_rms > 0 \
            else torch.ones_like(rms0)
        ref_scale = scale[gi, ref_slots]                                      # [G,refuge]
        Wr = W[gi, ref_slots] * ref_scale[..., None, None]
        Wr[:, 0] = W[gi, ref_slots][:, 0]                                     # the elder: untouched
        W[gi, ref_slots] = Wr

        # 2. THE MUTANTS: a rescaled refuge parent plus noise RELATIVE to that parent's scale.
        n_mut = mut_slots.shape[1]
        if n_mut:
            self._wsrc.tick()
            pick = torch.randint(0, refuge, (G, n_mut), generator=self.whip_gen, device=self.dev)
            par = torch.gather(ref_slots, 1, pick)                            # [G,n_mut]
            Wp = W[gi, par].clone()
            Mp = M[gi, par].clone()
            # RESCALE THE COPY, not the slot. MEASURED by this chain's own unit test: the
            # elder is exempt from the rescale as an INDIVIDUAL, so a mutant that drew the
            # elder as its parent inherited |W| in the thousands and then took noise
            # proportional to it -- five of thirty mutants came out at the elder's scale and
            # the population's mean live RMS after a crack was 172 instead of ~1.2. A child of
            # the elder is a new individual and is rescaled like every other one.
            prms0 = self._rms_live(Wp, Mp).clamp(min=1e-12)
            if target_rms > 0:
                Wp = Wp * (target_rms / prms0).clamp(max=1.0)[..., None, None]
            prms = self._rms_live(Wp, Mp).clamp(min=1e-12)[..., None, None]
            noise = torch.randn(Wp.shape, generator=self.whip_gen, device=self.dev)
            hits = torch.rand(Wp.shape, generator=self.whip_gen, device=self.dev) < hit
            Wp = Wp + kappa * prms * noise * hits.float()
            flip = (torch.rand(Mp.shape, generator=self.whip_gen, device=self.dev) < p_flip) \
                & self.allowed
            W[gi, mut_slots] = Wp
            M[gi, mut_slots] = Mp ^ flip

        # 3. THE IMMIGRANTS: born fresh, no ancestor -- the only cohort outside the clone basin.
        if immigrants:
            self._wsrc.tick()
            dens = (M[gi, ref_slots] & self.allowed).float().sum() / \
                   max(1.0, float(self.allowed.sum()) * G * refuge)
            Wi = torch.randn((G, immigrants, self.N, self.N), generator=self.whip_gen,
                             device=self.dev) * max(target_rms, 1e-6)
            Mi = (torch.rand(Wi.shape, generator=self.whip_gen, device=self.dev)
                  < float(dens)) & self.allowed
            W[gi, imm_slots] = Wi
            M[gi, imm_slots] = Mi

        self.W, self.M = W, M
        if self.w_clip > 0.0:
            self.W.clamp_(-self.w_clip, self.w_clip)
        self.E = torch.zeros_like(self.E)

        # 4. THE EVIDENCE of the 42 is wiped, and they start at the refuge's WORST fitness so
        #    none of them can outrank the refuge by having no evidence at all.
        shocked = torch.zeros(G, P, dtype=torch.bool, device=self.dev)
        shocked[gi, mut_slots] = True
        if immigrants:
            shocked[gi, imm_slots] = True
        floor = self.fitness[gi, ref_slots].min(dim=-1, keepdim=True).values      # [G,1]
        self.fitness = torch.where(shocked, floor.expand(G, P), self.fitness)
        self.fit_sum = torch.where(shocked, torch.zeros_like(self.fit_sum), self.fit_sum)
        self.fit_n = torch.where(shocked, torch.zeros_like(self.fit_n), self.fit_n)

        # 5. THE JUVENILE PERIOD, in generations.
        self.refuge_mask = torch.zeros(G, P, dtype=torch.bool, device=self.dev)
        self.refuge_mask[gi, ref_slots] = True
        self.juv_from = self.generations
        self.juv_until = self.generations + max(0, int(juvenile))
        self.tau_whip = float(tau_gain)
        self.lead_p = float(lead_p)
        self.whips += 1
        rms1 = self._rms_live(self.W, self.M)
        return {"elder": 1, "refuge": int(refuge), "mutants": int(n_mut),
                "immigrants": int(immigrants), "kappa": float(kappa), "hit": float(hit),
                "p_flip": float(p_flip), "target_rms": float(target_rms),
                "tau_gain": float(tau_gain), "lead_p": float(lead_p),
                "juvenile_gens": max(0, int(juvenile)),
                "juv_from": self.juv_from, "juv_until": self.juv_until,
                "rms_before": round(float(rms0.mean()), 4),
                "rms_before_max": round(float(rms0.max()), 4),
                "rms_after": round(float(rms1.mean()), 4),
                "elder_slot": int(ref_slots[0, 0]), "whips": self.whips,
                "generations": self.generations}

    def whip_info(self) -> dict:
        """Free gauges: they read the same whether or not whiplash was ever switched on."""
        return {"whips": self.whips, "tau_whip": round(self.tau_whip, 4),
                "juv_left": max(0, self.juv_until - self.generations) if self.juv_until >= 0 else 0}

    # --------------------------------------------------------------- shape
    def sizes(self) -> torch.Tensor:
        """Live hidden units per individual [G,P] (a hidden unit with >=1 incoming strand).

        READ THE WARNING BEFORE YOU USE THIS AS A GAUGE. n_hid is never mutated, and a hidden
        unit is only counted dead when ALL n_in incoming mask bits are off: P = 0.5^90 = 8e-28
        for Kita v2's hand at flip equilibrium. It therefore reads exactly n_hid forever, and
        it did: 1311 of 1311 life records said 10. It is a shape READ-OUT, not evidence about
        selection -- vitals() is what can move."""
        return self.M[:, :, :self.n_in, self.n_in:self.n_in + self.n_hid].any(dim=2).sum(dim=-1)

    def vitals(self, g: int = 0) -> dict:
        """Signs of life of the SEARCH itself, for world g. Every one of these can move, which
        is the whole point: `gens` is a clock (one generation per `window` steps whatever
        happens) and sizes() is pinned, so between them they could not tell anyone whether
        selection was alive or inert. Cheap: called once per log window, not per step."""
        f = self.fitness[g]
        n = self.fit_n[g]
        w = self.W[g][:, self.allowed].abs()
        spread = float(f.max() - f.min())
        return {"fit_max": round(float(f.max()), 6), "fit_mean": round(float(f.mean()), 6),
                "fit_spread": round(spread, 6),
                "members_with_evidence": int((n > 0).sum()),
                "evidence_mean": round(float(n.mean()), 3),
                "absW": round(float(w.mean()), 4), "absW_max": round(float(w.max()), 3)}

    # ------------------------------------------------------ growth of the INTERFACE (v4 12.3)
    def widen_inputs(self, k: int, at: int | None = None, open_new: bool = True) -> dict:
        """APPEND k input nodes (v4 spec 12.3/12.6/12.11): the 32-px eye block's bits, the 11
        hand-memory bits, a new board slot's bits. They are inserted at input position `at`
        (default: after the last input) and every hidden/output node shifts by k.

        THE NEW STRANDS ARE BORN WITH ZERO WEIGHT. With `open_new` (default) their mask bits are
        open wherever `allowed` permits, so the local rule can teach them the moment their bits
        first fire; with open_new=False they must be opened by a mutation flip first.

        WHAT STAYS IDENTICAL (tested in test_population_widen.py): every old strand keeps its W,
        M and E at the shifted index; fitness, evidence, the generator, the whip state and the
        refuge are untouched ([G,P] quantities do not depend on N). While the new bits are 0,
        forward()/act_index()/choose() make the SAME choices as the unwidened population: a zero
        input adds exactly 0, no draw in forward() or in the caller's tie-break noise changes
        shape, and the fired acts, the chosen index, the local-rule updates and the fitness
        evidence are bit-identical (measured over a whole window in the tests). The POTENTIALS
        agree only to float32 rounding (MEASURED: the einsum's reduction is longer, so its
        summation blocking can move the last bit); a fired act could differ only if a uniform
        draw fell within one ulp of its firing probability. WHAT DOES NOT STAY IDENTICAL: the
        first _generation() after a widen draws its mutation noise and mask flips over the new
        [N,N] shape, so from that generation on the RNG stream is consumed differently and a
        widened twin is no longer bit-identical to an unwidened one (the same holds for the
        whiplash draws). That is inherent in widening, not a defect of this method."""
        k = int(k)
        if k < 0:
            raise ValueError("widen_inputs: k must be >= 0")
        at = self.n_in if at is None else int(at)
        if not 0 <= at <= self.n_in:
            raise ValueError(f"widen_inputs: at={at} outside [0, {self.n_in}]")
        return self._widen(k, at, 0, self.n_out, open_new)

    def widen_outputs(self, k: int, open_new: bool = True) -> dict:
        """APPEND k output nodes at the END of the output block -- a new board slot (v4 12.11:
        N_SLOTS is a structural field and grows when the board grows from disk). Old output j
        stays output j, so a board position keeps its output unit.

        New strands into the new outputs are born with ZERO weight (mask open wherever
        `allowed` permits, unless open_new=False). HONEST LIMIT: forward() draws the output
        firing over [G,P,n_out], so after this call the stochastic output ACTS of the old
        outputs come from a differently laid-out draw than an unwidened twin's; the POTENTIALS
        of the old outputs are identical for the same hidden acts, and a caller that masks the
        new outputs (HandPop.choose sets pot[:, :, n:] = -1e9 for n tiles on the board) picks the
        same index unless two old potentials are within the 1e-6 tie-break noise. (Old output
        potentials are equal to float32 rounding in the same forward call, not bit-for-bit.)"""
        k = int(k)
        if k < 0:
            raise ValueError("widen_outputs: k must be >= 0")
        return self._widen(0, self.n_in, k, self.n_out, open_new)

    def _widen(self, k_in: int, at_in: int, k_out: int, at_out: int, open_new: bool) -> dict:
        if k_in == 0 and k_out == 0:
            return {"n_in": self.n_in, "n_hid": self.n_hid, "n_out": self.n_out, "added": 0}
        n_in, n_hid, n_out, N = self.n_in, self.n_hid, self.n_out, self.N
        n_in2, n_out2 = n_in + k_in, n_out + k_out
        N2 = n_in2 + n_hid + n_out2
        dev = self.dev
        # old node index -> new node index
        old = torch.arange(N, device=dev)
        new = old.clone()
        is_in = old < n_in
        new[is_in & (old >= at_in)] += k_in
        new[(old >= n_in) & (old < n_in + n_hid)] += k_in
        j = old - (n_in + n_hid)                                  # position inside the out block
        is_out = old >= n_in + n_hid
        new[is_out] = n_in2 + n_hid + j[is_out] + k_out * (j[is_out] >= at_out).long()
        ri, ci = new[:, None], new[None, :]
        allowed2 = _allowed_mask(n_in2, n_hid, n_out2, dev)
        fresh = torch.ones(N2, dtype=torch.bool, device=dev)
        fresh[new] = False                                        # True = a node born now
        born = (fresh[:, None] | fresh[None, :]) & allowed2       # strands touching a new node

        def grow(T: torch.Tensor, fill_new: bool = False) -> torch.Tensor:
            out = torch.zeros(T.shape[:-2] + (N2, N2), dtype=T.dtype, device=dev)
            if fill_new:
                out[..., born] = True
            out[..., ri, ci] = T
            return out

        W2 = grow(self.W)
        M2 = grow(self.M, fill_new=bool(open_new)) & allowed2
        E2 = grow(self.E)
        if self._last_act is not None:
            a2 = torch.zeros(self._last_act.shape[:-1] + (N2,), dtype=self._last_act.dtype, device=dev)
            a2[..., new] = self._last_act
            self._last_act = a2
        self.W, self.M, self.E = W2, M2, E2
        self.n_in, self.n_out, self.N = n_in2, n_out2, N2
        self.allowed = allowed2
        return {"n_in": self.n_in, "n_hid": self.n_hid, "n_out": self.n_out,
                "added_in": int(k_in), "at_in": int(at_in), "added_out": int(k_out),
                "new_strands_open": int((M2 & born).sum()) // max(1, self.G * self.P),
                "added": int(k_in + k_out)}

    # --------------------------------------------------------------- state
    def ckpt_ready(self) -> bool:
        """True exactly when the eligibility trace E is zero, i.e. right after a generation.
        A checkpoint taken here does not need to store E at all (see state())."""
        return self.use_search and self.step > 0 and self.step % self.window == 0

    def state(self) -> dict:
        """COMPACT state (fmt 'sparse-allowed-1'). Added 2026-09-21 because the dense form
        wrote 6.12 MB per checkpoint for Kita v2's 109x109x48 stack, which is 0.89 GB/day at
        --ckpt-s 600 and breaks the 1 GB/day bar as soon as anyone shortens the interval.

        Two lossless shrinks and nothing else:
          * W and M are stored only where `allowed` is True. Every read of W goes through
            W * M and M is a subset of `allowed` by construction (__init__ and _generation
            both AND with it), so a disallowed entry can never reach an output. 109*109=11881
            entries per individual become 1800.
          * E is the eligibility trace and _generation() zeroes it every `window` steps, so
            it is stored ONLY when it is actually non-zero. kita_v2 checkpoints on a
            generation boundary (ckpt_ready()), where it never is.
        Measured effect on the bio-pop arm: 6,120,039 B -> 373,595 B."""
        import numpy as _np
        idx = self.allowed.reshape(-1)
        flat = lambda T: T.reshape(self.G, self.P, -1)[:, :, idx].cpu()        # noqa: E731
        st = {"fmt": "sparse-allowed-1",
              "W_a": flat(self.W).contiguous(),
              "M_a": torch.from_numpy(_np.packbits(
                  flat(self.M).numpy().astype(_np.uint8), axis=-1)),
              "A_n": int(idx.sum())}
        if bool(torch.any(self.E != 0)):
            st["E_a"] = flat(self.E).contiguous()
        st.update({"fit_sum": self.fit_sum.cpu(),
                "fit_n": self.fit_n.cpu(), "fitness": self.fitness.cpu(), "step": self.step,
                "generations": self.generations, "gen_state": self.gen.get_state().cpu(),
                "stats": dict(self.stats),
                # WHIPLASH STATE. Every one of these is optional on load (from_state uses
                # .get with the inert default), because the living checkpoint was written
                # before any of them existed. tau_whip and refuge_mask in particular MUST
                # survive a checkpoint taken mid-juvenile, or a restart would leave the hand
                # at double firing temperature with the refuge unfrozen, for ever.
                "whips": self.whips, "tau_whip": self.tau_whip,
                "juv_from": self.juv_from, "juv_until": self.juv_until,
                "lead_p": self.lead_p,
                "refuge_mask": None if self.refuge_mask is None else self.refuge_mask.cpu(),
                "whip_gen_state": self.whip_gen.get_state().cpu(),
                "cfg": {"n_in": self.n_in, "n_out": self.n_out, "n_hid": self.n_hid, "P": self.P, "G": self.G,
                        "stochastic": self.stochastic, "tau": self.tau, "theta": self.theta,
                        "use_search": self.use_search, "use_local": self.use_local, "window": self.window,
                        "elite_frac": self.k_elite / self.P, "sigma": self.sigma, "p_flip": self.p_flip,
                        "eta": self.eta, "lam": self.lam, "fit_decay": self.fit_decay,
                        "fit_n_floor": self.fit_n_floor, "w_clip": self.w_clip,
                        "w_decay": self.w_decay}})
        return st

    @classmethod
    def from_state(cls, st: dict, device: str | None = None) -> "Population":
        import numpy as _np
        c = st["cfg"]
        obj = cls(c["n_in"], c["n_out"], c["n_hid"], c["P"], c["G"], seed=0, stochastic=c["stochastic"],
                  tau=c["tau"], theta=c["theta"], use_search=c["use_search"], use_local=c["use_local"],
                  window=c["window"], elite_frac=c["elite_frac"], sigma=c["sigma"], p_flip=c["p_flip"],
                  eta=c["eta"], lam=c["lam"], fit_decay=c.get("fit_decay", 0.0), device=device,
                  # RESUME COMPATIBILITY: a checkpoint written before these existed has none
                  # of them and must come back as the population it was.
                  fit_n_floor=c.get("fit_n_floor", 1.0), w_clip=c.get("w_clip", 0.0),
                  w_decay=c.get("w_decay", 0.0))
        if st.get("fmt") == "sparse-allowed-1":
            idx = obj.allowed.reshape(-1)
            n_a = int(st["A_n"])
            for name, key in (("W", "W_a"), ("E", "E_a")):
                T = torch.zeros(obj.G, obj.P, obj.N * obj.N, device=obj.dev)
                if key in st:
                    T[:, :, idx] = st[key].to(obj.dev)
                setattr(obj, name, T.reshape(obj.G, obj.P, obj.N, obj.N))
            m = torch.from_numpy(_np.unpackbits(st["M_a"].numpy(), axis=-1)[..., :n_a]).bool()
            M = torch.zeros(obj.G, obj.P, obj.N * obj.N, dtype=torch.bool, device=obj.dev)
            M[:, :, idx] = m.to(obj.dev)
            obj.M = M.reshape(obj.G, obj.P, obj.N, obj.N)
        else:                                                   # legacy dense checkpoints
            for k in ("W", "M", "E"):
                setattr(obj, k, st[k].to(obj.dev).clone())
        # .clone() IS LOAD-BEARING. On CPU, `t.cpu()` and `t.to("cpu")` both return the SAME
        # tensor, so a population built from a live state() dict USED TO ALIAS the original's
        # evidence -- and `consequence` updates it in place (`self.fit_sum += ...`), so the two
        # populations silently wrote into one another. Measured 2026-09-21 by this chain's own
        # round-trip test: a resumed twin and its original diverged by 0.044 in fitness after
        # 40 identical steps. A resume from DISK never aliased (pickle makes new tensors), so
        # the living child was never affected -- but every in-process resume was wrong.
        for k in ("fit_sum", "fit_n", "fitness"):
            setattr(obj, k, st[k].to(obj.dev).clone())
        obj.step, obj.generations = int(st["step"]), int(st["generations"])
        obj.gen.set_state(st["gen_state"].to("cpu") if obj.dev.type == "cpu" else st["gen_state"])
        obj.stats = dict(st["stats"])
        # RESUME COMPATIBILITY IS SACRED: a checkpoint written before whiplash existed has
        # none of these keys and must come back as exactly the population it was -- inert.
        obj.whips = int(st.get("whips", 0))
        obj.tau_whip = float(st.get("tau_whip", 1.0))
        obj.juv_from = int(st.get("juv_from", -1))
        obj.juv_until = int(st.get("juv_until", -1))
        obj.lead_p = float(st.get("lead_p", 0.0))
        rm = st.get("refuge_mask")
        obj.refuge_mask = None if rm is None else rm.to(obj.dev).bool()
        wg = st.get("whip_gen_state")
        if wg is not None:
            try:
                obj.whip_gen.set_state(wg.to("cpu") if obj.dev.type == "cpu" else wg)
            except (RuntimeError, TypeError, ValueError):
                pass                       # a different generator: keep the fresh whip stream
        return obj
