> 🪟 **BROKEN WINDOWS LAW — חוק החלונות השבורים:** if it's not working, fix it IMMEDIATELY — don't wait for Iddo to say. Test the REAL output, not a proxy (`health: ok` ≠ working). A broken window left unfixed invites decay.

# etzmind — the mind kit (SPEC v1, 15.11.2026, commander claude-fable-5-2 sid 9859679e)

Vanilla: Beta posteriors, Thompson sampling, isotonic calibration, McNemar, bootstrap, log-odds pooling, atomic checkpoints.
Novel: the Tree-of-Life control structure for a non-neural mind (below). Nothing here is a neural net and nothing here trains on a GPU.

Order (Iddo 15.11 11:18): bring MIKO and SHAKLA to the level of the upgraded David, with Etz Chaim and strong logical, statistical and energy upgrades.
One kit, two minds. The kit is pure stdlib Python 3.8+, one source tree, identical on Windows (SHAKLA, Python 3.12) and Linux (MIKO, eran4 venv).
Home of the source: this folder. Deployed copies: `D:\CLAUDE\david\minds\etzmind` (PC) and `eran4:~/david-minds/etzmind`.

## 1. The structure, faithful to `D:\CLAUDE\etz-chaim-lm\etz_chaim_lm.py`

| in the LM (as coded) | in a mind (this kit) |
|---|---|
| 10 sefirot gate three sub-layer groups: keter/chochmah/binah = attention; chesed/gevurah/tiferet = FFN; netzach/hod/yesod/malchut = conv | 10 stages in three groups. **ChaBaD = what to look at**: keter (what is asked, what counts as an answer), chochmah (flash: recall + fast draft), binah (take apart, formalise). **ChaGaT = work**: chesed (expand candidates), gevurah (restrict: logic, checks, trust floor), tiferet (merge the two into one ruling). **NeHYM = out**: netzach (is another round worth its energy), hod (how sure, said honestly), yesod (bind to memory: ledger, trust, save), malchut (the spoken answer). |
| yosher: `right = expand`, `left = restrict`, `middle = merge(right*left)` | chesed output × gevurah verdicts → tiferet. A candidate that gevurah did not pass cannot reach tiferet. |
| igulim: order-free means over dyadic ranges back in time (1, 2-3, 4-7, ...); they never enter the stream, they only drive gates | `shells.Shells`: outcome history per key, read as 10 dyadic recency means. Shells never carry content; they only move thresholds (how careful, which vessel first). |
| 3 vessels: nested widths inner ⊂ middle ⊂ outer, one set of weights | 3 effort levels, nested, one code path. inner = one cheap pass; middle = + the engine/crawl proper; outer = + self-consistency / debate / wider crawl. Outer runs everything inner runs. |
| masach = loss head; stations after worlds 1, 2, 3, 9 | `station` checks after binah, tiferet, yesod and malchut. A station returns (ok, p, why). |
| or chozer = the gradient; aviut = how many worlds it climbs | when a station rejects, the correction climbs: aviut 1 = redo NeHYM, 2 = redo from ChaGaT, 3 = redo from ChaBaD. Bounded by `max_returns` and by the joule budget. The stages that were redone lose trust; the ones that held gain it. |
| klipot = the top-q loss tokens are dropped from the mean and written to a ledger | `tree.husk(items, score, q)` drops the worst-q of scored items (sources, sentences, candidate translations) and writes them to the klipot ledger. The klipot ledger is the hard-examples list for night replay. Exceptions inside a stage are klipot too: logged, never fatal. |

## 2. Files and API (signatures are the contract; builders may add private helpers, not change these)

### stats.py — DONE (commander). Read it; do not rewrite it.
`wilson`, `TrustTable(prior, decay, shrink, seed)` [`update(arm, ctx, outcome, weight)`, `mean`, `lower`, `sample`, `rank(arms, ctx, cost, alpha, explore)`, `state()`, `from_state()`], `pool_logodds(witnesses, prior, same_group_rho)`, `Calibrator` [`fit`, `apply`, `state`, `from_state`], `brier`, `ece`, `mcnemar_exact`, `paired_bootstrap(old, new)`, `worth_another_round(p_now, p_goal, joules_next, joules_left, gain_per_round, min_gain)`.

### shells.py
```python
class Shells:
    def __init__(self, n_shells=10): ...
    def push(self, key, value): ...            # value in [0,1]; newest first; ring of 2**n_shells per key
    def read(self, key): ...                   # -> [(mean or None, count)] * n_shells ; shell i covers 2**i .. 2**(i+1)-1 steps back (shell 0 = the last one)
    def drift(self, key): ...                  # recent (shells 0-2) minus old (shells 3+) mean; None when either side is empty
    def state(self): ...
    @classmethod
    def from_state(cls, s): ...
```

### energy.py
```python
class Budget:                                   # same behaviour as david-portability/contract.py Budget: never refuses
    def __init__(self, joules): ...
    def charge(self, j): ...                    # returns the overdraft (0.0 if none)
    def left(self): ...
class Meter:
    def __init__(self, local_watts=None, backends=None): ...
    #   local_watts: {"cpu_w_per_core": float, "source": "measured"|"estimated", "at": "..."}
    #   backends: {name: {"watts_busy": float, "watts_idle": float, "source": ..., "at": ...}}  (a remote LLM box)
    def span(self, label): ...                  # context manager; measures wall s and time.process_time() s
    def remote(self, backend, seconds, tokens_in=0, tokens_out=0): ...   # books a remote call into the open span
    def gpu_watts(self): ...                    # nvidia-smi power.draw if present, else None (works on Windows and Linux)
    def report(self): ...                       # {"joules": float, "by_label": {...}, "measured_j": float, "estimated_j": float, "wall_s": float}
```
Every joule number carries its source. A number built from an estimate is reported as estimated, never as measured.

### keep.py
```python
def almasave():                                 # returns the real module david-infra/almasave.py (env ALMASAVE_PATH, then D:\CLAUDE\david-infra, then ~/david-infra). Never a second checkpoint library.
class Keep:
    def __init__(self, home, name): ...         # home = this mind's state folder
    def save(self, state: dict, why="scheduled"): ...    # atomic, rotated, via almasave.Saver(writer=json)
    def load(self): ...                         # -> dict or None
    def ledger(self, row: dict): ...            # append one JSON line to home/ledger.jsonl (schema "ledger-1-mind": seq, t, mind, run, kind, vessel, rounds, returns, stages, klipot_n, confidence, verdict, joules, joules_source, q_sha, answer_sha)
    def klipa(self, row: dict): ...             # append to home/klipot.jsonl
    def progress(self, **counters): ...         # atomic rewrite of home/progress.json {answers, graded, klipot, last_at, ...} - the MURPHY counter
    def diary(self, day=None): ...              # one line per day in home/diary.jsonl: answers, graded, right, joules, good point of the day (the best-scored answer), klipot_n
```

### tree.py
```python
SEFIROT = ("keter","chochmah","binah","chesed","gevurah","tiferet","netzach","hod","yesod","malchut")
GROUPS = {"chabad": SEFIROT[0:3], "chagat": SEFIROT[3:6], "nehym": SEFIROT[6:10]}
VESSELS = ("inner", "middle", "outer")
STATIONS = ("binah", "tiferet", "yesod", "malchut")
class Ctx(dict):                                # the kav: one question's state. Keys the kit owns: question, kind, vessel, round, returns, answer, verdict, confidence, arms, trace, klipot, budget, run
    def klipa(self, sefirah, kind, detail, item=None): ...
    def arm(self, name, context=None): ...      # "this arm took part in this answer" (for later credit)
class Tree:
    def __init__(self, mind, home, meter=None, budget_joules=None, p_goal=0.8, max_returns=2, seed=None): ...
    def stage(self, sefirah, vessel="inner"): ...        # decorator: fn(ctx) -> None. Runs when the current vessel >= `vessel`. Several stages per sefirah run in registration order.
    def station(self, after): ...                        # decorator: fn(ctx) -> (ok: bool, p: float, why: str)
    def husk(self, ctx, sefirah, items, score, q=0.2, min_keep=1): ...   # -> kept items; dropped go to klipot
    def run(self, question, vessel=None, explore=True, **seed_ctx) -> Ctx: ...
    def feedback(self, run_id, outcome, source): ...     # the closed loop: a graded outcome (0..1) arrives later (exam grade, user thumb, self-check). Updates trust for ctx.arms, shells, calibrator, progress.
    def stats(self): ...                                 # trust table summary, calibration (brier, ece, n), shells drift, joules per answer (mean, last 20)
```
`run` rules: (a) vessel=None → start at the vessel the shells suggest (inner when recent outcomes are good, middle when drift is negative) and climb one vessel per igul while the final station rejects or confidence < p_goal and `worth_another_round` says yes; (b) a stage that raises becomes a klipa and the run continues; (c) if malchut produced no answer the kit writes an honest "I do not know" with the reason - never an exception text to the user, never silence; (d) after malchut the kit itself does yesod's bookkeeping (ledger row, progress, autosave every N answers and on SIGINT/SIGTERM); (e) `explore=False` is for exams and frozen twins: no Thompson draws, no learning.

### twin.py
```python
def run_twin(questions, old_fn, new_fn, grade_fn, out_path, ruler_fn=None, resume=True): ...
#   questions: [{"id", "q", "gold"?...}]; *_fn(q) -> {"answer": str, "seconds": float, "joules": float|None}
#   grade_fn(question, answer) -> 0..1 ; writes one JSON line per question per arm as it goes (resume-safe),
#   returns stats.paired_bootstrap + joules per answer per arm + the [vanilla] ruler column when ruler_fn is given.
```

### night.py
Thin adapter around `eran1:~/david/branches/night_replay.py` (`NightReplay`, stdlib; copy the file in as `_night_replay.py` with its source path and date in the header - it is David's, do not fork its logic). Moments = the klipot ledger's hard questions first, good points replayed first (azamra). Keep-or-rollback applies to the trust/calibration state only.

## 3. Laws that bind every builder
- Staging only. Nothing under `D:\CLAUDE\SHAKLA`, `D:\CLAUDE\SHAKLA-v2`, `eran4:~/miko-v2`, `eran4:~/smart-door` is edited. The commander deploys, with `.bak` and a rollback line.
- Peretz (eran3 :8861) stays OFF: Iddo cancelled it 10.11. Test brain = stand-in `http://127.0.0.1:8460/v1/chat/completions` (qwen3-14b, 16k context, thinking model: give it max_tokens room), ONE request at a time. Say "stand-in" in every result that used it.
- No GPU work, no training, nothing heavy on the PC, never touch other processes on any box (eran4 is training for Iddo).
- Never recursive-scan `D:` (no `du`, `find`, `grep -r` over big trees). `PYTHONIOENCODING=utf-8` on every python that touches Hebrew; Hebrew request bodies go from UTF-8 files, never inline in a shell string.
- A number is real only if you ran it after your last change. Builders do not sign their own results: a different agent re-runs them.
- Model card first line `Vanilla: X / Novel: Y`; every score tagged [vanilla] or [novel]; frozen twin and chance beside every score.
