# -*- coding: utf-8 -*-
"""body.py -- MIKO v4: MIKO's mind in the David 3 architecture (04.12.2026, claude-fable-5-2).

Vanilla: hashed linear memories, delta rule, idf overlap, rank mixing.
Novel:   the David 3 body for a search worm: eleven brains (ten sefirot + Daat), each with its own state file,
         its own life counter and its own three switches (SILENCE / LEARN-OFF / RL-OFF); Daat is the hub and the
         ONE JEPA (it predicts the next page before the fetch; its surprise is the teacher); bio weights plus
         returning light on every learning synapse; yesterday's snapshot is the twin; Yesod keeps every lived
         moment for the night.

Who learns with cells here: daat (JEPA), hod (turn back), netzach (go somewhere new), tiferet (the balance).
The other seven are the etzmind tree stages (code + trust tables); here they get a file, a counter and a switch.

05.12.2026 (claude-fable-5-2, Iddo "במיוחד ג'פה"):
  * the lived moments (moments.jsonl) are the memory and the weight files are a cache: with no weight file (a
    fresh cloud checkout never commits them) every kept moment is lived again in order and the same weights
    come back. The cloud MIKO was born on a Shabbat under the old rest rule: 1739 moments waited, Daat was zero.
  * no Shabbat rest (Iddo that day: "היא לא עמדה על סיני").
  * Daat also predicts "this page will carry a measurement" (Y_EVID); papers are moments too (the title is the
    link, the abstract is the page). Daat moves a waiting paper ahead ONLY when she is sure of it (a score
    above what she gave to 95 of 100 papers that then gave nothing) and ONLY while her own running exam says so: every paper is scored before it is learned, and her score
    must separate the papers that gave a verified sentence better than the vanilla twin does (title words
    shared with the question). Measured 05.12 on the first 75 real papers: her 0.85, the twin 0.73 -- what she
    has is the rest of a series whose first papers measured something ("... Pyramidal Structure II, III, IV");
    for a title of a kind never met her score is noise, so such a paper keeps the index's place.
  * Hod turns back from a road that gave nothing (a page with no sentence), not only from a fetch that failed;
    one turned-back road in ten is walked anyway, so a road that changed is learned again.

Switches (David 3 style):  <home>/ctl/SILENCE-<brain>   <home>/ctl/LEARN-OFF-<brain>   <home>/ctl/RL-OFF-<brain>
  or per process: MIKO_SILENCE=daat,hod  MIKO_LEARN_OFF=...  MIKO_RL_OFF=...
Env: MIKO_DAVID=1 turns the body on (door_search hooks). MIKO_DAVID_FROZEN=1 = no learning, no writes (exams).
     MIKO_DAVID_TWIN=1 = read yesterday's snapshot (the twin), frozen.  Rollback: unset MIKO_DAVID.
"""
import json
import os
import shutil
import time
import zlib

import numpy as np

from . import cells as C

BRAINS = ("keter", "chochmah", "binah", "daat", "chesed", "gevurah", "tiferet", "netzach", "hod", "yesod", "malchut")
CODE = 2048                      # Daat's page code (what a page is about)
Y_ALIVE, Y_CLAIMS, Y_VERIFIED, Y_NEW, Y_EVID = CODE, CODE + 1, CODE + 2, CODE + 3, CODE + 4
DAAT_IN, DAAT_OUT = 8192, CODE + 5
LEG_IN = 2048
HOD_P, HOD_EVIDENCE = 0.80, 4    # turn back when p(fail) >= HOD_P and the domain was met >= HOD_EVIDENCE times
HOD_P_NOTHING = float(os.environ.get("MIKO_HOD_NOTHING", "0.90"))   # ... or p(fail) + p(no sentence) >= this
HOD_EXPLORE = 10                 # one turned-back road in this many is walked anyway
RELIVE_CAP = 20000               # the newest moments lived again when the weights are rebuilt
LEDGER_BYTES = 24 * 1024 * 1024  # the ledger lives in the repo: past this only the newest RELIVE_CAP moments stay
PAPER_EXAM_KEEP, PAPER_EXAM_MIN, PAPER_EXAM_POS = 400, 40, 5     # Daat's running exam on papers (see rank_papers)
PAPER_SURE = 0.2                 # she moves a waiting paper ahead only when she is sure of it: never under this
ALPHA0, ALPHA_MAX = 0.25, 0.60
MOMENTS_CAP = 60000

_BODY = None


def _shabbat_now():
    """Iddo 05.12.2026: "היא לא עמדה על סיני" -- no Shabbat or holiday rest in an AI brain. Always False.
    What waited from the days of the old rule (moments-pending.jsonl) is learned at the next opening.
    MIKO_REST=1 brings the old rule back (her calendar organ; unreadable = rest)."""
    if os.environ.get("MIKO_REST") != "1" or os.environ.get("MIKO_DAVID_LAB") == "1":
        return False
    try:
        from alma_lang.calendar import Calendar
        return bool(Calendar().now()["shabbat"])
    except Exception:
        return True


def get():
    return _BODY


def _auc(scores, labels):
    """the chance that a paper WITH the thing got a higher score than one without (a tie counts half).
    None when one of the two kinds is missing."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / float(len(pos) * len(neg))


def _flags(env_name):
    return set(s.strip() for s in os.environ.get(env_name, "").split(",") if s.strip())


class Body:
    def __init__(self, home, explore=True, twin=False, log=None):
        self.home = home
        self.src = os.path.join(home, "twin") if twin else home
        self.explore = bool(explore) and not twin
        self.log = log or (lambda *a, **k: None)
        self._lock = None
        self.moments = []
        self._env = {"SILENCE": _flags("MIKO_SILENCE"), "LEARN-OFF": _flags("MIKO_LEARN_OFF"),
                     "RL-OFF": _flags("MIKO_RL_OFF")}
        self.daat = C.Sheet("daat", DAAT_IN, DAAT_OUT, eta_bio=float(os.environ.get("MIKO_DAAT_ETA_BIO", "0.05")),
                            eta_rl=float(os.environ.get("MIKO_DAAT_ETA_RL", "0.10")))
        self.hod = C.Sheet("hod", LEG_IN, 2, eta_bio=0.10, eta_rl=0.20)          # [fetch fails, page is empty]
        self.netzach = C.Sheet("netzach", LEG_IN, 1, eta_bio=0.10, eta_rl=0.20)  # [a new place gave a verified claim]
        self.S = {"alpha": ALPHA0, "base": 0.5, "n_pages": 0, "df": [0] * CODE,
                  "brains": {b: {"life": 0} for b in BRAINS}, "born": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.listen_only = False
        self._reliving = False
        self._pending_done = None
        self.relived = 0
        if self.explore:
            self._take_lock()
        self._load()
        if self._no_weights and not twin:
            self._relive()
        if self.explore:
            self.listen_only = _shabbat_now()
            if not self.listen_only:
                self._drain_pending()

    # ------------------------------------------------------------------ open / lock / files
    @classmethod
    def open(cls, state_dir=None, log=None):
        global _BODY
        sd = state_dir or os.path.expanduser(os.environ.get("MIKO_STATE_DIR", "~/miko-v4/state"))
        home = os.path.join(sd, "david")
        os.makedirs(os.path.join(home, "ctl"), exist_ok=True)
        twin = os.environ.get("MIKO_DAVID_TWIN") == "1"
        frozen = any(os.environ.get(k, "") not in ("", "0") for k in
                     ("MIKO_DAVID_FROZEN", "MIKO_FROZEN_MIND", "MIKO_FRESH_BRAIN", "MIKO_FROZEN"))
        _BODY = cls(home, explore=not frozen, twin=twin, log=log)
        return _BODY

    def _take_lock(self):
        try:
            import fcntl
        except ImportError:                     # no flock on this system (a Windows bench): one writer is assumed
            return
        try:
            self._lock = open(os.path.join(self.home, ".lock"), "a+")
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:                       # another MIKO (or her night) is learning: this run only reads
            self._lock = None
            self.explore = False
            self.busy = True

    def _load(self):
        p = os.path.join(self.src, "body.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                self.S.update(json.load(fh))
        for b in BRAINS:
            self.S["brains"].setdefault(b, {"life": 0})
        got = []
        for sh in (self.daat, self.hod, self.netzach):
            try:
                got.append(bool(sh.load(self.src)))
            except Exception as e:              # the brain's shape changed (or a torn file): rebuilt from the moments
                got.append(False)
                self.log("david_weights_unreadable", brain=sh.name, error=str(e)[:160])
        self._no_weights = not all(got)
        self.df = np.asarray(self.S["df"], dtype=np.float32)

    def _relive(self):
        """The lived moments are the memory; the weight files are a cache. With no weight file every kept moment
        is lived again in the order it happened and the same weights come back. Everything learned starts from
        zero first, so nothing is learned twice. Returns the number of moments lived again."""
        p = os.path.join(self.home, "moments.jsonl")
        for name, sh in (("daat", self.daat), ("hod", self.hod), ("netzach", self.netzach)):
            setattr(self, name, C.Sheet(sh.name, sh.n_in, sh.n_out, sh.eta_bio, sh.eta_rl))
        self.S.update({"alpha": ALPHA0, "base": 0.5, "n_pages": 0, "df": [0] * CODE})
        self.df = np.zeros(CODE, dtype=np.float32)
        if not os.path.exists(p):
            return 0
        from collections import deque
        with open(p, encoding="utf-8", errors="replace") as fh:
            lines = deque(fh, maxlen=RELIVE_CAP)
        t0, n = time.time(), 0
        self._reliving = True
        try:
            for line in lines:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                self.learn_moment(m)
                n += 1
        finally:
            self._reliving = False
        self.relived = n
        self.log("david_relived", moments=n, seconds=round(time.time() - t0, 2))
        return n

    def save(self):
        """every brain writes its own file; body.json holds what is shared; creature.json is the pulse."""
        if not self.explore:
            return
        os.makedirs(self.home, exist_ok=True)
        if self.listen_only:                    # Shabbat: keep what was lived, learn nothing, change no weight
            if self.moments:
                with open(os.path.join(self.home, "moments-pending.jsonl"), "a", encoding="utf-8") as fh:
                    for m in self.moments:
                        fh.write(json.dumps(m, ensure_ascii=False) + "\n")
                self.moments = []
            return
        self._twin_if_new_day()
        if not self.learn_off("daat"):
            self.daat.save(self.home)
        if not self.learn_off("hod"):
            self.hod.save(self.home)
        if not self.learn_off("netzach"):
            self.netzach.save(self.home)
        self._no_weights = False
        self.S["df"] = [int(v) for v in self.df]
        self.S["brains"]["daat"]["cells_life"] = self.daat.life
        self.S["brains"]["hod"]["cells_life"] = self.hod.life
        self.S["brains"]["netzach"]["cells_life"] = self.netzach.life
        self.S["brains"]["tiferet"]["alpha"] = round(float(self.S["alpha"]), 4)
        self._atomic("body.json", self.S)
        for b in BRAINS:                                             # one state file per brain
            self._atomic(b + ".json", dict(self.S["brains"][b], brain=b, switches=self.switches(b)))
        self._atomic("creature.json", {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), "moments_lived": self.daat.life,
            "pages_known": self.S["n_pages"], "tiferet_alpha": round(float(self.S["alpha"]), 4),
            "life": {b: self.S["brains"][b].get("life", 0) for b in BRAINS},
            "silenced_now": [b for b in BRAINS if self.silenced(b)],
            "rl_off_now": [b for b in BRAINS if self.rl_off(b)]})
        if self.moments:
            with open(os.path.join(self.home, "moments.jsonl"), "a", encoding="utf-8") as fh:
                for m in self.moments:
                    fh.write(json.dumps(m, ensure_ascii=False) + "\n")
            self.moments = []
            self._trim_ledger()
        if self._pending_done:                  # what waited is in the ledger now: the waiting list goes
            try:
                os.remove(self._pending_done)
            except OSError:
                pass
            self._pending_done = None

    def _trim_ledger(self):
        """the ledger is committed with the state: past LEDGER_BYTES only the newest RELIVE_CAP moments stay
        (exactly what a rebuild of the weights lives again), so the repo never meets the host's file limit."""
        p = os.path.join(self.home, "moments.jsonl")
        try:
            if os.path.getsize(p) <= LEDGER_BYTES:
                return
            with open(p, encoding="utf-8", errors="replace") as fh:
                keep = fh.readlines()[-RELIVE_CAP:]
            tmp = os.path.join(self.home, ".moments.jsonl.%d.tmp" % os.getpid())
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.writelines(keep)
            os.replace(tmp, p)
            self.log("david_ledger_trimmed", kept=len(keep))
        except OSError as e:
            self.log("david_ledger_error", error=str(e)[:160])

    def _atomic(self, name, obj):
        tmp = os.path.join(self.home, ".%s.%d.tmp" % (name, os.getpid()))
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False)
        os.replace(tmp, os.path.join(self.home, name))

    def _twin_if_new_day(self):
        """the twin = this body as it was before today's first lesson (yesterday's snapshot)."""
        tw = os.path.join(self.home, "twin")
        day = time.strftime("%Y-%m-%d")
        mark = os.path.join(tw, "DAY")
        try:
            if os.path.exists(mark) and open(mark).read().strip() == day:
                return
            if not os.path.exists(os.path.join(self.home, "body.json")):
                return
            os.makedirs(tw, exist_ok=True)
            for f in os.listdir(self.home):
                if f.endswith((".npz", ".json")) and not f.startswith("."):
                    shutil.copy2(os.path.join(self.home, f), os.path.join(tw, f))
            with open(mark, "w") as fh:
                fh.write(day)
        except Exception as e:
            self.log("david_twin_error", error=str(e)[:200])

    # ------------------------------------------------------------------ switches and counters
    def _sw(self, kind, brain):
        return brain in self._env[kind] or os.path.exists(os.path.join(self.home, "ctl", "%s-%s" % (kind, brain)))

    def silenced(self, brain):
        return self._sw("SILENCE", brain)

    def learn_off(self, brain):
        if self._reliving:                      # rebuilding the cache from the ledger is not a new lesson
            return self._sw("LEARN-OFF", brain)
        return (not self.explore) or self.listen_only or self._sw("LEARN-OFF", brain)

    def _drain_pending(self):
        """what she lived while the old rest rule held is learned now, in the order it happened. Each moment's
        surprise is measured before its lesson, so the list itself is her first learning curve."""
        p = os.path.join(self.home, "moments-pending.jsonl")
        if not os.path.exists(p):
            return
        n = 0
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                m["surprise"] = self.learn_moment(m)
                self.moments.append(m)
                n += 1
        self._pending_done = p                  # removed once save() has put these moments in the ledger
        self.count("yesod", drained_after_rest=n)
        self.log("david_drained", moments=n)

    def rl_off(self, brain):
        return self._sw("RL-OFF", brain)

    def set_switch(self, kind, brain, on, why):
        """the creature's own verdict moves a switch; the switch file is a receipt {who, why, at, restore}."""
        p = os.path.join(self.home, "ctl", "%s-%s" % (kind, brain))
        if on and not os.path.exists(p):
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"who": "miko-v4 exam", "why": why, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "restore": "rm " + p}, fh, ensure_ascii=False)
        elif not on and os.path.exists(p):
            os.remove(p)

    def switches(self, brain):
        return {"silence": self.silenced(brain), "learn_off": self._sw("LEARN-OFF", brain), "rl_off": self.rl_off(brain)}

    def count(self, brain, **inc):
        if self._reliving:
            return
        d = self.S["brains"].setdefault(brain, {"life": 0})
        for k, v in inc.items():
            d[k] = d.get(k, 0) + v

    # ------------------------------------------------------------------ codes
    @staticmethod
    def link_feats(url, anchor, src_title, ov=0):
        f = ["d:" + C.domain(url), "ov:%d" % min(int(ov or 0), 3)]
        a = (anchor or "").strip().lower()
        if a:
            f.append("A:" + a[:60])
        f += ["a:" + t for t in C.tokens(anchor, 12)]
        f += ["u:" + t for t in C.url_tokens(url, 8)]
        f += ["s:" + t for t in C.tokens(src_title, 8)]
        return f

    @staticmethod
    def leg_feats(url, depth, src_url=""):
        u = (url or "").lower()
        d = C.domain(u)
        f = ["d:" + d, "tld:" + d.rsplit(".", 1)[-1], "depth:%d" % min(int(depth or 0), 4)]
        path = u.split("//", 1)[-1].split("/", 1)[-1] if "/" in u.split("//", 1)[-1] else ""
        if "?" in u:
            f.append("has:query")
        ext = path.rsplit(".", 1)[-1][:5] if "." in path.rsplit("/", 1)[-1] else ""
        if ext:
            f.append("ext:" + ext)
        seg = path.split("/")[0][:24] if path else ""
        if seg:
            f.append("seg:" + d + "/" + seg)
        if src_url:
            f.append("from:" + C.domain(src_url))
        return f

    @staticmethod
    def page_code(title, claims_text):
        return C.code(["t:" + t for t in C.tokens((title or "") + " " + (claims_text or ""), 80)], CODE)

    def idf(self):
        return np.log((self.S["n_pages"] + 1.0) / (self.df + 1.0)) + 0.1

    # ------------------------------------------------------------------ Daat steers (before the fetch)
    def steer(self, q_terms, src_url, src_title, candidates, prior, blend, depth, seen):
        """candidates: [(url, anchor)]; seen(url) -> was this domain already visited in this run.
        Returns (new blend, per-candidate notes for the lived moment)."""
        n = len(candidates)
        notes = [dict() for _ in range(n)]
        if not n:
            return blend, notes
        self.count("daat", life=1)
        qd = C.code(["t:" + t for t in q_terms], CODE) if q_terms else np.zeros(0, dtype=np.int64)
        ql = set(q_terms or ())
        idf = self.idf()
        rel, val, nz = [0.0] * n, [0.0] * n, [0.0] * n
        daat_on, nz_on = not self.silenced("daat"), not self.silenced("netzach")
        rl = not self.rl_off("daat")
        for i, (u, a) in enumerate(candidates):
            ov = sum(1 for t in C.tokens(a, 12) + C.url_tokens(u, 8) if t in ql)
            notes[i] = {"anchor": (a or "")[:160], "src_title": (src_title or "")[:160], "src_url": src_url, "ov": ov}
            if daat_on:
                y = self.daat.fire(C.code(self.link_feats(u, a, src_title, ov), DAAT_IN), rl=rl)
                if len(qd):
                    rel[i] = float((y[qd] * idf[qd]).sum() / max(float(idf[qd].sum()), 1e-6))
                # worth: a page that will carry a verified sentence, or a measurement
                val[i] = float(min(max(y[Y_VERIFIED], y[Y_EVID], 0.0), 1.0))
            if nz_on and not seen(u):
                nz[i] = float(min(max(self.netzach.fire(
                    C.code(self.leg_feats(u, depth + 1, src_url), LEG_IN), rl=not self.rl_off("netzach"))[0], 0.0), 1.0))
        lo, hi = min(rel), max(rel)
        relu = [(r - lo) / (hi - lo) if hi > lo else 0.0 for r in rel]
        drive = [0.6 * relu[i] + 0.4 * val[i] for i in range(n)]
        alpha = 0.5 if self.silenced("tiferet") else float(self.S["alpha"])     # silenced = a plain sum of the hands
        if not daat_on:
            alpha = 0.0
        out = [(1.0 - alpha) * blend[i] + alpha * drive[i] + 0.15 * nz[i] for i in range(n)]
        po = sorted(range(n), key=lambda i: (-prior[i], i))
        do = sorted(range(n), key=lambda i: (-drive[i], i))
        den = float(max(n - 1, 1))
        for pos, i in enumerate(po):
            notes[i]["pp"] = round(pos / den, 3)
        for pos, i in enumerate(do):
            notes[i]["dp"] = round(pos / den, 3)
        for i in range(n):
            notes[i]["drive"] = round(drive[i], 3)
            notes[i]["nz"] = round(nz[i], 3)
        return out, notes

    # ------------------------------------------------------------------ Hod turns back (before the fetch)
    def turn_back(self, url, depth, src_url=""):
        if self.silenced("hod"):
            return None
        self.count("hod", life=1)
        dx = C.code(["d:" + C.domain(url)], LEG_IN)
        if self.hod.evidence(dx) < HOD_EVIDENCE:
            return None
        y = self.hod.fire(C.code(self.leg_feats(url, depth, src_url), LEG_IN), rl=not self.rl_off("hod"))
        p_fail, p_nothing = float(y[0]), float(y[0]) + float(y[1])     # the two ends exclude each other
        why = None
        if p_fail >= HOD_P:
            why = "hod: this road failed before (p=%.2f)" % p_fail
        elif p_nothing >= HOD_P_NOTHING:
            why = "hod: this road gave nothing before (p=%.2f)" % min(p_nothing, 1.0)
        if why and zlib.crc32((url or "").encode("utf-8", "replace")) % HOD_EXPLORE == 0:
            self.count("hod", walked_anyway=1)  # one road in ten is walked anyway: a road may have changed
            return None
        if why:
            self.count("hod", turned_back=1)
        return why

    # ------------------------------------------------------------------ Daat orders the papers that wait
    @staticmethod
    def paper_note(question, title, src=""):
        """a paper's 'link': its title is the anchor, the index that named it is where the link stood."""
        ql = set(C.tokens(question, 40))
        return {"anchor": (title or "")[:160], "src_title": ("paper index " + (src or "")).strip()[:160],
                "src_url": "", "ov": sum(1 for t in C.tokens(title, 12) if t in ql)}

    def paper_exam(self):
        """Daat's running exam on papers, each scored BEFORE it was learned:
        (her AUC, the vanilla twin's AUC, papers in the exam, of them with a verified sentence).
        The AUCs are None until the exam holds enough papers of both kinds."""
        ex = self.S.get("paper_exam") or []
        pos = sum(1 for e in ex if e[2])
        if len(ex) < PAPER_EXAM_MIN or pos < PAPER_EXAM_POS:
            return None, None, len(ex), pos
        lab = [e[2] for e in ex]
        return _auc([e[0] for e in ex], lab), _auc([e[1] for e in ex], lab), len(ex), pos

    def paper_sure(self):
        """the score above which Daat is sure of a waiting paper (see rank_papers)."""
        wrong = sorted(e[0] for e in (self.S.get("paper_exam") or []) if not e[2])
        return max(PAPER_SURE, wrong[int(0.95 * (len(wrong) - 1))]) if wrong else 1.0

    def rank_papers(self, question, papers):
        """papers: [(url, title, index name)] waiting to be judged. Returns one score per paper: Daat's
        prediction, from the title alone, that the abstract will carry a verified sentence or a measurement --
        or 0.0 where she is not sure: a paper she knows nothing of keeps the index's place (measured 05.12: her
        scores for titles of a kind never met were 0.05-0.2, noise). Sure = a score above what she gave to 95
        of 100 papers in her exam that then had no verified sentence (and never under PAPER_SURE). None (the
        index's own order stays) when Daat is silenced, when she is sure of none, or while her running exam on
        papers she had not yet learned does not beat the vanilla twin (title words shared with the question)."""
        if self.silenced("daat") or not papers:
            return None
        mine, twin, _n, _pos = self.paper_exam()
        if mine is None or twin is None or mine <= twin:
            return None
        rl = not self.rl_off("daat")
        sure = self.paper_sure()
        out = []
        for u, title, src in papers:
            n = self.paper_note(question, title, src)
            y = self.daat.fire(C.code(self.link_feats(u, n["anchor"], n["src_title"], n["ov"]), DAAT_IN), rl=rl)
            v = float(min(max(y[Y_VERIFIED], y[Y_EVID], 0.0), 1.0))
            out.append(round(v, 4) if v > sure else 0.0)
        if not any(out):
            return None
        self.count("daat", papers_ranked=len(papers), papers_moved_ahead=sum(1 for v in out if v))
        return out

    # ------------------------------------------------------------------ the sensed result of the step (the closed loop)
    def sense(self, question, cand, ok, url=None, title="", claims=(), n_verified=0, new_domain=False, error=None,
              run=None, n_measured=None, kind=None, page_text=None):
        """kind="paper": a paper read from an index (no fetch): its title was the link, its abstract is the page
        (page_text). Only Daat learns from it. n_measured: verified sentences that carry a measurement
        (None = not sensed)."""
        dv = cand.get("dv") or {}
        m = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "run": run, "q": (question or "")[:300],
             "url": cand.get("url"), "final_url": url, "depth": cand.get("depth", 0),
             "anchor": dv.get("anchor", ""), "src_title": dv.get("src_title", ""), "src_url": dv.get("src_url", ""),
             "ov": dv.get("ov", 0), "pp": dv.get("pp"), "dp": dv.get("dp"),
             "ok": bool(ok), "error": (error or "")[:120] if not ok else None,
             "title": (title or "")[:200],
             "claims": (page_text if page_text is not None else " ".join(claims or ()))[:900],
             "n_claims": len(claims or ()), "n_verified": int(n_verified or 0), "new_domain": bool(new_domain)}
        if n_measured is not None:
            m["n_measured"] = int(n_measured)
        if kind:
            m["kind"] = kind
        m["surprise"] = self.learn_moment(m)
        if self.explore:
            self.moments.append(m)
        return m["surprise"]

    def learn_moment(self, m, daat_only=False):
        """one lived moment teaches every learning brain. Shared by the live crawl, the harvest and the night.
        Returns Daat's surprise (1 - cos of predicted and real page code), measured BEFORE the lesson."""
        ok = bool(m.get("ok"))
        good = 1.0 if ok and m.get("n_verified", 0) > 0 else 0.0
        paper = m.get("kind") == "paper"
        daat_only = daat_only or paper          # no road was walked to a paper: the legs learn nothing from it
        x = C.code(self.link_feats(m.get("url") or "", m.get("anchor"), m.get("src_title"), m.get("ov", 0)), DAAT_IN)
        rl = not self.rl_off("daat")
        target = np.zeros(DAAT_OUT, dtype=np.float32)
        mask = None
        surprise = None
        if ok:
            yi = self.page_code(m.get("title"), m.get("claims"))
            target[yi] = 1.0
            target[Y_ALIVE] = 1.0
            target[Y_CLAIMS] = 1.0 if m.get("n_claims", 0) > 0 else 0.0
            target[Y_VERIFIED] = good
            target[Y_NEW] = good if m.get("new_domain") else 0.0
            if m.get("n_measured") is not None:
                target[Y_EVID] = 1.0 if m["n_measured"] > 0 else 0.0
            else:                               # a moment from before this sense existed: it teaches nothing there
                mask = np.ones(DAAT_OUT, dtype=np.float32)
                mask[Y_EVID] = 0.0
            pred = self.daat.fire(x, rl=rl)
            surprise = round(1.0 - C.cos(pred[:CODE], target[:CODE]), 4)
            if paper and not self._reliving and not self.learn_off("daat"):
                # her exam: what she said of this paper before the lesson, the vanilla twin's guess, what came
                ex = self.S.setdefault("paper_exam", [])
                ex.append([round(float(min(max(pred[Y_VERIFIED], pred[Y_EVID], 0.0), 1.0)), 4),
                           int(m.get("ov") or 0), int(good)])
                del ex[:-PAPER_EXAM_KEEP]
        else:                                   # a failed fetch: the page was never seen, only the facts were
            mask = np.zeros(DAAT_OUT, dtype=np.float32)
            mask[CODE:] = 1.0
        if not self.learn_off("daat"):
            self.daat.learn(x, target, rl=rl, mask=mask)
            if ok:
                self.df[yi] += 1
                self.S["n_pages"] += 1
            if paper:
                self.count("daat", papers_lived=1)
        if daat_only:
            return surprise
        if not self.learn_off("hod"):
            hx = C.code(self.leg_feats(m.get("url") or "", m.get("depth", 0), m.get("src_url", "")), LEG_IN)
            self.hod.learn(hx, np.array([0.0 if ok else 1.0, 1.0 if ok and not m.get("n_claims") else 0.0],
                                        dtype=np.float32), rl=not self.rl_off("hod"))
        if not self.learn_off("netzach") and (m.get("new_domain") or not ok):
            nx = C.code(self.leg_feats(m.get("url") or "", m.get("depth", 0), m.get("src_url", "")), LEG_IN)
            self.netzach.learn(nx, np.array([good], dtype=np.float32), rl=not self.rl_off("netzach"))
            self.count("netzach", steps_new=1)
        if not self.learn_off("tiferet") and m.get("pp") is not None and m.get("dp") is not None:
            base = float(self.S["base"])
            a = float(self.S["alpha"]) + 0.05 * (good - base) * (float(m["pp"]) - float(m["dp"]))
            self.S["alpha"] = min(max(a, 0.0), ALPHA_MAX)
            self.S["base"] = base + 0.02 * (good - base)
            self.count("tiferet", life=1)
        self.count("yesod", life=1)
        return surprise

    # ------------------------------------------------------------------ end of a run
    def close(self, run_id=None, summary=None):
        try:
            if summary:
                self.count("chesed", pages=summary.get("pages", 0))
                self.count("gevurah", rejected=summary.get("rejected", 0))
                self.count("malchut", answers=1)
            self.save()
        finally:
            if self._lock is not None:
                try:
                    self._lock.close()
                except Exception:
                    pass
                self._lock = None
