"""etzmind.night - a mind's night: replay hard questions and good points, keep the trust/calibration change only
if the exam did not get worse.
Vanilla: snapshot + exam + rollback / Novel: David's night (eran1:~/david/branches/night_replay.py, copied in as
_night_replay.py, logic not forked) applied to a non-neural mind.

Moments: the klipot ledger's hard questions are gathered first; the graded good points (outcome >= good_min) are
replayed first (azamra) - NightReplay replays by gain, so good points get gain 1 + outcome, hard ones < 1.
Keep-or-rollback applies to the trust table and calibrator only (not ledgers, not counters).
"""
import json
import os

from ._night_replay import NightReplay
from .keep import read_jsonl


class Night:
    def __init__(self, tree, window=(2, 6), passes=1, top_k=50, tol=0.0, good_min=0.9, keep_moments=200):
        self.tree = tree
        self.good_min = float(good_min)
        self.nr = NightReplay(tree.home, window=window, keep_moments=keep_moments, passes=passes, top_k=top_k,
                              tol=tol, higher_is_better=True)
        self.p_seen = os.path.join(self.nr.dir, "etzmind_gathered.json")

    def _seen(self):
        try:
            with open(self.p_seen, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"klipot_offset": 0, "grades_offset": 0, "q": []}

    def gather(self):
        """Log new moments from klipot.jsonl (hard questions first) and grades.jsonl (good points). -> count."""
        seen = self._seen()
        known = set(seen.get("q", []))
        kl, k_end = read_jsonl(self.tree.keep.p_klipot, seen.get("klipot_offset", 0))
        gr, g_end = read_jsonl(self.tree.keep.p_grades, seen.get("grades_offset", 0))
        hard = {}
        for r in kl:
            if r.get("question") and r.get("q_sha"):
                h = hard.setdefault(r["q_sha"], {"question": r["question"], "qkind": r.get("qkind"), "n": 0})
                h["n"] += 1
        n = 0
        for sha, h in sorted(hard.items(), key=lambda kv: -kv[1]["n"]):          # hard questions first
            if "hard:" + sha in known:
                continue
            self.nr.log_good_moment({"kind": "hard", "question": h["question"], "qkind": h["qkind"],
                                     "q_sha": sha, "klipot_n": h["n"]}, "hard-" + sha,
                                    gain=h["n"] / (h["n"] + 1.0))
            known.add("hard:" + sha)
            n += 1
        for r in gr:
            o = float(r.get("outcome", 0.0))
            sha = r.get("q_sha")
            if o >= self.good_min and r.get("question") and sha and "good:" + sha not in known:
                self.nr.log_good_moment({"kind": "good", "question": r["question"], "qkind": r.get("kind"),
                                         "q_sha": sha, "outcome": o, "run": r.get("run")}, "good-" + sha,
                                        gain=1.0 + o)
                known.add("good:" + sha)
                n += 1
        tmp = self.p_seen + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"klipot_offset": k_end, "grades_offset": g_end, "q": sorted(known)[-5000:]}, f)
        os.replace(tmp, self.p_seen)
        return n

    def moments(self):
        return self.nr.moments()

    def maybe_night(self, replay_fn, exam_fn, twin_exam_fn=None, now=None):
        """Call often; acts only inside the window, once per night. replay_fn(payload) re-asks / re-checks one
        moment (it may call tree.run and tree.feedback); exam_fn() -> held-out score (higher = better)."""
        if not self.nr.in_window(now) or self.nr.done_tonight(now):
            return None                                               # cheap when it is not night
        self.gather()
        rec = self.nr.maybe_night(self.tree._trust_calib_state, self.tree._set_trust_calib, replay_fn, exam_fn,
                                  twin_exam_fn, now=now)
        if rec:
            self.tree.save("night-%s" % ("kept" if rec.get("kept") else "rolled-back"))
        return rec

    def run_night(self, replay_fn, exam_fn, twin_exam_fn=None, passes=None, top_k=None):
        """Force a night now (tests, a manual night)."""
        self.gather()
        rec = self.nr.run_night(self.tree._trust_calib_state, self.tree._set_trust_calib, replay_fn, exam_fn,
                                twin_exam_fn, passes=passes, top_k=top_k)
        if rec.get("kept") or rec.get("rolled_back"):
            self.tree.save("night-%s" % ("kept" if rec.get("kept") else "rolled-back"))
        return rec
