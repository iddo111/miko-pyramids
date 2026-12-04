# -*- coding: utf-8 -*-
"""night.py -- MIKO's night (David law: good points first, then the moments of the largest error; keep or roll back).

    python -m david.night  --state ~/miko-v4/state            # one night
    python -m david.night  --state ~/miko-v4/state --report   # the organ table: today vs the twin, no learning

Yesod kept every lived moment in moments.jsonl. The night:
  1. holds out every 10th of the newest 3000 moments (the night's exam, never replayed tonight)
  2. replays the good points first (pages that gave verified claims and were foreseen best),
     then the moments Daat foresaw worst (largest surprise)
  3. measures before and after on the held-out moments; a night that made her worse is rolled back.
No network, CPU only. Writes one row to night.jsonl and a diary line with the day's good point.
"""
import argparse
import json
import os
import shutil
import sys
import time

from . import body as B
from .harvest import exam

GOOD, HARD = 300, 1200


def read_moments(home, cap=B.MOMENTS_CAP):
    p = os.path.join(home, "moments.jsonl")
    out = []
    if os.path.exists(p):
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    if len(out) > cap:                                   # trim the ledger: the newest moments stay
        out = out[-cap:]
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for m in out:
                fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
    return out


def split(moments):
    tail = moments[-3000:]
    held = [m for i, m in enumerate(tail) if i % 10 == 0]
    held_ids = set(id(m) for m in held)
    rest = [m for m in moments if id(m) not in held_ids]
    return rest, held


def _key(res):
    return (res["daat_jepa_cos"]["today (as she runs) [novel]"] or 0.0, res["daat_value_auc"]["today (as she runs) [novel]"] or 0.5,
            res["hod_fail_auc"]["today (as she runs) [novel]"] or 0.5)


def organ_table(today, twin):
    rows = [("daat (JEPA: foresee the next page)", "yes, through the fetch + Bina's claims",
             today["daat_jepa_cos"]["today (as she runs) [novel]"], twin["daat_jepa_cos"]["today (as she runs) [novel]"],
             "cos; chance %s" % today["daat_jepa_cos"]["chance (another page)"]),
            ("daat (value: will it give a verified claim)", "yes, through Gevurah's verdicts",
             today["daat_value_auc"]["today (as she runs) [novel]"], twin["daat_value_auc"]["today (as she runs) [novel]"], "AUC; chance 0.5"),
            ("hod (turn back before a dead road)", "yes, through the fetch result",
             today["hod_fail_auc"]["today (as she runs) [novel]"], twin["hod_fail_auc"]["today (as she runs) [novel]"], "AUC; chance 0.5"),
            ("netzach (go somewhere new)", "yes, through Gevurah's verdicts on new places",
             today["netzach_new_place_auc"]["today (as she runs) [novel]"], twin["netzach_new_place_auc"]["today (as she runs) [novel]"], "AUC; chance 0.5")]
    return [{"organ": r[0], "loop_closed": r[1], "today": r[2], "twin": r[3], "unit": r[4]} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sd = os.path.expanduser(a.state)
    os.environ["MIKO_STATE_DIR"] = sd
    home = os.path.join(sd, "david")
    if a.report:
        os.environ["MIKO_DAVID_FROZEN"] = "1"
        today = B.Body.open()
        _, held = split(read_moments(home))
        r_today = exam(today, held)
        os.environ["MIKO_DAVID_TWIN"] = "1"
        twin = B.Body.open()
        r_twin = exam(twin, held)
        cj = os.path.join(home, "creature.json")
        out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "held_out_moments": len(held),
               "organs": organ_table(r_today, r_twin), "tiferet_alpha": today.S["alpha"],
               "twin_day": open(os.path.join(home, "twin", "DAY")).read().strip()
               if os.path.exists(os.path.join(home, "twin", "DAY")) else None,
               "creature": json.load(open(cj, encoding="utf-8")) if os.path.exists(cj) else None}
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    body = B.Body.open()
    if not body.explore:
        sys.exit("the body is busy or frozen: no night")
    if body.listen_only:
        body.close()
        sys.exit("Shabbat or holiday: she rests, no night replay")
    rest, held = split(read_moments(home))
    if len(held) < 50:
        body.close()
        sys.exit("too few lived moments for a night (%d held)" % len(held))
    saved_counts = json.dumps(body.S["brains"])
    body.explore = False
    before = exam(body, held)
    body.S["brains"] = json.loads(saved_counts)
    body.explore = True
    seen_pages = [m for m in rest if m.get("ok")]
    good = sorted((m for m in seen_pages if m.get("n_verified", 0) > 0),
                  key=lambda m: (m.get("surprise") if m.get("surprise") is not None else 1.0, -m.get("n_verified", 0)))[:GOOD]
    hard = sorted(seen_pages, key=lambda m: -(m.get("surprise") or 0.0))[:HARD]
    back = os.path.join(home, "night-before")
    kb = _key(before)
    stages, k_now = [], kb

    def snapshot():
        shutil.rmtree(back, ignore_errors=True)
        os.makedirs(back)
        body.save()                                       # what is in memory now is the state to come back to
        for f in os.listdir(home):
            if f.endswith((".npz", ".json")) and not f.startswith("."):
                shutil.copy2(os.path.join(home, f), os.path.join(back, f))

    # two stages, each judged by her own exam: the good points first, then the moments she foresaw worst
    for name, ms in (("good points", good), ("largest error", hard)):
        snapshot()
        for m in ms:
            body.learn_moment(m)
        counts = json.dumps(body.S["brains"])
        body.explore = False
        ka = _key(exam(body, held))
        body.S["brains"] = json.loads(counts)
        body.explore = True
        keep = ka[0] >= k_now[0] - 0.002 and ka[1] >= k_now[1] - 0.01 and ka[2] >= k_now[2] - 0.01
        stages.append({"stage": name, "replayed": len(ms), "jepa_cos": ka[0], "value_auc": ka[1], "hod_auc": ka[2],
                       "kept": bool(keep)})
        if keep:
            k_now = ka
        else:                                             # this stage made her worse: it is undone
            for sh in (body.daat, body.hod, body.netzach):
                sh.load(back)
            with open(os.path.join(back, "body.json"), encoding="utf-8") as fh:
                body.S.update(json.load(fh))
            body.df = B.np.asarray(body.S["df"], dtype=B.np.float32)
    gp = good[0] if good else None
    row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "held_out": len(held),
           "before": {"jepa_cos": kb[0], "value_auc": kb[1], "hod_auc": kb[2]}, "stages": stages,
           "after": {"jepa_cos": k_now[0], "value_auc": k_now[1], "hod_auc": k_now[2]},
           "kept": any(st["kept"] for st in stages),
           "good_point": {"q": gp.get("q"), "title": gp.get("title"), "url": gp.get("url"),
                          "n_verified": gp.get("n_verified")} if gp else None}
    body.count("yesod", nights=1)
    body.close()
    with open(os.path.join(home, "night.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
