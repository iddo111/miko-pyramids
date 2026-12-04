# -*- coding: utf-8 -*-
"""harvest.py -- MIKO's own past, lived again: her old run journals become moments, in the order they happened.

    python -m david.harvest --runs ~/miko-v2/miko2/runs --state ~/miko-v4/state [--holdout 0.1] [--limit N]

The last --holdout share of the runs (by time) is NEVER learned before the exam. The exam prints, per brain,
today vs the frozen twin (the body before any lesson) vs chance vs a [vanilla] ruler.  Nothing here touches the net.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

from . import body as B
from . import cells as C


def _norm(u):
    u = (u or "").split("#")[0].rstrip("/").lower()
    return u.replace("http://", "https://")


def journal_moments(path):
    """one run journal -> its moments (same record the live crawl writes)."""
    q, run = "", os.path.basename(os.path.dirname(path))
    titles, picks, seen_dom, out = {}, {}, set(), []
    pending = None
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return out
    with fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            k = e.get("kind")
            if k == "start":
                q = e.get("question") or ""
            elif k == "ranked_links":
                src = e.get("url") or ""
                for pos, p in enumerate(e.get("picks") or []):
                    picks[_norm(p.get("url"))] = {"anchor": p.get("anchor") or "", "src_url": src,
                                                  "src_title": titles.get(_norm(src), ""),
                                                  "prior": p.get("prior"), "blend": p.get("blend")}
            elif k == "fetch_ok":
                u = e.get("url") or ""
                titles[_norm(u)] = e.get("title") or ""
                d = C.domain(u)
                pk = picks.get(_norm(u), {})
                ql = set(C.tokens(q, 40))
                ov = sum(1 for t in C.tokens(pk.get("anchor", ""), 12) + C.url_tokens(u, 8) if t in ql)
                pending = {"t": e.get("t"), "run": run, "q": q[:300], "url": u, "final_url": u,
                           "depth": e.get("depth", 0), "anchor": pk.get("anchor", ""),
                           "src_title": pk.get("src_title", ""), "src_url": pk.get("src_url", ""), "ov": ov,
                           "pp": None, "dp": None, "ok": True, "error": None, "title": (e.get("title") or "")[:200],
                           "claims": "", "n_claims": 0, "n_verified": 0, "new_domain": d not in seen_dom,
                           "prior": pk.get("prior"), "blend": pk.get("blend")}
                seen_dom.add(d)
                out.append(pending)
            elif k == "claims" and pending is not None and _norm(e.get("url")) == _norm(pending["url"]):
                cl = e.get("claims") or []
                pending["claims"] = " ".join(cl)[:900]
                pending["n_claims"] = len(cl)
                pending["n_verified"] = int(e.get("verified") or 0)
                if "verified" not in e:      # journals before 13.10 logged only the non-verified verdicts
                    pending["n_verified"] = max(len(cl) - len(e.get("verdicts") or []), 0)
            elif k == "fetch_fail":
                u = e.get("url") or ""
                pk = picks.get(_norm(u), {})
                d = C.domain(u)
                out.append({"t": e.get("t"), "run": run, "q": q[:300], "url": u, "final_url": None, "depth": 0,
                            "anchor": pk.get("anchor", ""), "src_title": pk.get("src_title", ""),
                            "src_url": pk.get("src_url", ""), "ov": 0, "pp": None, "dp": None, "ok": False,
                            "error": (e.get("error") or "")[:120], "title": "", "claims": "", "n_claims": 0,
                            "n_verified": 0, "new_domain": d not in seen_dom,
                            "prior": pk.get("prior"), "blend": pk.get("blend")})
    return out


def auc(scores, labels):
    """probability that a positive outranks a negative (ties = half). None when one class is missing."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    order = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i, n = 0.0, 0, len(order)
    while i < n:
        j = i
        while j < n and order[j][0] == order[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for t in range(i, j) if order[t][1])
        i = j
    return round((rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)), 4)


def exam(body, moments, seed=7):
    """frozen exam on moments the body never learned. Returns a dict of numbers, each beside its control."""
    rng = random.Random(seed)
    oks = [m for m in moments if m["ok"]]
    res = {"n_moments": len(moments), "n_pages": len(oks)}
    codes = [B.Body.page_code(m["title"], m["claims"]) for m in oks]
    cs_rl, cs_bio, cs_chance, cs_copy = [], [], [], []
    v_rl, v_bio, lab_v, v_prior, lab_p, v_rl_p, v_bio_p = [], [], [], [], [], [], []
    for m, yi in zip(oks, codes):
        x = C.code(body.link_feats(m["url"], m["anchor"], m["src_title"], m["ov"]), B.DAAT_IN)
        y = C.dense(yi, B.CODE)
        p_rl, p_bio = body.daat.fire(x, rl=True), body.daat.fire(x, rl=False)
        cs_rl.append(C.cos(p_rl[:B.CODE], y))
        cs_bio.append(C.cos(p_bio[:B.CODE], y))
        cs_chance.append(C.cos(p_rl[:B.CODE], C.dense(codes[rng.randrange(len(codes))], B.CODE)))
        cs_copy.append(C.cos(C.dense(C.code(["t:" + t for t in C.tokens(m["anchor"], 12) + C.url_tokens(m["url"], 8)],
                                            B.CODE), B.CODE), y))
    for m in moments:
        x = C.code(body.link_feats(m["url"], m["anchor"], m["src_title"], m["ov"]), B.DAAT_IN)
        good = 1 if m["ok"] and m["n_verified"] > 0 else 0
        p_rl = body.daat.fire(x, rl=True)[B.Y_VERIFIED]
        v_rl.append(float(p_rl))
        v_bio.append(float(body.daat.fire(x, rl=False)[B.Y_VERIFIED]))
        lab_v.append(good)
        if m.get("prior") is not None:
            v_prior.append(float(m["prior"]))
            v_rl_p.append(float(p_rl))
            v_bio_p.append(v_bio[-1])
            lab_p.append(good)
    mean = lambda v: round(float(np.mean(v)), 4) if v else None
    d_rl, h_rl, n_rl = (not body.rl_off(b) for b in ("daat", "hod", "netzach"))   # the switches as they stand now
    res["daat_jepa_cos"] = {"today (as she runs) [novel]": mean(cs_rl if d_rl else cs_bio), "with returning light [novel]": mean(cs_rl), "without returning light [novel]": mean(cs_bio),
                            "twin (unborn body)": 0.0, "chance (another page)": mean(cs_chance),
                            "copy the anchor [vanilla]": mean(cs_copy)}
    res["daat_value_auc"] = {"today (as she runs) [novel]": auc(v_rl if d_rl else v_bio, lab_v), "with returning light [novel]": auc(v_rl, lab_v), "without returning light [novel]": auc(v_bio, lab_v),
                             "chance": 0.5, "n": len(lab_v), "good_rate": mean(lab_v)}
    res["daat_value_auc_on_old_picks"] = {"today (as she runs) [novel]": auc(v_rl_p if d_rl else v_bio_p, lab_p),
                                          "old code prior [vanilla]": auc(v_prior, lab_p), "n": len(lab_p)}
    # hod: will this step fail?
    hs, hb, hl, dom_rate = [], [], [], []
    for m in moments:
        hx = C.code(body.leg_feats(m["url"], m["depth"], m["src_url"]), B.LEG_IN)
        hs.append(float(body.hod.fire(hx, rl=True)[0]))
        hb.append(float(body.hod.fire(hx, rl=False)[0]))
        hl.append(0 if m["ok"] else 1)
        dom_rate.append(float(body.hod.fire(C.code(["d:" + C.domain(m["url"])], B.LEG_IN), rl=False)[0]))
    turned = [body.turn_back(m["url"], m["depth"], m["src_url"]) is not None for m in moments]
    n_fail = sum(hl)
    res["hod_fail_auc"] = {"today (as she runs) [novel]": auc(hs if h_rl else hb, hl), "with returning light [novel]": auc(hs, hl), "without returning light [novel]": auc(hb, hl),
                           "domain fail rate only [vanilla]": auc(dom_rate, hl), "chance": 0.5,
                           "fail_rate": mean(hl)}
    res["hod_turn_back"] = {"fails_saved": sum(1 for t, l in zip(turned, hl) if t and l), "fails": n_fail,
                            "good_pages_lost": sum(1 for t, m in zip(turned, moments)
                                                   if t and m["ok"] and m["n_verified"] > 0),
                            "good_pages": sum(lab_v), "threshold": B.HOD_P}
    ns, nb, nl = [], [], []
    for m in moments:
        if m["new_domain"] or not m["ok"]:
            nx = C.code(body.leg_feats(m["url"], m["depth"], m["src_url"]), B.LEG_IN)
            ns.append(float(body.netzach.fire(nx, rl=True)[0]))
            nb.append(float(body.netzach.fire(nx, rl=False)[0]))
            nl.append(1 if m["ok"] and m["n_verified"] > 0 else 0)
    res["netzach_new_place_auc"] = {"today (as she runs) [novel]": auc(ns if n_rl else nb, nl), "with returning light [novel]": auc(ns, nl), "without returning light [novel]": auc(nb, nl),
                                    "chance": 0.5, "n": len(nl)}
    return res


def rl_verdict(body, r, margin=0.01):
    """David law: a step that lowers quality is switched off. Returning light stays on in a brain only where
    that brain's own exam (new questions, new pages) is not worse with it than without it."""
    out = {}
    for brain, with_rl, without in (
            ("daat", r["daat_jepa_cos"]["with returning light [novel]"], r["daat_jepa_cos"]["without returning light [novel]"]),
            ("hod", r["hod_fail_auc"]["with returning light [novel]"], r["hod_fail_auc"]["without returning light [novel]"]),
            ("netzach", r["netzach_new_place_auc"]["with returning light [novel]"], r["netzach_new_place_auc"]["without returning light [novel]"])):
        if with_rl is None or without is None:
            continue
        off = with_rl < without - margin
        body.set_switch("RL-OFF", brain, off, "exam: with returning light %.4f, without %.4f" % (with_rl, without))
        out[brain] = {"with_rl": with_rl, "without_rl": without, "returning_light": "OFF" if off else "ON"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--holdout", type=float, default=0.2, help="share of QUESTIONS held out (by hash)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--learn-holdout-after", action="store_true",
                    help="after the exam, live the held-out moments too (life goes on)")
    a = ap.parse_args()
    runs = sorted(d for d in os.listdir(os.path.expanduser(a.runs)) if d[:8].isdigit())
    if a.limit:
        runs = runs[-a.limit:]
    cut = len(runs)
    import zlib
    held_q = lambda q: (zlib.crc32((q or "").strip().lower().encode("utf-8")) % 1000) < int(a.holdout * 1000)
    os.environ["MIKO_STATE_DIR"] = os.path.expanduser(a.state)
    body = B.Body.open()
    if not body.explore:
        sys.exit("the body is busy or frozen: no harvest")
    if body.listen_only:
        body.close()
        sys.exit("Shabbat or holiday: she rests, no harvest (run it after havdalah)")
    t0, n_m, hold, held_runs, trained_urls = time.time(), 0, [], 0, set()
    ledger = open(os.path.join(body.home, "moments.jsonl"), "a", encoding="utf-8")
    for i, r in enumerate(runs):
        ms = journal_moments(os.path.join(os.path.expanduser(a.runs), r, "journal.jsonl"))
        if ms and held_q(ms[0]["q"]):          # a held-out QUESTION: none of its runs is learned before the exam
            hold.extend(ms)
            held_runs += 1
            continue
        for m in ms:
            trained_urls.add(_norm(m["url"]))
            m["surprise"] = body.learn_moment(m)
            ledger.write(json.dumps(m, ensure_ascii=False) + "\n")
            n_m += 1
        if i % 500 == 0:
            print("%s run %d/%d moments %d (%.0f s)" % (time.strftime("%H:%M:%S"), i, cut, n_m, time.time() - t0),
                  flush=True)
    ledger.close()
    counts = json.dumps(body.S["brains"])
    body.explore = False                                   # the exam is frozen
    # the honest exam: held-out questions AND pages she never met; each page counted once
    new, seen_u = [], set()
    for m in hold:
        u = _norm(m["url"])
        if u not in trained_urls and u not in seen_u:
            seen_u.add(u)
            new.append(m)
    res = {"held_out_questions": sorted(set(m["q"][:60] for m in hold)),
           "NEW questions + NEW pages (the honest exam)": exam(body, new),
           "new questions, any page (pages may be remembered)": exam(body, hold)}
    body.S["brains"] = json.loads(counts)
    res["rl_verdict"] = rl_verdict(body, res["NEW questions + NEW pages (the honest exam)"])
    res.update({"runs_learned": cut - held_runs, "runs_held_out": held_runs, "moments_learned": n_m,
                "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "first_run": runs[0] if runs else None, "last_run": runs[-1] if runs else None})
    body.explore = True
    if a.learn_holdout_after:
        with open(os.path.join(body.home, "moments.jsonl"), "a", encoding="utf-8") as ledger:
            for m in hold:
                m["surprise"] = body.learn_moment(m)
                ledger.write(json.dumps(m, ensure_ascii=False) + "\n")
        res["held_out_lived_after_exam"] = len(hold)
    body.count("yesod", harvests=1)
    body.close()
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        with open(os.path.expanduser(a.out), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
