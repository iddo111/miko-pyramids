#!/usr/bin/env python3
# לזכרה של עלמה ז"ל
"""MIKO v2 organ pack proof — exercises every resident organ with REAL Hebrew.

Lane K4. Runs on eran3 against a live pack on :8731 (and optionally the 24B
manager on :8730). Prints one PASS/FAIL line per organ with a sample of the
real output, so the proof can be pasted to RAMCHAT. Stdlib only.

Usage:
  python3 organ_probe.py [--port 8731] [--deep] [--deep-port 8730]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PASS = 0
FAIL = 0


def post(url: str, payload: dict, timeout: float = 120.0):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8", "replace"))
        except Exception:
            return e.code, {"error": str(e)}


def get(url: str, timeout: float = 30.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8", "replace"))


def report(name: str, ok: bool, sample: str) -> None:
    global PASS, FAIL
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    print("%s %s :: %s" % ("PASS" if ok else "FAIL", name, sample[:180]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8731)
    ap.add_argument("--deep", action="store_true", help="also exercise the 24B manager")
    ap.add_argument("--deep-port", type=int, default=8730)
    args = ap.parse_args()
    base = "http://%s:%d" % (args.host, args.port)

    code, health = get(base + "/health")
    report("health", code == 200 and health.get("ok"),
           "rss=%.2fGB budget=%s organs=%s" % (
               health.get("total_rss_gb", -1), health.get("budget_gb"),
               {k: bool(v.get("loaded")) for k, v in health.get("organs", {}).items()}))
    budget_ok = health.get("total_rss_gb", 99) <= health.get("budget_gb", 6)
    report("budget<=6GB", budget_ok, "total_rss_gb=%.2f" % health.get("total_rss_gb", -1))

    # dictalm17 — OpenAI-compatible chat (the door_search contract)
    code, r = post(base + "/v1/chat/completions", {
        "model": "miko-organ",
        "messages": [{"role": "user", "content": "ענה במשפט אחד: מי כתב את התנ״ך?"}],
        "max_tokens": 80, "temperature": 0.2})
    text = ""
    try:
        text = r["choices"][0]["message"]["content"]
    except Exception:
        pass
    report("dictalm17 chat", code == 200 and bool(text.strip()), repr(text))

    # joint — morphology: והמסיבות must come apart into prefix + מסיבה
    code, r = post(base + "/organ/joint", {"sentences": ["והמסיבות בעיר היו רבות"]})
    toks = []
    try:
        toks = [t.get("token") for t in r["result"][0]["tokens"]]
    except Exception:
        pass
    report("joint morphology", code == 200 and any("מסיב" in str(t) for t in toks),
           "tokens=%s" % toks)

    # ner — finds the person and the place
    code, r = post(base + "/organ/ner", {"text": "אפרים קישון חי בפתח תקווה וכתב במעריב"})
    ents = r.get("result", []) if code == 200 else []
    joined = " ".join(e.get("text", "") for e in ents)
    report("ner entities", code == 200 and ("קישון" in joined or "פתח" in joined),
           json.dumps(ents, ensure_ascii=False))

    # heq — the answer span inside a Hebrew page (feeds logic rule P1)
    ctx = ("הניצחונות היו להקת טראנס ישראלית שפעלה בשנות התשעים. "
           "חברי הלהקה היו מייקי ואסף. הלהקה הוציאה את האלבום הראשון שלה בשנת 1998.")
    code, r = post(base + "/organ/heq", {"question": "באיזו שנה יצא האלבום הראשון?",
                                         "context": ctx})
    ans = r.get("answer", "") if code == 200 else ""
    report("heq span", code == 200 and "1998" in ans, json.dumps(r, ensure_ascii=False))

    # embed — Hebrew<->English similarity
    code, r = post(base + "/organ/similarity", {"a": "שלום עולם", "b": "hello world"})
    cos_same = r.get("cosine", -1) if code == 200 else -1
    code2, r2 = post(base + "/organ/similarity", {"a": "שלום עולם", "b": "quantum chromodynamics"})
    cos_diff = r2.get("cosine", -1) if code2 == 200 else -1
    report("embed similarity", code == 200 and cos_same > cos_diff,
           "cos(שלום עולם,hello world)=%.3f cos(שלום עולם,qcd)=%.3f" % (cos_same, cos_diff))

    if args.deep:
        dbase = "http://%s:%d" % (args.host, args.deep_port)
        code, h = get(dbase + "/health")
        report("24d health", code == 200,
               json.dumps(h, ensure_ascii=False))
        code, r = post(dbase + "/v1/chat/completions", {
            "model": "dictalm-24b",
            "messages": [{"role": "user", "content": "מה ההבדל בין קושיא לתירוץ? ענה בקצרה."}],
            "max_tokens": 120, "temperature": 0.2}, timeout=600)
        text = ""
        try:
            text = r["choices"][0]["message"]["content"]
        except Exception:
            pass
        if code == 503:
            report("24b honest-503", True, json.dumps(r, ensure_ascii=False))
        else:
            report("24b chat", code == 200 and bool(text.strip()), repr(text))

    print("PROBE RESULT: %d pass, %d fail" % (PASS, FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
