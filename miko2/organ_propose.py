# -*- coding: utf-8 -*-
"""Ask Peretz for one ranking organ. Keep it only on paper until a locked eval rises.

The prompt has no exam question and no exam answer. The smart door is called
as a client. This file does not start, stop, or restart anything on eran3.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import live_rank  # noqa: E402
import organ_gate  # noqa: E402

DOOR = os.environ.get("MIKO_PROPOSE_URL", "http://127.0.0.1:8457/v1/chat/completions")
MODEL = os.environ.get("MIKO_PROPOSE_MODEL", "peretz-strict")
BORER = os.environ.get("MIKO_BORER", r"D:\CLAUDE\borer\borer.py")
ORGAN_ID = "O20261027"

PROMPT = """Write ONE Python function and nothing else.

def organ(features):
    ...

features is a dict of numbers already computed for one link.
Keys you may read with features.get or features["key"]:
anchor_q_overlap, depth, domain_seen, anchor_len, looks_primary, wiki.
anchor_script is "he" or "latin" when present; do not rely on it.

Return one float. Higher means read this link sooner.
Prefer anchor overlap with the question, encyclopedia pages (wiki), and primary sources (looks_primary).
Prefer a smaller depth and a domain_seen that is still low.
Use only arithmetic and comparisons. No imports, no loops, no files, no network,
no dunder names, no comments about the rules.
Do not mention any exam, question, or answer. Return only the function.
"""


def ask_peretz(prompt: str) -> str:
    body = json.dumps({
        "model": MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You write one pure Python function. No imports. No files. No network."},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(DOOR, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    return data["choices"][0]["message"]["content"]


def judge(source: str) -> dict:
    import subprocess
    question = "Should MIKO keep this new ranking organ in the live ranker?"
    evidence = (
        "The organ is a pure function of link features "
        "(overlap, depth, domain_seen, wiki, primary). "
        "It is not active. It is kept in the score only if a later locked eval "
        "beats answer_hit 0.65. No exam question is in this evidence. Source:\n"
        + source[:1800]
    )
    proc = subprocess.run(
        [sys.executable, BORER, "decide", question,
         "--options", "KEEP", "KILL",
         "--evidence", evidence,
         "--json", "--no-post"],
        capture_output=True, text=True, encoding="utf-8", timeout=600,
    )
    out = (proc.stdout or "").strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"error": "borer", "returncode": proc.returncode,
                "stdout": out[-800:], "stderr": (proc.stderr or "")[-800:]}


def main() -> int:
    folder = os.path.join(HERE, "organs")
    os.makedirs(folder, exist_ok=True)
    try:
        reply = ask_peretz(PROMPT)
    except Exception as exc:
        rec = {"id": ORGAN_ID, "verdict": "door_failed", "active": False,
               "error": "%s: %s" % (type(exc).__name__, exc)}
        live_rank.get_live().add_organ(rec)
        print(json.dumps(rec, ensure_ascii=False))
        return 1
    src = organ_gate.extract_source(reply)
    err = organ_gate.safety_error(src)
    path = os.path.join(folder, ORGAN_ID + ".py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src + ("\n" if src and not src.endswith("\n") else ""))
    if err:
        rec = {"id": ORGAN_ID, "verdict": "killed_unsafe", "active": False,
               "safety": err, "path": path, "source": src[:2000]}
        live_rank.get_live().add_organ(rec)
        print(json.dumps({k: rec[k] for k in ("id", "verdict", "safety")}, ensure_ascii=False))
        return 2
    try:
        organ_gate.compile_organ(src)
    except Exception as exc:
        rec = {"id": ORGAN_ID, "verdict": "killed_unsafe", "active": False,
               "safety": str(exc), "path": path, "source": src[:2000]}
        live_rank.get_live().add_organ(rec)
        print(json.dumps({k: rec[k] for k in ("id", "verdict", "safety")}, ensure_ascii=False))
        return 2
    ruling = judge(src)
    box = ruling.get("ruling") if isinstance(ruling.get("ruling"), dict) else {}
    choice = box.get("choice")
    votes = box.get("tally") or {}
    verdict = choice or box.get("ruling") or "NO_DECISION"
    keep = box.get("decided") is True and str(choice).upper() == "KEEP"
    judges = [{"judge": v.get("judge"), "choice": v.get("choice")}
              for v in (ruling.get("verdicts") or [])]
    rec = {
        "id": ORGAN_ID,
        "verdict": "borer_keep_awaiting_eval" if keep else "borer_" + str(verdict).lower().replace(" ", "_"),
        "active": False,
        "path": path,
        "source": src[:2000],
        "borer_ruling": verdict,
        "borer_votes": votes,
        "borer_judges": judges,
        "note": "inactive until a locked eval beats answer_hit 0.65",
    }
    live_rank.get_live().add_organ(rec)
    print(json.dumps({
        "id": ORGAN_ID,
        "verdict": rec["verdict"],
        "ruling": verdict,
        "votes": votes,
        "judges": judges,
        "active": False,
        "borer_ok": "error" not in ruling,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
