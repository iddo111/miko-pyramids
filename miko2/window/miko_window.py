#!/usr/bin/env python3
"""miko_window.py -- MIKO v2 observation window (lane M2).

> BROKEN WINDOWS LAW: if it's not working, fix it IMMEDIATELY. Test the REAL output.

What it is: ONE plain page (Hebrew + English, refresh 30 s) showing the live
step / mode / rewards from <run>/heartbeat.json, plus a journal tail and ops,
plus the M3-ASK box: Iddo asks MIKO a question from the page itself.
What it is NOT (One-Harness law): no brain, no memory of its own. It READS the
run directory named in the config. The ONE write it is allowed (lane M3-ASK):
POST /ask appends {id, q, ts} to <run>/questions.jsonl (fsync) -- the brain's
run loop owns answers.jsonl and every other file. It never imports the brain
(no alma_lang, no miko_brain, no torch): stdlib only.

Config (same REQUIRED shape as Yigal's live_run.json):
  required: run_dir, box, port, hb_s
  optional: name, bind, journal (default journal.jsonl), ckpt (default state.ckpt)

Run (on the box that holds the run dir):
  PYTHONIOENCODING=utf-8 nice -n 19 python3 miko_window.py \
    --config live_run.json --bind <tailnet-ip> --port 8870
Endpoints: /  /api/state.json  /healthz (503 when the heartbeat is stale/missing)
           POST /ask {q} (form or JSON; empty or >2000 chars -> honest 400)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import heartbeat as HB  # noqa: E402  (M2 contract module -- stdlib only, no brain)

REQUIRED = ("run_dir", "box", "port", "hb_s")
REFRESH_S = 30
TAIL_N = 15
TAIL_BYTES = 128 * 1024

# M3-ASK: the question box
MAX_Q_CHARS = 2000
MAX_POST_BYTES = 64 * 1024
ASK_STATUS_HE = {"searching": "מחפש", "done": "ענה", "error": "שגיאה"}

_TB_LOCK = threading.Lock()
TRACEBACKS = {"n": 0, "last": None}


def _note_tb(where: str) -> None:
    with _TB_LOCK:
        TRACEBACKS["n"] += 1
        TRACEBACKS["last"] = "%s: %s" % (where, traceback.format_exc(limit=3)[-400:])


def load_config(path) -> dict:
    """THE one config. Raises ValueError on a missing required key -- a window
    that guesses its run dir is a second source of truth."""
    p = Path(path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("%s: not a JSON object" % p)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError("%s: missing required key(s) %s" % (p, ", ".join(missing)))
    out = dict(cfg)
    out["_path"] = str(p)
    out["run_dir"] = str(Path(os.path.expanduser(str(cfg["run_dir"]))))
    out["hb_s"] = float(cfg["hb_s"])
    out["port"] = int(cfg["port"])
    if out["hb_s"] <= 0:
        raise ValueError("%s: hb_s must be > 0" % p)
    out["name"] = str(cfg.get("name", "מיקו / MIKO v2"))
    out["journal"] = str(cfg.get("journal", "journal.jsonl"))
    out["ckpt"] = str(cfg.get("ckpt", "state.ckpt"))
    return out


# ====================================================================== readers
def _read_jsonl(path: Path) -> list:
    """Tolerant JSONL reader (dict records only). Never raises."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        pass
    return out


def read_ask(run_dir: str) -> dict:
    """Questions in file order + the LATEST answer record per id."""
    questions = [r for r in _read_jsonl(Path(run_dir) / "questions.jsonl")
                 if r.get("id") and r.get("q")]
    answers = {}
    for rec in _read_jsonl(Path(run_dir) / "answers.jsonl"):
        if rec.get("id"):
            answers[str(rec["id"])] = rec
    return {"questions": questions, "answers": answers}


_ASK_LOCK = threading.Lock()


def append_question(run_dir: str, q: str) -> dict:
    """M3-ASK: the one write the window is allowed. Serialized; id is
    q%04d continuing the file's own numbering (window restarts never
    reuse an id); fsync before the caller hears the id."""
    with _ASK_LOCK:
        existing = read_ask(run_dir)["questions"]
        top = 0
        for rec in existing:
            try:
                top = max(top, int(str(rec["id"]).lstrip("q")))
            except ValueError:
                continue
        rec = {"id": "q%04d" % (top + 1), "q": q, "ts": time.time()}
        p = Path(run_dir) / "questions.jsonl"
        created = not p.exists()
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if created:
            try:  # the dir entry itself is new: fsync the directory (POSIX)
                dfd = os.open(str(p.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
        return rec
def read_journal_tail(run_dir: str, name: str, n: int = TAIL_N) -> list:
    """Last n records of the run journal (read-only, seeks from the END)."""
    p = Path(run_dir) / name
    try:
        size = p.stat().st_size
    except OSError:
        return []
    out = []
    try:
        with open(p, "rb") as f:
            f.seek(max(0, size - TAIL_BYTES))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    for line in tail.splitlines()[-n:]:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            out.append({"kind": "raw", "text": line[:160]})
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out[-n:]


def build_state(cfg: dict) -> dict:
    """Read everything the page needs. Never raises, never writes."""
    now = time.time()
    run_dir = cfg["run_dir"]
    try:
        hb, hb_err = HB.read_heartbeat(run_dir)
    except Exception:  # noqa: BLE001 -- the page must survive anything
        _note_tb("heartbeat")
        hb, hb_err = None, "reader-fault"
    age = (now - float(hb.get("t", 0.0))) if hb else None
    stale = (hb is None) or (age is None) or (age > 2.0 * cfg["hb_s"])
    contract_bad = HB.check_contract(hb) if hb else ["no-heartbeat"]
    try:
        journal = read_journal_tail(run_dir, cfg["journal"])
    except Exception:  # noqa: BLE001
        _note_tb("journal")
        journal = []
    try:
        ask = read_ask(run_dir)
    except Exception:  # noqa: BLE001
        _note_tb("ask")
        ask = {"questions": [], "answers": {}}
    ckpt_p = Path(run_dir) / cfg["ckpt"]
    try:
        st = ckpt_p.stat()
        ckpt = {"present": True, "bytes": st.st_size, "mtime": st.st_mtime,
                "age_s": round(now - st.st_mtime, 1)}
    except OSError:
        ckpt = {"present": False, "bytes": 0, "mtime": 0.0, "age_s": None}
    with _TB_LOCK:
        tb = dict(TRACEBACKS)
    return {"now": now, "box": cfg["box"], "name": cfg["name"],
            "run_dir": run_dir, "hb_s": cfg["hb_s"],
            "heartbeat": hb, "heartbeat_error": hb_err,
            "heartbeat_age_s": age, "stale": stale,
            "contract_bad": contract_bad, "journal_tail": journal,
            "ask": ask,
            "ckpt": ckpt, "window_tracebacks": tb}


# ====================================================================== page
def _e(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def _render_ask(st: dict) -> str:
    """M3-ASK: the question box + the questions with their statuses/answers."""
    ask = st.get("ask") or {"questions": [], "answers": {}}
    answers = ask["answers"]
    items = []
    for rec in reversed(ask["questions"][-50:]):      # newest first
        qid = str(rec.get("id"))
        ans = answers.get(qid) or {}
        status = ASK_STATUS_HE.get(ans.get("status"), "ממתין")
        ts = rec.get("ts")
        when = time.strftime("%H:%M:%S", time.localtime(ts)) if ts else ""
        body = ""
        if ans.get("answer"):
            body += '<div class="ans">%s</div>' % _e(ans["answer"])
        vclaims = ans.get("verified_claims") or []
        if vclaims:
            body += '<div class="vc">טענות מאומתות:<ul>%s</ul></div>' % "".join(
                "<li>%s</li>" % _e(c) for c in vclaims)
        sources = ans.get("sources") or []
        if sources:
            links = "".join(
                '<li><a href="%s" target="_blank" rel="noreferrer">%s</a></li>'
                % (_e(s.get("url")), _e(s.get("title") or s.get("url")))
                for s in sources if s.get("url"))
            body += '<div class="src">מקורות:<ul>%s</ul></div>' % links
        items.append(
            '<div class="q"><div class="qhead"><span class="qid">%s</span> '
            '<span class="qtext">%s</span> <span class="status s-%s">%s</span> '
            '<small>%s</small></div>%s</div>'
            % (_e(qid), _e(rec.get("q")), _e(ans.get("status") or "wait"),
               _e(status), _e(when), body))
    if not items:
        items.append('<div class="q"><small>— עוד לא נשאלה שאלה —</small></div>')
    return """
<h2>שאל את מיקו / ASK MIKO</h2>
<div class="ask">
<form method="post" action="/ask" accept-charset="utf-8">
<input type="text" name="q" maxlength="2000" required
       placeholder="כתוב שאלה כאן..." class="qinput">
<button type="submit" class="qbtn">שאל את מיקו</button>
</form>
<div class="shabbat-note">בשבת מיקו עונה אבל לא לומד</div>
%s
</div>""" % "\n".join(items)


def _row(k: str, v, hbkey: str = "") -> str:
    tag = (' <span class="k">[%s]</span>' % _e(hbkey)) if hbkey else ""
    return '<tr><td class="c">%s</td><td class="n">%s</td><td>%s</td></tr>' % (_e(k), _e(v), tag)


def render_page(st: dict) -> str:
    hb = st["heartbeat"] or {}
    stale = st["stale"]
    banner = ('<div class="banner bad">STALE / אין פעימה חיה — %s</div>'
              % _e(st["heartbeat_error"] or ("age %.0fs" % (st["heartbeat_age_s"] or -1)))) \
        if stale else \
        '<div class="banner ok">LIVE / חי — heartbeat age %.1fs</div>' % (st["heartbeat_age_s"] or 0.0)
    organ = hb.get("organ_trust")
    organ_rows = ""
    if isinstance(organ, dict):
        for k in sorted(organ):
            organ_rows += _row("trust " + str(k), organ[k], "organ_trust")
    elif hb.get("organ") is not None:
        organ_rows += _row("organ (last asked)", hb.get("organ"), "organ")
    jrows = ""
    for rec in st["journal_tail"]:
        kind = rec.get("kind", "?")
        short = {k: rec[k] for k in ("url", "title", "count", "reward", "reason", "depth", "pages_read")
                 if k in rec}
        jrows += '<tr><td class="c">%s</td><td>%s</td></tr>' % (_e(kind), _e(json.dumps(short, ensure_ascii=False)[:180]))
    if not jrows:
        jrows = '<tr><td colspan="2">— journal empty —</td></tr>'
    return """<!DOCTYPE html>
<html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="%(refresh)d">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(name)s — window</title>
<style>
body{font-family:sans-serif;background:#fff;color:#111;margin:1em;max-width:70em}
h1{font-size:1.3em;margin:0 0 .2em}h2{font-size:1.05em;margin:1.2em 0 .3em;border-bottom:1px solid #999}
table{border-collapse:collapse;width:100%%}td,th{border:1px solid #bbb;padding:.15em .4em;vertical-align:top}
td.c{white-space:nowrap}td.n{font-family:monospace;font-size:1.05em}span.k{color:#666;font-size:.8em}
.banner{padding:.4em .6em;margin:.5em 0;font-weight:bold;border:2px solid}
.banner.ok{background:#e6f4e6;border-color:#2a7a2a}.banner.bad{background:#fbe3e3;border-color:#a00}
.ask{background:#fff;border:3px solid #1155ff;border-radius:.4em;padding:.7em .9em}
.qinput{width:80%%;font-size:1.25em;padding:.3em;border:2px solid #1155ff;border-radius:.25em}
.qbtn{font-size:1.25em;font-weight:bold;color:#fff;background:#1155ff;border:0;border-radius:.25em;padding:.35em 1em;cursor:pointer}
.shabbat-note{margin:.4em 0 .6em;font-weight:bold;color:#7a4a00}
.q{border-top:1px solid #ccd;padding:.4em 0}
.qhead{margin-bottom:.2em}.qid{color:#667;font-family:monospace}.qtext{font-weight:bold}
.status{border-radius:.3em;padding:.05em .5em;font-weight:bold}
.s-wait{background:#eee;color:#555}.s-searching{background:#fff2b0;color:#7a5a00}
.s-done{background:#dff0d8;color:#265a00}.s-error{background:#fbe3e3;color:#a00}
.ans{white-space:pre-wrap;margin:.3em 0}.vc,.src{font-size:.92em}.vc ul,.src ul{margin:.2em 0}
pre{white-space:pre-wrap;font-size:.85em}.ltr{direction:ltr;text-align:left}
small{color:#444}
</style></head><body>
<h1>%(name)s <small>box %(box)s · run <span class="ltr">%(run)s</span></small></h1>
%(banner)s
%(ask)s
<h2>צעד / STEP</h2>
<table>
%(step)s
</table>
<h2>תגמול / REWARDS</h2>
<table>
%(rewards)s
</table>
<h2>איברים / ORGANS</h2>
<table>
%(organs)s
</table>
<h2>יומן / JOURNAL (last %(jn)d)</h2>
<table>
%(journal)s
</table>
<h2>תפעול / OPS</h2>
<table>
%(ops)s
</table>
<p><small class="ltr">config %(cfg)s · hb_s %(hbs)s · refresh %(refresh)ds · endpoints: /api/state.json /healthz</small></p>
</body></html>""" % {
        "refresh": REFRESH_S, "name": _e(st["name"]), "box": _e(st["box"]),
        "run": _e(st["run_dir"]), "banner": banner, "jn": len(st["journal_tail"]),
        "ask": _render_ask(st),
        "cfg": _e(CONFIG.get("_path", "?")), "hbs": _e(st["hb_s"]),
        "step": (_row("step / צעד", hb.get("step"), "step")
                 + _row("mode / מצב", hb.get("mode"), "mode")
                 + _row("steps/s", hb.get("steps_per_s"), "steps_per_s")
                 + _row("heartbeat age (s)", ("%.1f" % st["heartbeat_age_s"]) if st["heartbeat_age_s"] is not None else "—")
                 + _row("contract", "OK" if not st["contract_bad"] else "BAD: " + ",".join(st["contract_bad"]))),
        "rewards": (_row("reward (last)", hb.get("reward_last"), "reward_last")
                    + _row("reward (EMA)", hb.get("reward_ema"), "reward_ema")
                    + _row("claims passed P1–P4", hb.get("claims_passed"), "claims_passed")
                    + _row("claims rejected", hb.get("claims_rejected"), "claims_rejected")
                    + _row("new domains", hb.get("domains_new"), "domains_new")
                    + _row("primary sources", hb.get("primary_sources"), "primary_sources")
                    + _row("open dissent (P4)", hb.get("dissent_open"), "dissent_open")),
        "organs": (organ_rows or '<tr><td colspan="3">— no organ data —</td></tr>'),
        "journal": jrows,
        "ops": (_row("ckpt present", st["ckpt"]["present"])
                + _row("ckpt bytes", st["ckpt"]["bytes"])
                + _row("ckpt age (s)", st["ckpt"]["age_s"])
                + _row("ckpt #", hb.get("ckpt_n"), "ckpt_n")
                + _row("adapter", hb.get("adapter_version"), "adapter_version")
                + _row("restarts", hb.get("restarts"), "restarts")
                + _row("pid", hb.get("pid"), "pid")
                + _row("growth events", hb.get("growth_events"), "growth_events")
                + _row("device", hb.get("device"), "device")
                + _row("note", hb.get("note"), "note")
                + _row("window tracebacks", st["window_tracebacks"]["n"])),
    }


# ====================================================================== server
CONFIG: dict = {}


class Handler(BaseHTTPRequestHandler):
    server_version = "MikoWindow/1.0"

    def log_message(self, fmt, *args):  # quiet: one line per fault only
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (stdlib name)
        try:
            path = urlparse(self.path).path
            if path == "/healthz":
                st = build_state(CONFIG)
                ok = not st["stale"] and not st["contract_bad"]
                body = json.dumps({"ok": ok, "stale": st["stale"],
                                   "step": (st["heartbeat"] or {}).get("step"),
                                   "age_s": st["heartbeat_age_s"]}).encode()
                self._send(200 if ok else 503, body, "application/json")
            elif path == "/api/state.json":
                st = build_state(CONFIG)
                self._send(200, json.dumps(st, ensure_ascii=False, default=str).encode("utf-8"),
                           "application/json; charset=utf-8")
            elif path == "/":
                st = build_state(CONFIG)
                self._send(200, render_page(st).encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")
        except BrokenPipeError:
            pass
        except Exception:  # noqa: BLE001 -- the window never dies on a bad request
            _note_tb("GET %s" % self.path)
            try:
                self._send(500, b"window fault (see stderr)", "text/plain")
            except OSError:
                pass

    def do_POST(self):  # noqa: N802 (stdlib name)
        try:
            path = urlparse(self.path).path
            if path != "/ask":
                self._send(404, b"not found", "text/plain")
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            if n <= 0:
                self._send(400, b'{"ok":false,"error":"empty body"}',
                           "application/json")
                return
            if n > MAX_POST_BYTES:
                self._send(413, b'{"ok":false,"error":"body too large"}',
                           "application/json")
                return
            raw = self.rfile.read(n)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip()
            if ctype == "application/json":
                try:
                    q = str(json.loads(raw.decode("utf-8", "replace")).get("q", ""))
                except (ValueError, AttributeError):
                    q = ""
            else:
                q = (parse_qs(raw.decode("utf-8", "replace")).get("q") or [""])[0]
            q = q.strip()
            if not q:
                self._send(400, json.dumps(
                    {"ok": False, "error": "שאלה ריקה / empty question"},
                    ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8")
                return
            if len(q) > MAX_Q_CHARS:
                self._send(400, json.dumps(
                    {"ok": False,
                     "error": "שאלה ארוכה מדי / question too long (> %d chars)"
                              % MAX_Q_CHARS},
                    ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8")
                return
            rec = append_question(CONFIG["run_dir"], q)
            if ctype == "application/json":
                self._send(200, json.dumps({"ok": True, "id": rec["id"]},
                                           ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
            else:
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
        except BrokenPipeError:
            pass
        except Exception:  # noqa: BLE001
            _note_tb("POST %s" % self.path)
            try:
                self._send(500, b"window fault (see stderr)", "text/plain")
            except OSError:
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MIKO v2 observation window (reads run dir; writes only questions.jsonl via POST /ask)")
    ap.add_argument("--config", required=True, help="live_run.json path")
    ap.add_argument("--bind", default=None, help="bind address (default: config bind or 127.0.0.1)")
    ap.add_argument("--port", type=int, default=None, help="port (default: config port)")
    a = ap.parse_args(argv)
    global CONFIG
    CONFIG = load_config(a.config)
    bind = a.bind or CONFIG.get("bind") or "127.0.0.1"
    port = int(a.port) if a.port else int(CONFIG["port"])
    srv = ThreadingHTTPServer((bind, port), Handler)
    sys.stderr.write("miko-window: %s box=%s run=%s -> http://%s:%d/\n"
                     % (CONFIG["name"], CONFIG["box"], CONFIG["run_dir"], bind, port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
