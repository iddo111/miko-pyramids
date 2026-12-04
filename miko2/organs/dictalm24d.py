#!/usr/bin/env python3
# לזכרה של עלמה ז"ל
"""MIKO v2 deep Hebrew organ — DictaLM-3.0-24B-Thinking Q4_K_M, ON DEMAND.

Lane K4, spec section 8. Runs on eran3 only, nice 19, port 8730 (claimed in
RAMCHAT 2026-09-25). The 24B is NOT resident:

  - it loads only after free -g shows >= 35 GB available (else an honest 503
    naming the current number),
  - every load is announced (RAMCHAT hook + local events.jsonl) with free -g,
  - it unloads after 10 minutes idle (MIKO_24D_IDLE_S, default 600).

The daemon itself is tiny and holds the port even while the model is down, so
callers always get an honest answer: 503 {"loaded": false, "avail_gb": N}
instead of a connection refused.

Doors (JSON):
  GET  /health                {loaded, avail_gb, idle_s, loads, unloads}
  POST /load                  force a load attempt (same RAM gate applies)
  POST /unload                unload now
  POST /v1/chat/completions   OpenAI-compatible, proxied to the child
  POST /completion            raw llama.cpp completion, proxied

RAMCHAT posting: eran3 cannot reach the Windows RAMCHAT shared memory, so the
manager appends every load/unload (with free -g) to events.jsonl AND, when
MIKO_RAMCHAT_POST_CMD is set, runs that command with the message on stdin.
The runner that starts this daemon is responsible for the live post; the
events file is the durable truth.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LLAMA_BIN = os.path.expanduser("~/llama.cpp/build/bin/llama-server")
GGUF = os.environ.get("MIKO_24D_GGUF", os.path.expanduser(
    "~/models/miko-organs/DictaLM-3.0-24B-Thinking-GGUF/DictaLM-3.0-24B-Thinking-Q4_K_M.gguf"))

NEED_AVAIL_GB = 35
IDLE_S = float(os.environ.get("MIKO_24D_IDLE_S", "600"))  # spec: 10 min idle

LOCK = threading.Lock()
CHILD = None            # llama-server subprocess
CHILD_PORT = None
LAST_USE = 0.0          # epoch of last request (0 = never used this load)
LOADING = False
STATS = {"loads": 0, "unloads": 0, "refusals": 0}
EVENTS = None           # events.jsonl path


def _log(msg: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _avail_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def _free_g() -> str:
    try:
        return subprocess.run(["free", "-g"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception as e:
        return "free -g unavailable: %s" % e


def _event(kind: str, **fields) -> None:
    rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
           "avail_gb": round(_avail_gb(), 1)}
    rec.update(fields)
    line = json.dumps(rec, ensure_ascii=False)
    if EVENTS is not None:
        with open(EVENTS, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    cmd = os.environ.get("MIKO_RAMCHAT_POST_CMD")
    if cmd:
        msg = "miko2 24B organ %s avail=%.0fGB %s" % (
            kind, rec["avail_gb"], fields.get("note", ""))
        try:
            subprocess.run(cmd, input=msg, shell=True, timeout=30)
        except Exception as e:
            _log("ramchat hook failed: %s" % e)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def load() -> tuple[bool, str]:
    global CHILD, CHILD_PORT, LAST_USE, LOADING
    with LOCK:
        if CHILD is not None and CHILD.poll() is None:
            return True, "already loaded"
        if LOADING:
            return False, "load already in progress"
        avail = _avail_gb()
        if avail < NEED_AVAIL_GB:
            STATS["refusals"] += 1
            _event("load-refused", note="only %.0f GB available, law says >= %d"
                   % (avail, NEED_AVAIL_GB))
            return False, "REFUSED: %.0f GB available, need >= %d" % (avail, NEED_AVAIL_GB)
        LOADING = True
    try:
        _event("load-start", note=_free_g().replace("\n", " | "))
        CHILD_PORT = _free_port()
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = str(Path(LLAMA_BIN).parent) + ":" + env.get("LD_LIBRARY_PATH", "")
        CHILD = subprocess.Popen(
            ["nice", "-n", "19", LLAMA_BIN,
             "--model", GGUF,
             "--host", "127.0.0.1", "--port", str(CHILD_PORT),
             "-ngl", "99", "--ctx-size", "8192", "--flash-attn", "auto", "--jinja"],
            stdout=open(os.devnull, "w"), stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while time.time() - t0 < 600:
            if CHILD.poll() is not None:
                _event("load-failed", note="llama-server exited rc=%s" % CHILD.returncode)
                return False, "llama-server exited rc=%s" % CHILD.returncode
            try:
                with urllib.request.urlopen(
                        "http://127.0.0.1:%d/health" % CHILD_PORT, timeout=5) as r:
                    if r.status == 200:
                        LAST_USE = time.time()
                        STATS["loads"] += 1
                        _event("loaded", note="up in %.0fs on child :%d"
                               % (time.time() - t0, CHILD_PORT))
                        return True, "loaded"
            except Exception:
                pass
            time.sleep(3)
        _event("load-failed", note="health timeout after 600s")
        unload()
        return False, "health timeout"
    finally:
        LOADING = False


def unload() -> bool:
    global CHILD
    with LOCK:
        if CHILD is None or CHILD.poll() is not None:
            CHILD = None
            return False
        CHILD.terminate()
        try:
            CHILD.wait(timeout=60)
        except subprocess.TimeoutExpired:
            CHILD.kill()
        CHILD = None
        STATS["unloads"] += 1
        _event("unloaded", note="SIGTERM to llama-server")
        _log("24B unloaded")
        return True


def _idle_watchdog() -> None:
    while True:
        time.sleep(15)
        with LOCK:
            loaded = CHILD is not None and CHILD.poll() is None
            idle = time.time() - LAST_USE if LAST_USE else 0.0
        if loaded and LAST_USE and idle > IDLE_S:
            _log("idle %.0fs > %.0fs - unloading" % (idle, IDLE_S))
            _event("idle-unload", note="%.0f s idle" % idle)
            unload()


def _proxy(path: str, payload: dict, timeout: float = 600.0):
    global LAST_USE
    ok, note = load()
    if not ok:
        STATS["refusals"] += 1
        return 503, {"error": note, "loaded": False,
                     "avail_gb": round(_avail_gb(), 1)}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (CHILD_PORT, path), data=data, method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
        LAST_USE = time.time()
        return r.status, resp
    except Exception as e:
        return 502, {"error": "child error: %s" % str(e)[:200]}


class Handler(BaseHTTPRequestHandler):
    server_version = "miko2-dictalm24d/1.0"
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 8_000_000:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        global LAST_USE
        if self.path == "/health":
            with LOCK:
                loaded = CHILD is not None and CHILD.poll() is None
            self._send(200, {"loaded": loaded, "loading": LOADING,
                             "avail_gb": round(_avail_gb(), 1),
                             "need_avail_gb": NEED_AVAIL_GB,
                             "idle_s": round(time.time() - LAST_USE, 1) if LAST_USE else None,
                             "idle_limit_s": IDLE_S, **STATS})
        else:
            self._send(404, {"error": "no such door"})

    def do_POST(self):
        global LAST_USE
        try:
            data = self._body()
        except Exception as e:
            return self._send(400, {"error": "bad json: %s" % e})
        try:
            if self.path == "/load":
                ok, note = load()
                return self._send(200 if ok else 503,
                                  {"loaded": ok, "note": note,
                                   "avail_gb": round(_avail_gb(), 1)})
            if self.path == "/unload":
                return self._send(200, {"unloaded": unload()})
            if self.path == "/v1/chat/completions":
                data = dict(data)
                data["model"] = "dictalm-24b"
                code, resp = _proxy("/v1/chat/completions", data)
                return self._send(code, resp)
            if self.path == "/completion":
                code, resp = _proxy("/completion", data)
                return self._send(code, resp)
            return self._send(404, {"error": "no such door"})
        except Exception as e:
            return self._send(500, {"error": "%s: %s" % (type(e).__name__, str(e)[:300])})


def _sigterm(_sig, _frm):
    unload()
    os._exit(0)


def main() -> None:
    global EVENTS, IDLE_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8730)  # claimed in RAMCHAT 2026-09-25
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--events", default=os.path.expanduser("~/miko/v2/runs/organ24-events.jsonl"))
    ap.add_argument("--idle-s", type=float, default=IDLE_S)
    args = ap.parse_args()
    IDLE_S = args.idle_s

    if hasattr(os, "nice"):
        os.nice(19)  # hard rule 7, always
    signal.signal(signal.SIGTERM, _sigterm)
    EVENTS = args.events
    Path(EVENTS).parent.mkdir(parents=True, exist_ok=True)

    threading.Thread(target=_idle_watchdog, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    _log("miko2 24B on-demand manager on :%d (idle unload %.0fs, need >= %d GB avail)"
         % (args.port, IDLE_S, NEED_AVAIL_GB))
    srv.serve_forever()


if __name__ == "__main__":
    main()
