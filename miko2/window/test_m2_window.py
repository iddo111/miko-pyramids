#!/usr/bin/env python3
"""test_m2_window.py -- lane M2 unit + scar tests (PC-runnable, stdlib only).

Run:  PYTHONIOENCODING=utf-8 python3 -m unittest test_m2_window -v
      (from this directory; or pytest test_m2_window.py)

Scars guarded HERE (M2's own; torch/ckpt-door scars belong to M1/K1):
  W1 torn heartbeat read under write churn -> atomic tmp+rename, every read parses
  W2 silent stale brain -> window shows STALE, /healthz 503 (never a dead "ok")
  W3 window writes to the run dir -> snapshot before/after, must be identical
  W4 window imports the brain -> alma_lang/miko_brain/torch must stay unimported
  W5 stop -> start loses the step -> prover: 2 SIGTERMs, step monotonic, ckpt==beat
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import heartbeat as HB  # noqa: E402
import miko_window as MW  # noqa: E402


def _mkcfg(run: Path, **kw) -> dict:
    cfg = {"run_dir": str(run), "box": "pc-test", "port": 8870, "hb_s": 30.0,
           "name": "test", "journal": "journal.jsonl", "ckpt": "state.ckpt",
           "_path": str(run / "live_run.json")}
    cfg.update(kw)
    return cfg


class TContract(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            hb = HB.beat(41, "awake", reward_last=1.5, reward_ema=1.2,
                         claims_passed=9, claims_rejected=2)
            self.assertEqual(HB.check_contract(hb), [])
            HB.write_heartbeat(d, hb)
            back, err = HB.read_heartbeat(d)
            self.assertIsNone(err)
            self.assertEqual(back["step"], 41)
            self.assertEqual(back["mode"], "awake")

    def test_rejects_bad_mode(self):
        with tempfile.TemporaryDirectory() as d:
            hb = HB.beat(1, "awake")
            hb["mode"] = "dreaming"
            with self.assertRaises(ValueError):
                HB.write_heartbeat(d, hb)

    def test_rejects_missing_key(self):
        with tempfile.TemporaryDirectory() as d:
            hb = HB.beat(1, "awake")
            del hb["step"]
            with self.assertRaises(ValueError):
                HB.write_heartbeat(d, hb)

    def test_missing_is_data_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            hb, err = HB.read_heartbeat(d)
            self.assertIsNone(hb)
            self.assertEqual(err, "missing")

    def test_corrupt_is_data_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "heartbeat.json").write_text("{nope", encoding="utf-8")
            hb, err = HB.read_heartbeat(d)
            self.assertIsNone(hb)
            self.assertTrue(err.startswith("corrupt"))


class TAtomic(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Windows: open readers block os.replace (POSIX rename semantics)")
    def test_no_torn_reads_under_churn(self):
        """W1: 400 atomic beats while a reader hammers; every read parses."""
        with tempfile.TemporaryDirectory() as d:
            errs, reads = [], [0]
            stop = {"n": False}

            def reader():
                while not stop["n"]:
                    hb, err = HB.read_heartbeat(d)
                    reads[0] += 1
                    if err is not None and err != "missing":
                        errs.append(err)
                    elif hb is not None and "step" not in hb:
                        errs.append("no-step")

            t = threading.Thread(target=reader)
            t.start()
            try:
                for i in range(1, 401):
                    HB.write_heartbeat(d, HB.beat(i, "awake"))
            finally:
                stop["n"] = True
                t.join()
            self.assertEqual(errs, [])
            self.assertGreater(reads[0], 100)
            hb, _ = HB.read_heartbeat(d)
            self.assertEqual(hb["step"], 400)


class TConfig(unittest.TestCase):
    def test_refuses_missing_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "live_run.json"
            p.write_text(json.dumps({"box": "x"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                MW.load_config(p)

    def test_ok(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "live_run.json"
            p.write_text(json.dumps({"run_dir": d, "box": "pc", "port": 8870, "hb_s": 5}), encoding="utf-8")
            cfg = MW.load_config(p)
            self.assertEqual(cfg["port"], 8870)
            self.assertEqual(cfg["hb_s"], 5.0)


class _DummySrv:
    server_version = "test"


def _serve(cfg):
    """Point the REAL handler at cfg. Returns a GET function driving the real
    BaseHTTPRequestHandler over a socketpair with real HTTP/1.0 wire bytes
    (loopback TCP is filtered in this sandbox; the TCP bind path is proven
    on eran3 by prove_m2_eran3.sh with curl)."""
    MW.CONFIG = cfg

    def get(path: str):
        import socket as _s
        a, b = _s.socketpair()
        a.settimeout(10)
        b.settimeout(10)

        def run():
            try:
                MW.Handler(a, ("127.0.0.1", 0), _DummySrv())
            finally:
                try:
                    a.close()
                except OSError:
                    pass

        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            b.sendall(("GET %s HTTP/1.0\r\nHost: test\r\n\r\n" % path).encode())
            raw = b""
            while True:
                try:
                    chunk = b.recv(65536)
                except TimeoutError:
                    break
                if not chunk:
                    break
                raw += chunk
        finally:
            b.close()
        t.join(timeout=10)
        head, _, body = raw.partition(b"\r\n\r\n")
        status = int(head.split(b"\r\n", 1)[0].split()[1])
        return status, body

    return get


def _get(url):
    raise AssertionError("use _serve(cfg) GET closure instead of TCP")


class _Ctx:
    """Lets existing tests keep their srv/base shape: `with _serving(cfg) as get:`."""
    def __init__(self, cfg):
        self.get = _serve(cfg)

    def __enter__(self):
        return self.get

    def __exit__(self, *a):
        return False


def _serving(cfg):
    return _Ctx(cfg)


def _snapshot(run: Path):
    out = {}
    for p in sorted(run.iterdir()):
        st = p.stat()
        out[p.name] = (st.st_size, st.st_mtime_ns)
    return out


class TWindow(unittest.TestCase):
    def test_serves_live_values(self):
        """Page + API show the REAL step/mode/rewards just written."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(1234, "rest", steps_per_s=9.5,
                                             reward_last=2.25, reward_ema=1.75,
                                             claims_passed=10, claims_rejected=1,
                                             domains_new=4, dissent_open=2))
            (run / "journal.jsonl").write_text(
                json.dumps({"kind": "claims", "count": 3, "url": "http://x/"}) + "\n", encoding="utf-8")
            get = _serve(_mkcfg(run))
            code, body = get("/api/state.json")
            self.assertEqual(code, 200)
            st = json.loads(body)
            self.assertEqual(st["heartbeat"]["step"], 1234)
            self.assertEqual(st["heartbeat"]["mode"], "rest")
            self.assertEqual(st["heartbeat"]["reward_last"], 2.25)
            self.assertFalse(st["stale"])
            code, page = get("/")
            self.assertEqual(code, 200)
            html = page.decode("utf-8")
            self.assertIn("1234", html)
            self.assertIn("rest", html)
            self.assertIn("2.25", html)
            self.assertIn("LIVE", html)
            code, hz = get("/healthz")
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(hz)["ok"])

    def test_stale_brain_is_shown_not_hidden(self):
        """W2: old heartbeat -> STALE banner + /healthz 503."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            hb = HB.beat(7, "awake")
            hb["t"] -= 3600.0
            HB.write_heartbeat(run, hb)
            get = _serve(_mkcfg(run, hb_s=30.0))
            st = MW.build_state(MW.CONFIG)
            self.assertTrue(st["stale"])
            code, page = get("/")
            self.assertEqual(code, 200)
            self.assertIn("STALE", page.decode("utf-8"))
            code, _ = get("/healthz")
            self.assertEqual(code, 503)

    def test_missing_heartbeat_survives(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            get = _serve(_mkcfg(run))
            code, page = get("/")
            self.assertEqual(code, 200)
            self.assertIn("STALE", page.decode("utf-8"))

    def test_writes_nothing(self):
        """W3: requests leave the run dir byte-identical."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(3, "awake"))
            (run / "journal.jsonl").write_text('{"kind":"start"}\n', encoding="utf-8")
            before = _snapshot(run)
            get = _serve(_mkcfg(run))
            get("/")
            get("/api/state.json")
            get("/healthz")
            code, _ = get("/nope")
            self.assertEqual(code, 404)
            self.assertEqual(_snapshot(run), before)

    def test_imports_no_brain(self):
        """W4: window + heartbeat pull in no brain/torch modules."""
        code = ("import sys, json; sys.path.insert(0, %r); "
                "import miko_window, heartbeat; "
                "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
                "('alma_lang', 'miko_brain', 'torch', 'numpy')); "
                "print(json.dumps(bad))" % str(HERE))
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, timeout=60, env=env)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        self.assertEqual(json.loads(out.stdout.strip()), [])


class TResume(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "Windows: terminate() is TerminateProcess, no SIGTERM handler")
    def test_two_restarts_keep_the_step(self):
        """W5: stop -> start x2 via SIGTERM; step monotonic, ckpt == beat."""
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            finals = []
            for i in range(3):
                p = subprocess.Popen(
                    [sys.executable, str(HERE / "prove_resume.py"), "--run", d,
                     "--hb-every", "5", "--ckpt-every", "7", "--step-ms", "1"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    bufsize=1, env=env)
                # wait for the up line (slow mounts need it) BEFORE signalling,
                # else SIGTERM lands before the handler is installed
                first = p.stdout.readline()
                if not first:
                    out = p.communicate(timeout=30)[0]
                    self.fail("prover died at startup rc=%s out=%r" % (p.returncode, out[-800:]))
                time.sleep(0.6)
                p.terminate()
                rest = p.communicate(timeout=30)[0]
                out = first + rest
                self.assertEqual(p.returncode, 0, out[-800:])
                if i == 0:
                    self.assertIn("STARTED fresh", out)
                else:
                    self.assertIn("RESUMED step=", out)
                finals.append(out)
            ck = json.loads((Path(d) / "state.ckpt").read_text(encoding="utf-8"))
            hb, err = HB.read_heartbeat(d)
            self.assertIsNone(err)
            self.assertEqual(ck["restarts"], 2)
            self.assertEqual(hb["step"], ck["step"])
            self.assertGreater(ck["step"], 50)
            self.assertIn("FINAL step=%d" % ck["step"], finals[-1])


if __name__ == "__main__":
    import urllib.error  # noqa: E402  (kept local: stdlib only either way)
    unittest.main(verbosity=2)

