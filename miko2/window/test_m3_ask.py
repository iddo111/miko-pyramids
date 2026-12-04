#!/usr/bin/env python3
"""test_m3_ask.py -- lane M3-ASK unit tests (PC-runnable, stdlib only).

Run:  PYTHONIOENCODING=utf-8 python3 -m unittest test_m3_ask -v
      (from this directory; or pytest test_m3_ask.py)

Scars guarded HERE (M3's own; W1-W5 stay with M2's test file):
  A1 a posted question never lands -> POST /ask appends {id,q,ts} to
     questions.jsonl with fsync; ids continue the file's own numbering
  A2 junk input silently accepted -> empty / >2000-char question -> honest 400
  A3 the box lies about status -> page shows ממתין / מחפש / ענה from the REAL
     questions.jsonl + answers.jsonl, with answer, verified claims and
     clickable sources
  A4 the window grows a second writer -> GET paths still write nothing;
     POST writes ONLY questions.jsonl
  A5 the shabbat law is invisible -> the page says "בשבת מיקו עונה אבל לא לומד"
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import heartbeat as HB  # noqa: E402
import miko_window as MW  # noqa: E402
from test_m2_window import _mkcfg, _serve  # noqa: E402  (M2's real-wire harness)


def _post(cfg):
    """Like _serve's GET but a real POST with a real body over socketpair."""
    MW.CONFIG = cfg

    def post(path: str, body: bytes, ctype: str):
        import socket as _s
        a, b = _s.socketpair()
        a.settimeout(10)
        b.settimeout(10)

        def run():
            try:
                MW.Handler(a, ("127.0.0.1", 0), type("S", (), {"server_version": "t"})())
            finally:
                try:
                    a.close()
                except OSError:
                    pass

        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            head = ("POST %s HTTP/1.0\r\nHost: test\r\nContent-Type: %s\r\n"
                    "Content-Length: %d\r\n\r\n" % (path, ctype, len(body))).encode()
            b.sendall(head + body)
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
        head, _, rbody = raw.partition(b"\r\n\r\n")
        status = int(head.split(b"\r\n", 1)[0].split()[1])
        headers = head.decode("latin1")
        return status, headers, rbody

    return post


def _jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines() if l.strip()]


class TAskPost(unittest.TestCase):
    def test_form_post_appends_and_redirects(self):
        """A1: a form POST lands in questions.jsonl and 303s back to /."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(1, "shabbat-listen"))
            post = _post(_mkcfg(run))
            body = urllib.parse.urlencode({"q": "מי היו הישראלים מאחורי הניצחונות?"}).encode()
            status, headers, _ = post("/ask", body,
                                      "application/x-www-form-urlencoded")
            self.assertEqual(status, 303)
            self.assertIn("Location: /", headers)
            recs = _jsonl(run / "questions.jsonl")
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["q"], "מי היו הישראלים מאחורי הניצחונות?")
            self.assertEqual(recs[0]["id"], "q0001")
            self.assertIn("ts", recs[0])

    def test_json_post_and_id_continues_numbering(self):
        """A1: JSON POST returns the id; a window 'restart' never reuses ids."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(1, "awake"))
            post = _post(_mkcfg(run))
            s1, _, b1 = post("/ask", json.dumps({"q": "first"}).encode(),
                             "application/json")
            self.assertEqual(s1, 200)
            self.assertEqual(json.loads(b1)["id"], "q0001")
            post = _post(_mkcfg(run))          # fresh handler, same run dir
            s2, _, b2 = post("/ask", json.dumps({"q": "second"}).encode(),
                             "application/json")
            self.assertEqual(s2, 200)
            self.assertEqual(json.loads(b2)["id"], "q0002")
            self.assertEqual(len(_jsonl(run / "questions.jsonl")), 2)

    def test_empty_and_too_long_are_honest_400(self):
        """A2: empty, whitespace-only and >2000-char questions -> 400, no write."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(1, "awake"))
            post = _post(_mkcfg(run))
            for bad in ("", "   ", "x" * 2001):
                status, _, body = post("/ask", json.dumps({"q": bad}).encode(),
                                       "application/json")
                self.assertEqual(status, 400, bad[:20])
                self.assertFalse(json.loads(body)["ok"])
            status, _, _ = post("/ask", b"", "application/json")
            self.assertEqual(status, 400)
            self.assertEqual(_jsonl(run / "questions.jsonl"), [])

    def test_exactly_2000_chars_is_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(1, "awake"))
            post = _post(_mkcfg(run))
            status, _, body = post("/ask", json.dumps({"q": "ש" * 2000}).encode(),
                                   "application/json")
            self.assertEqual(status, 200)
            self.assertTrue(json.loads(body)["ok"])


class TAskPage(unittest.TestCase):
    def _run_with(self, run: Path, answers: list):
        HB.write_heartbeat(run, HB.beat(9, "shabbat-listen"))
        with open(run / "questions.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "q0001", "q": "שאלה ראשונה?", "ts": 1.0},
                               ensure_ascii=False) + "\n")
            f.write(json.dumps({"id": "q0002", "q": "שאלה שנייה?", "ts": 2.0},
                               ensure_ascii=False) + "\n")
            f.write(json.dumps({"id": "q0003", "q": "שאלה שלישית?", "ts": 3.0},
                               ensure_ascii=False) + "\n")
        if answers:
            with open(run / "answers.jsonl", "w", encoding="utf-8") as f:
                for rec in answers:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def test_statuses_answer_claims_sources_shabbat_note(self):
        """A3 + A5: ממתין/מחפש/ענה from the REAL files; answer, verified
        claims, clickable sources; the shabbat law is printed under the box."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            self._run_with(run, [
                {"id": "q0001", "status": "done", "answer": "התשובה האמיתית",
                 "verified_claims": ["טענה מאומתת אחת"],
                 "sources": [{"url": "https://he.wikipedia.org/wiki/X",
                              "title": "מקור א"}],
                 "started": 1.0, "finished": 2.0},
                {"id": "q0002", "status": "searching", "started": 3.0},
            ])
            get = _serve(_mkcfg(run))
            code, page = get("/")
            self.assertEqual(code, 200)
            html = page.decode("utf-8")
            self.assertIn("שאל את מיקו", html)                    # the button
            self.assertIn("בשבת מיקו עונה אבל לא לומד", html)     # A5
            self.assertIn("ענה", html)                            # q0001
            self.assertIn("מחפש", html)                           # q0002
            self.assertIn("ממתין", html)                          # q0003
            self.assertIn("התשובה האמיתית", html)
            self.assertIn("טענה מאומתת אחת", html)
            self.assertIn('href="https://he.wikipedia.org/wiki/X"', html)
            self.assertIn("מקור א", html)

    def test_empty_state_still_renders_the_box(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(1, "awake"))
            get = _serve(_mkcfg(run))
            code, page = get("/")
            self.assertEqual(code, 200)
            html = page.decode("utf-8")
            self.assertIn("שאל את מיקו", html)
            self.assertIn("עוד לא נשאלה שאלה", html)

    def test_gets_still_write_nothing_post_writes_only_questions(self):
        """A4: GETs leave the run dir byte-identical; POST adds exactly
        questions.jsonl and nothing else."""
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            HB.write_heartbeat(run, HB.beat(3, "awake"))
            before = {p.name for p in run.iterdir()}
            get = _serve(_mkcfg(run))
            get("/")
            get("/api/state.json")
            get("/healthz")
            self.assertEqual({p.name for p in run.iterdir()}, before)
            post = _post(_mkcfg(run))
            post("/ask", urllib.parse.urlencode({"q": "האם?"}).encode(),
                 "application/x-www-form-urlencoded")
            self.assertEqual({p.name for p in run.iterdir()},
                             before | {"questions.jsonl"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
