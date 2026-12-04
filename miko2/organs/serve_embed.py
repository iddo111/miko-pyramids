#!/usr/bin/env python3
# לזכרה של עלמה ז"ל
"""MIKO v2 matching organ: neodictabert-bilingual-embed as an HTTP server.

Lane K4. Runs on eran3 (never the PC), under nice 19. Stdlib HTTP only,
transformers+torch for the model. Hebrew<->English similarity -> sparks.

Endpoints:
  GET  /health                      -> {"ok": true, "model": ..., "dim": ...}
  POST /embed    {"texts": [...]}   -> {"vectors": [[...], ...]}  (L2-normalized)
  POST /similarity {"a": "...", "b": "..."} -> {"cosine": float}

Usage: python serve_embed.py --model /home/eran3/models/miko-organs/neodictabert-bilingual-embed --port 8731
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = None
TOK = None
DIM = 0
MAX_LEN = 256


def _load(path: str) -> None:
    global MODEL, TOK, DIM
    TOK = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    MODEL = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float32)
    MODEL.eval()
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))
    with torch.no_grad():
        DIM = int(_embed(["probe"])[0].shape[0])


def _mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (last_hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


@torch.no_grad()
def _embed(texts: list[str]) -> list[torch.Tensor]:
    enc = TOK(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    out = MODEL(**enc)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    vec = _mean_pool(hidden, enc["attention_mask"])
    vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
    return list(vec.float().cpu())


class Handler(BaseHTTPRequestHandler):
    server_version = "miko2-embed/1.0"

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 1_000_000:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def log_message(self, fmt, *args):  # quiet; the journal belongs to the brain
        pass

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "dim": DIM, "organ": "matching"})
        else:
            self._send(404, {"error": "no such door"})

    def do_POST(self):
        try:
            data = self._body()
        except Exception as e:
            return self._send(400, {"error": f"bad json: {e}"})
        if self.path == "/embed":
            texts = data.get("texts") or []
            if not texts or not all(isinstance(t, str) for t in texts):
                return self._send(400, {"error": "texts must be a non-empty string list"})
            vecs = _embed(texts[:64])
            self._send(200, {"vectors": [v.tolist() for v in vecs]})
        elif self.path == "/similarity":
            a, b = data.get("a"), data.get("b")
            if not isinstance(a, str) or not isinstance(b, str):
                return self._send(400, {"error": "need string fields a and b"})
            va, vb = _embed([a, b])
            self._send(200, {"cosine": float(torch.dot(va, vb))})
        else:
            self._send(404, {"error": "no such door"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)  # claim in RAMCHAT first
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    _load(args.model)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"miko2 embed organ on :{args.port} dim={DIM}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
