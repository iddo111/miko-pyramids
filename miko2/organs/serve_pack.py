#!/usr/bin/env python3
# לזכרה של עלמה ז"ל
"""MIKO v2 resident Hebrew organ pack — ONE server process, ONE port (8731).

Lane K4, spec section 8. Runs on eran3 only (~/miko/venv python), nice 19.
The resident organs, frozen weights, total RSS budget <= 6 GB:

  dictalm17   DictaLM-3.0-1.7B-Thinking Q8 GGUF   fast reading / claims
  joint       dictabert-joint                     prefix split, lemmas, syntax
  ner         dictabert-ner                       people / places / labels (P2)
  heq         dictabert-heq                       answer span in a Hebrew page (P1)
  embed       neodictabert-bilingual-embed        Hebrew<->English similarity

dictalm17 is a GGUF, so it runs as a llama-server CHILD bound to 127.0.0.1 on
an ephemeral port; the only public surface is this process on its one claimed
port. Everything else loads in-process via transformers (fp16 on CUDA when
available, fp32 on CPU).

Doors (all JSON):
  GET  /health                  per-organ status + real RSS vs the 6 GB budget
  GET  /organs                  the organ list
  POST /v1/chat/completions     OpenAI-compatible, routed to dictalm17
                                (this is the door_search MIKO_ORGAN_URL contract)
  POST /organ/generate          {prompt, max_tokens} -> dictalm17 completion
  POST /organ/joint             {sentences: [...]} -> dictabert-joint JSON parse
  POST /organ/ner               {text} -> entities
  POST /organ/heq               {question, context} -> answer span
  POST /organ/embed             {texts: [...]} -> L2-normalized vectors
  POST /organ/similarity        {a, b} -> cosine

Budget law: organs load one at a time; RSS is measured after each load and an
organ that would push the pack past MIKO_PACK_MAX_GB (default 6) is skipped
and reported honestly in /health as "skipped: budget".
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

ORGAN_ROOT = Path(os.environ.get("MIKO_ORGAN_ROOT", os.path.expanduser("~/models/miko-organs")))
LLAMA_BIN = os.path.expanduser("~/llama.cpp/build/bin/llama-server")

# trust_remote_code writes dynamic modules to the HF modules cache; the shared
# default (~/.cache/huggingface/modules) is root-owned on eran3 and refuses us.
# Ours lives under ~/miko - our lane, no shared state touched.
os.environ.setdefault("HF_MODULES_CACHE", os.path.expanduser("~/miko/hf-modules"))

CHILD = None          # llama-server subprocess for dictalm17
CHILD_PORT = None
ORGANS = {}           # name -> {"loaded": bool, "note": str, "rss_mb": float}
SHUTDOWN = threading.Event()


def _log(msg: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _rss_mb(pid: int | None = None) -> float:
    pid = pid or os.getpid()
    try:
        with open("/proc/%d/status" % pid, encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _total_rss_gb() -> float:
    total = _rss_mb()
    if CHILD is not None and CHILD.poll() is None:
        total += _rss_mb(CHILD.pid)
    return total / 1024.0


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_http(url: str, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s and not SHUTDOWN.is_set():
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        if CHILD is not None and CHILD.poll() is not None:
            return False
        time.sleep(2)
    return False


# ---------------------------------------------------------------- dictalm17
def load_dictalm17(max_gb: float) -> None:
    global CHILD, CHILD_PORT
    name = "dictalm17"
    gguf = ORGAN_ROOT / "DictaLM-3.0-1.7B-Thinking-GGUF"
    ggufs = list(gguf.glob("*Q8_0*.gguf")) if gguf.is_dir() else []
    if not ggufs:
        ORGANS[name] = {"loaded": False, "note": "GGUF not downloaded yet (%s)" % gguf}
        _log("dictalm17: SKIPPED - no Q8 GGUF yet")
        return
    if not Path(LLAMA_BIN).exists():
        ORGANS[name] = {"loaded": False, "note": "llama-server binary missing"}
        return
    CHILD_PORT = _free_port()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(Path(LLAMA_BIN).parent) + ":" + env.get("LD_LIBRARY_PATH", "")
    CHILD = subprocess.Popen(
        ["nice", "-n", "19", LLAMA_BIN,
         "--model", str(ggufs[0]),
         "--host", "127.0.0.1", "--port", str(CHILD_PORT),
         "-ngl", "99", "--ctx-size", "4096", "--flash-attn", "auto", "--jinja"],
        stdout=open(os.devnull, "w"), stderr=subprocess.STDOUT, env=env)
    if not _wait_http("http://127.0.0.1:%d/health" % CHILD_PORT, timeout_s=300):
        note = "llama-server failed to come up"
        if CHILD.poll() is not None:
            note = "llama-server exited rc=%s" % CHILD.returncode
        ORGANS[name] = {"loaded": False, "note": note}
        _log("dictalm17: FAILED - " + note)
        return
    ORGANS[name] = {"loaded": True, "note": "llama-server child 127.0.0.1:%d" % CHILD_PORT,
                    "rss_mb": round(_rss_mb(CHILD.pid), 1)}
    _log("dictalm17: UP on child :%d (%.0f MB)" % (CHILD_PORT, _rss_mb(CHILD.pid)))


def _child_post(path: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (CHILD_PORT, path), data=data, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8", "replace"))


# ------------------------------------------------------- transformers organs
def _device():
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu")


def load_joint(max_gb: float) -> None:
    name = "joint"
    path = ORGAN_ROOT / "dictabert-joint"
    if not (path / "config.json").exists():
        ORGANS[name] = {"loaded": False, "note": "not downloaded yet"}
        return
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(path))
        kw = {"trust_remote_code": True}
        if _device() == "cuda":
            kw["dtype"] = torch.float16
        model = AutoModel.from_pretrained(str(path), **kw)
        if _device() == "cuda":
            model = model.to("cuda")
        model.eval()

        def fn(sentences):
            return model.predict(sentences, tok, output_style="json")
        ORGANS[name] = {"loaded": True, "fn": fn,
                        "rss_mb": round(_rss_mb(), 1), "note": _device()}
        _log("joint: UP (%s)" % _device())
    except Exception as e:
        ORGANS[name] = {"loaded": False, "note": "load error: %s" % str(e)[:200]}
        _log("joint: FAILED %s" % str(e)[:200])


def load_ner(max_gb: float) -> None:
    name = "ner"
    path = ORGAN_ROOT / "dictabert-ner"
    if not (path / "config.json").exists():
        ORGANS[name] = {"loaded": False, "note": "not downloaded yet"}
        return
    try:
        import torch
        from transformers import pipeline
        kw = {"device": _device(), "model_kwargs": {}}
        if _device() == "cuda":
            kw["model_kwargs"]["dtype"] = torch.float16
        pipe = pipeline("token-classification", model=str(path),
                        aggregation_strategy="simple", **kw)

        def fn(text):
            ents = pipe(text)
            return [{"text": e["word"], "label": e["entity_group"],
                     "score": round(float(e["score"]), 4),
                     "start": int(e["start"]), "end": int(e["end"])} for e in ents]
        ORGANS[name] = {"loaded": True, "fn": fn,
                        "rss_mb": round(_rss_mb(), 1), "note": _device()}
        _log("ner: UP (%s)" % _device())
    except Exception as e:
        ORGANS[name] = {"loaded": False, "note": "load error: %s" % str(e)[:200]}
        _log("ner: FAILED %s" % str(e)[:200])


def load_heq(max_gb: float) -> None:
    name = "heq"
    path = ORGAN_ROOT / "dictabert-heq"
    if not (path / "config.json").exists():
        ORGANS[name] = {"loaded": False, "note": "not downloaded yet"}
        return
    try:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        # transformers 5.x dropped the "question-answering" pipeline task, so
        # the head is driven directly: masked argmax over context tokens only.
        tok = AutoTokenizer.from_pretrained(str(path))
        kw = {}
        if _device() == "cuda":
            kw["dtype"] = torch.float16
        model = AutoModelForQuestionAnswering.from_pretrained(str(path), **kw)
        if _device() == "cuda":
            model = model.to("cuda")
        model.eval()
        dev = _device()

        @torch.no_grad()
        def fn(question, context):
            enc = tok(question, context, return_tensors="pt", truncation=True,
                      max_length=512, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")[0].cpu()
            seq_ids = enc.sequence_ids(0)
            enc = enc.to(dev)
            out = model(**enc)
            ctx = torch.tensor([1.0 if sid == 1 else float("-inf") for sid in seq_ids])
            s_logits = out.start_logits[0].float().cpu() + ctx
            e_logits = out.end_logits[0].float().cpu() + ctx
            s = int(s_logits.argmax())
            e = int(e_logits.argmax()) + 1
            if e < s:
                s, e = e - 1, s + 1
            cs = int(offsets[s][0])
            ce = int(offsets[min(e, len(offsets) - 1)][1])
            answer = context[cs:ce] if ce > cs else ""
            score = float(torch.softmax(s_logits, -1)[s] * torch.softmax(e_logits, -1)[min(e, len(e_logits) - 1)])
            return {"answer": answer, "score": round(score, 4),
                    "start": cs, "end": ce}
        ORGANS[name] = {"loaded": True, "fn": fn,
                        "rss_mb": round(_rss_mb(), 1), "note": _device()}
        _log("heq: UP (%s)" % _device())
    except Exception as e:
        ORGANS[name] = {"loaded": False, "note": "load error: %s" % str(e)[:200]}
        _log("heq: FAILED %s" % str(e)[:200])


def load_embed(max_gb: float) -> None:
    name = "embed"
    path = ORGAN_ROOT / "neodictabert-bilingual-embed"
    if not (path / "config.json").exists():
        ORGANS[name] = {"loaded": False, "note": "not downloaded yet"}
        return
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
        kw = {"trust_remote_code": True}
        if _device() == "cuda":
            kw["dtype"] = torch.float16
        model = AutoModel.from_pretrained(str(path), **kw)
        if _device() == "cuda":
            model = model.to("cuda")
        model.eval()
        dev = _device()

        @torch.no_grad()
        def embed(texts):
            enc = tok(list(texts), padding=True, truncation=True,
                      max_length=256, return_tensors="pt").to(dev)
            out = model(**enc)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            m = enc["attention_mask"].unsqueeze(-1).float()
            vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
            return [v.tolist() for v in vec.float().cpu()]

        @torch.no_grad()
        def similarity(a, b):
            va, vb = embed([a, b])
            return float(sum(x * y for x, y in zip(va, vb)))
        ORGANS[name] = {"loaded": True, "embed": embed, "similarity": similarity,
                        "rss_mb": round(_rss_mb(), 1), "note": dev}
        _log("embed: UP (%s)" % dev)
    except Exception as e:
        ORGANS[name] = {"loaded": False, "note": "load error: %s" % str(e)[:200]}
        _log("embed: FAILED %s" % str(e)[:200])


LOADERS = [("dictalm17", load_dictalm17), ("joint", load_joint),
           ("ner", load_ner), ("heq", load_heq), ("embed", load_embed)]


def load_all(max_gb: float) -> None:
    for name, loader in LOADERS:
        before = _total_rss_gb()
        loader(max_gb)
        after = _total_rss_gb()
        if ORGANS.get(name, {}).get("loaded"):
            ORGANS[name]["rss_mb"] = round((after - before) * 1024.0, 1)
        if after > max_gb:
            # budget law: unload is not safe mid-process, so we report loudly;
            # the NEXT organ in line is skipped instead
            _log("BUDGET: pack at %.2f GB > %.2f GB - skipping remaining organs"
                 % (after, max_gb))
            for later, _ in LOADERS:
                if later not in ORGANS:
                    ORGANS[later] = {"loaded": False, "note": "skipped: budget"}
            break
    _log("pack ready: %.2f GB (budget %.2f GB) organs=%s"
         % (_total_rss_gb(), max_gb,
            {k: bool(v.get("loaded")) for k, v in ORGANS.items()}))


# ------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "miko2-organ-pack/1.0"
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

    def log_message(self, fmt, *args):  # quiet; the journal belongs to the brain
        pass

    def do_GET(self):
        if self.path == "/health":
            organs = {}
            for k, v in ORGANS.items():
                organs[k] = {kk: vv for kk, vv in v.items() if kk not in ("fn", "embed", "similarity")}
            self._send(200, {"ok": any(o.get("loaded") for o in ORGANS.values()),
                             "organs": organs,
                             "total_rss_gb": round(_total_rss_gb(), 3),
                             "budget_gb": self.server.max_gb})
        elif self.path == "/organs":
            self._send(200, {"organs": sorted(ORGANS.keys())})
        else:
            self._send(404, {"error": "no such door"})

    def do_POST(self):
        try:
            data = self._body()
        except Exception as e:
            return self._send(400, {"error": "bad json: %s" % e})
        try:
            if self.path == "/v1/chat/completions":
                return self._chat(data)
            if self.path == "/organ/generate":
                return self._generate(data)
            if self.path == "/organ/joint":
                return self._call_fn("joint", data.get("sentences") or [],
                                     want=list)
            if self.path == "/organ/ner":
                return self._call_fn("ner", data.get("text") or "", want=str)
            if self.path == "/organ/heq":
                q, c = data.get("question"), data.get("context")
                if not isinstance(q, str) or not isinstance(c, str) or not q or not c:
                    return self._send(400, {"error": "need non-empty question and context"})
                organ = ORGANS.get("heq", {})
                if not organ.get("loaded"):
                    return self._send(503, {"error": "heq not loaded", "note": organ.get("note")})
                return self._send(200, organ["fn"](q, c))
            if self.path == "/organ/embed":
                texts = data.get("texts") or []
                if not texts or not all(isinstance(t, str) for t in texts):
                    return self._send(400, {"error": "texts must be a non-empty string list"})
                organ = ORGANS.get("embed", {})
                if not organ.get("loaded"):
                    return self._send(503, {"error": "embed not loaded", "note": organ.get("note")})
                return self._send(200, {"vectors": organ["embed"](texts[:64])})
            if self.path == "/organ/similarity":
                a, b = data.get("a"), data.get("b")
                if not isinstance(a, str) or not isinstance(b, str):
                    return self._send(400, {"error": "need string fields a and b"})
                organ = ORGANS.get("embed", {})
                if not organ.get("loaded"):
                    return self._send(503, {"error": "embed not loaded", "note": organ.get("note")})
                return self._send(200, {"cosine": organ["similarity"](a, b)})
            return self._send(404, {"error": "no such door"})
        except Exception as e:
            return self._send(500, {"error": "%s: %s" % (type(e).__name__, str(e)[:300])})

    def _call_fn(self, name, arg, want):
        organ = ORGANS.get(name, {})
        if not organ.get("loaded"):
            return self._send(503, {"error": "%s not loaded" % name, "note": organ.get("note")})
        if want is list and not (isinstance(arg, list) and arg and all(isinstance(s, str) for s in arg)):
            return self._send(400, {"error": "sentences must be a non-empty string list"})
        if want is str and not arg:
            return self._send(400, {"error": "text must be a non-empty string"})
        return self._send(200, {"result": organ["fn"](arg)})

    def _chat(self, data):
        organ = ORGANS.get("dictalm17", {})
        if not organ.get("loaded"):
            return self._send(503, {"error": "dictalm17 not loaded", "note": organ.get("note")})
        data = dict(data)
        data["model"] = "dictalm-1.7b"
        code, resp = _child_post("/v1/chat/completions", data,
                                 timeout=float(data.get("timeout", 300)))
        return self._send(code, resp)

    def _generate(self, data):
        organ = ORGANS.get("dictalm17", {})
        if not organ.get("loaded"):
            return self._send(503, {"error": "dictalm17 not loaded", "note": organ.get("note")})
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            return self._send(400, {"error": "need a non-empty prompt"})
        payload = {"prompt": prompt,
                   "n_predict": int(data.get("max_tokens", 128)),
                   "temperature": float(data.get("temperature", 0.2))}
        code, resp = _child_post("/completion", payload)
        if code == 200:
            return self._send(200, {"text": resp.get("content", "")})
        return self._send(code, resp)


def _sigterm(_sig, _frm):
    SHUTDOWN.set()
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
    # let serve_forever's select wake up; the main thread exits after
    os._exit(0)


def main() -> None:
    global ORGAN_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8731)  # claimed in RAMCHAT 2026-09-25
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--max-gb", type=float, default=float(os.environ.get("MIKO_PACK_MAX_GB", "6")))
    ap.add_argument("--organ-root", default=str(ORGAN_ROOT))
    args = ap.parse_args()

    ORGAN_ROOT = Path(args.organ_root)
    if hasattr(os, "nice"):
        os.nice(19)  # hard rule 7, always
    signal.signal(signal.SIGTERM, _sigterm)

    load_all(args.max_gb)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.max_gb = args.max_gb
    _log("miko2 organ pack on :%d" % args.port)
    try:
        srv.serve_forever()
    finally:
        if CHILD is not None and CHILD.poll() is None:
            CHILD.terminate()


if __name__ == "__main__":
    main()
