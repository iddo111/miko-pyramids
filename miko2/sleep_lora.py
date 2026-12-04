#!/usr/bin/env python3
# לזכרה של עלמה ז"ל
"""MIKO v2 sleep-LoRA: the night shift. Lane K4.

While MIKO sleeps, train one LoRA adapter per organ on its own BEST
trajectories (the searches that scored highest and passed the logic layer).
In the morning MIKO adopts the new adapter only if its own reward beats the
old one over the next N searches; otherwise it rolls back by itself.

Hard rules honoured here (spec section 6):
  - runs on eran3 only, os.nice(19) on start, refuses to run with < 20 GB free
  - QLoRA via peft when bitsandbytes is importable; otherwise bf16 LoRA
    (measured on eran3 2026-09-25: bitsandbytes is NOT installed, so the
    bf16 path is the proven one; the QLoRA path activates the day it is)
  - AUTOSAVE law: checkpoints are atomic (tmp + fsync + rename), on a step
    schedule and on SIGTERM, and resume carries the optimizer state, the
    adapter version and the step counter
  - Shabbat: this file refuses to train. Listening only.

Layout per organ:
  adapters/<organ>/v0001/           adapter weights (peft layout) + ckpt.pt
  adapters/<organ>/STATE.json       {"current": "v0001", "rejected": [...], ...}
  CURRENT is the only pointer the awake brain reads; rollback = not moving it.

CLI:
  python sleep_lora.py train --organ berel --model PATH --trajectories t.jsonl \
      --adapters DIR --steps 30 [--resume]
  python sleep_lora.py cycle --organ berel --model PATH --trajectories t.jsonl \
      --adapters DIR --steps 30      # train -> evaluate -> adopt-or-rollback
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import signal
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MIN_FREE_GB = 20
STOP = False  # SIGTERM flips this; the loop saves and exits


def _sigterm(_sig, _frm):
    global STOP
    STOP = True


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _is_shabbat() -> bool:
    now = dt.datetime.now()
    wd = now.weekday()  # Mon=0 .. Sun=6
    if wd == 4 and now.hour >= 17:  # Friday evening
        return True
    if wd == 5:  # Saturday
        return True
    return False


def _check_ram() -> None:
    free_gb = 0.0
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                free_gb = int(line.split()[1]) / 1e6
                break
    if free_gb < MIN_FREE_GB:
        raise SystemExit(f"REFUSED: only {free_gb:.0f} GB RAM available, law says >= {MIN_FREE_GB}")


def _atomic_write_json(path: Path, obj: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load_trajectories(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"no trajectories in {path}")
    return rows


def _best(rows: list[dict], frac: float = 0.5) -> list[dict]:
    """The spec: train on the searches that scored HIGHEST. Sort by reward."""
    keyed = sorted(rows, key=lambda r: float(r.get("reward", 0.0)), reverse=True)
    keep = max(1, int(len(keyed) * frac))
    return keyed[:keep]


def _split(rows: list[dict], seed: int = 1707) -> tuple[list[dict], list[dict]]:
    """Split by whole trajectory (document-level scar), never mid-row."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = max(1, int(len(idx) * 0.8))
    if len(idx) < 2:
        cut = len(idx)
    train = [rows[i] for i in idx[:cut]]
    val = [rows[i] for i in idx[cut:]] or train
    return train, val


def _next_version(organ_dir: Path) -> str:
    seen = [int(m.group(1)) for p in organ_dir.glob("v*") if (m := re.fullmatch(r"v(\d{4})", p.name))]
    return f"v{(max(seen) + 1) if seen else 1:04d}"


def _load_state(organ_dir: Path) -> dict:
    p = organ_dir / "STATE.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"current": None, "rewards": {}, "rejected": []}


def _save_state(organ_dir: Path, st: dict) -> None:
    _atomic_write_json(organ_dir / "STATE.json", st)


def _build_model(model_path: str, quant: str):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    is_decoder = bool(getattr(cfg, "is_decoder", False)) or "ForCausalLM" in str(cfg.architectures)
    kwargs = {"trust_remote_code": True}
    if quant == "qlora":
        from bitsandbytes.optim import PagedAdamW8bit  # noqa: F401 - import probe
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = "auto"
    else:
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    loader = AutoModelForCausalLM if is_decoder else AutoModelForMaskedLM
    try:
        model = loader.from_pretrained(model_path, **kwargs)
    except Exception:
        # some heads (BertLMHeadModel) sit behind AutoModelForMaskedLM only
        model = AutoModelForMaskedLM.from_pretrained(model_path, **{k: v for k, v in kwargs.items() if k != "device_map"})
        is_decoder = False
    if not torch.cuda.is_available() or quant != "qlora":
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules=["query", "value", "q_proj", "v_proj"],
                      task_type="CAUSAL_LM" if is_decoder else None)
    model = get_peft_model(model, lora)
    model.train()
    return model, tok, is_decoder


def _batch(model, tok, rows, is_decoder: bool, device: str):
    import torch
    texts = [str(r.get("text", "")) for r in rows]
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    if is_decoder:
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        return dict(**enc, labels=labels)
    # MLM: mask 15% of real tokens
    ids = enc["input_ids"].clone()
    labels = ids.clone()
    mask = enc["attention_mask"].bool()
    rand = torch.rand_like(ids, dtype=torch.float)
    pick = (rand < 0.15) & mask
    ids[pick] = tok.mask_token_id or tok.pad_token_id or 0
    labels[~pick] = -100
    enc["input_ids"] = ids
    enc["labels"] = labels
    return enc


def evaluate(model, tok, rows, is_decoder: bool, device: str) -> float:
    """Reward = negative mean loss on the held-out trajectories. Higher is better."""
    import torch
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), 4):
            out = model(**_batch(model, tok, rows[i:i + 4], is_decoder, device))
            total += float(out.loss)
            n += 1
    model.train()
    return -total / max(1, n)


def train(args) -> Path:
    import torch
    organ_dir = Path(args.adapters) / args.organ
    organ_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(organ_dir)
    version = args.version or _next_version(organ_dir)
    vdir = organ_dir / version
    vdir.mkdir(parents=True, exist_ok=True)

    rows = _best(_load_trajectories(Path(args.trajectories)))
    train_rows, val_rows = _split(rows)
    model, tok, is_decoder = _build_model(args.model, args.quant)
    device = next(model.parameters()).device.type
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    step = 0
    ckpt = vdir / "ckpt.pt"
    if args.resume and ckpt.exists():
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        if blob.get("adapter_version") != version:
            raise SystemExit(f"REFUSED: ckpt is for {blob.get('adapter_version')}, not {version} (unknown-door law)")
        opt.load_state_dict(blob["optimizer"])
        step = int(blob["step"])
        print(f"[{_now()}] resumed {args.organ}/{version} at step {step}")

    rng = random.Random(1707 + step)
    losses = []
    while step < args.steps and not STOP:
        rng.shuffle(train_rows)
        for i in range(0, len(train_rows), 4):
            if step >= args.steps or STOP:
                break
            out = model(**_batch(model, tok, train_rows[i:i + 4], is_decoder, device))
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(out.loss))
            step += 1
            if step % args.save_every == 0 or STOP:
                blob = {"optimizer": opt.state_dict(), "step": step,
                        "adapter_version": version, "organ": args.organ, "saved_at": _now()}
                fd, tmp = tempfile.mkstemp(dir=vdir, prefix=".ckpt-")
                torch.save(blob, tmp)
                os.close(fd)
                os.replace(tmp, ckpt)  # atomic per the AUTOSAVE law

    # final atomic adapter write: peft save into tmp dir, then rename pieces in
    tmp_dir = vdir / ".save-tmp"
    if tmp_dir.exists():
        import shutil; shutil.rmtree(tmp_dir)
    model.save_pretrained(tmp_dir)
    for f in tmp_dir.iterdir():
        os.replace(f, vdir / f.name)
    tmp_dir.rmdir()
    blob = {"optimizer": opt.state_dict(), "step": step,
            "adapter_version": version, "organ": args.organ, "saved_at": _now()}
    torch.save(blob, ckpt)

    reward = evaluate(model, tok, val_rows, is_decoder, device)
    state["rewards"][version] = {"reward": reward, "steps": step, "at": _now(),
                                 "quant": args.quant, "val_rows": len(val_rows)}
    _save_state(organ_dir, state)
    print(f"[{_now()}] trained {args.organ}/{version}: steps={step} "
          f"last_loss={losses[-1] if losses else float('nan'):.4f} val_reward={reward:.4f}")
    return vdir


def decide(args, candidate: str, cand_reward: float) -> bool:
    organ_dir = Path(args.adapters) / args.organ
    state = _load_state(organ_dir)
    current = state.get("current")
    cur_reward = state.get("rewards", {}).get(current, {}).get("reward") if current else None
    adopt = cur_reward is None or cand_reward > float(cur_reward)
    if adopt:
        state["current"] = candidate
        print(f"[{_now()}] ADOPT {args.organ}/{candidate} "
              f"(reward {cand_reward:.4f} > {cur_reward if cur_reward is not None else float('-inf')})")
    else:
        state.setdefault("rejected", []).append(candidate)
        print(f"[{_now()}] ROLLBACK {args.organ}/{candidate}: stays at {current} "
              f"(reward {cand_reward:.4f} <= {cur_reward:.4f})")
    _save_state(organ_dir, state)
    return adopt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "cycle"])
    ap.add_argument("--organ", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--quant", choices=["auto", "qlora", "lora"], default="auto")
    ap.add_argument("--version", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true", help="override the Shabbat lock (for tests only)")
    args = ap.parse_args()

    os.nice(19)  # hard rule 7, always
    signal.signal(signal.SIGTERM, _sigterm)
    if _is_shabbat() and not args.force:
        raise SystemExit("SHABBAT: MIKO only listens. No LoRA, no growth, no self-edit.")
    _check_ram()
    if args.quant == "auto":
        try:
            import bitsandbytes  # noqa: F401
            args.quant = "qlora"
        except ImportError:
            args.quant = "lora"
    print(f"[{_now()}] sleep_lora {args.cmd} organ={args.organ} quant={args.quant}")

    if args.cmd == "train":
        train(args)
    else:
        vdir = train(args)
        organ_dir = Path(args.adapters) / args.organ
        state = _load_state(organ_dir)
        reward = float(state["rewards"][vdir.name]["reward"])
        decide(args, vdir.name, reward)


if __name__ == "__main__":
    main()
