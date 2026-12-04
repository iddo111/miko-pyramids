# -*- coding: utf-8 -*-
"""Safety gate for a ranking organ proposed as source text.

The organ is one function, organ(features) -> float. It may only do arithmetic
on the feature dict. Nothing is executed until this gate says the source is safe.
"""
from __future__ import annotations

import ast
import re

_BANNED = re.compile(
    r"__|\b(import|open|eval|exec|os|sys|subprocess|socket|compile|getattr|"
    r"setattr|globals|locals|pickle|ctypes|shutil|breakpoint|input)\b"
)
_CALLS = {"abs", "min", "max", "float", "int", "len", "round"}
_DENY = {
    "Import", "ImportFrom", "Global", "Nonlocal", "While", "For", "AsyncFor",
    "AsyncWith", "With", "Try", "TryStar", "Raise", "Delete", "ClassDef",
    "Lambda", "Yield", "YieldFrom", "Await", "NamedExpr", "JoinedStr",
    "FormattedValue", "ListComp", "SetComp", "DictComp", "GeneratorExp",
    "Starred", "Await",
}


def extract_source(text: str) -> str:
    """Pull the function out of a chat reply. Keeps only the organ function."""
    raw = (text or "").strip()
    if "```" in raw:
        parts = raw.split("```")
        chunks = []
        for p in parts[1::2]:
            lines = p.splitlines()
            if lines and lines[0].strip().lower() in ("python", "py"):
                lines = lines[1:]
            chunks.append("\n".join(lines))
        raw = "\n".join(chunks).strip() or raw
    start = raw.find("def organ")
    if start < 0:
        return raw
    return raw[start:].strip()


def safety_error(src: str) -> str:
    """Empty string means the source may be compiled. Otherwise a short reason."""
    if not src or "def organ" not in src:
        return "missing organ"
    if len(src) > 2500:
        return "too long"
    if _BANNED.search(src):
        return "banned word"
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "syntax"
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or funcs[0].name != "organ":
        return "need exactly def organ"
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            continue
        if isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant):
            continue
        return "extra top-level"
    assigned = set()
    for n in ast.walk(funcs[0]):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            if n.id in _CALLS or n.id == "features":
                return "bad assign"
            assigned.add(n.id)
    for n in ast.walk(tree):
        name = type(n).__name__
        if name in _DENY:
            return "node " + name
        if isinstance(n, ast.Attribute):
            ok = (isinstance(n.value, ast.Name) and n.value.id == "features"
                  and n.attr == "get")
            if not ok:
                return "attribute"
        if isinstance(n, ast.Call):
            func = n.func
            name_ok = isinstance(func, ast.Name) and func.id in _CALLS
            get_ok = (isinstance(func, ast.Attribute)
                      and isinstance(func.value, ast.Name)
                      and func.value.id == "features" and func.attr == "get")
            if not (name_ok or get_ok):
                return "call"
        if isinstance(n, ast.Subscript):
            if not (isinstance(n.value, ast.Name) and n.value.id == "features"):
                return "subscript"
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id not in _CALLS and n.id not in ("features", "True", "False", "None") \
                    and n.id not in assigned:
                return "name " + n.id
    return ""


def compile_organ(src: str):
    """Compile a gated organ. Raises ValueError when the gate refuses."""
    err = safety_error(src)
    if err:
        raise ValueError(err)
    safe = {"abs": abs, "min": min, "max": max, "float": float,
            "int": int, "len": len, "round": round}
    ns = {"__builtins__": safe}
    exec(compile(src, "<organ>", "exec"), ns, ns)
    fn = ns.get("organ")
    if not callable(fn):
        raise ValueError("no organ")
    sample = {"anchor_q_overlap": 1, "depth": 1, "domain_seen": 0,
              "anchor_len": 12, "looks_primary": 1, "wiki": 1,
              "anchor_script": "latin"}
    out = fn(sample)
    if isinstance(out, bool) or not isinstance(out, (int, float)):
        raise ValueError("not a float")
    if out != out or abs(float(out)) > 1e6:
        raise ValueError("bad float")
    return fn
