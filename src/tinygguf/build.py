"""Assemble the tiny GGUF: new metadata, new shapes, same names and quant types."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .gguf_io import KV, T_ARRAY, T_STRING, Header, TensorInfo, encode_header
from .quants import TYPES, nbytes, random_tensor, type_name
from .shrink import Plan

# fallback chain when a new row length does not fit the original block size
_FALLBACK = [8, 1, 0]  # Q8_0 -> F16 -> F32


def new_metadata(h: Header, plan: Plan, source: str, seed: int) -> dict:
    kvs = {}
    for k, kv in h.kvs.items():
        if k.startswith("split."):
            continue
        if k in plan.new:
            v = plan.new[k]
            if kv.vtype == T_ARRAY:
                kvs[k] = KV(k, T_ARRAY, list(v), kv.atype)
            else:
                kvs[k] = KV(k, kv.vtype, v)
        else:
            kvs[k] = kv
    name = h.get("general.name", "model")
    kvs["general.name"] = KV("general.name", T_STRING, f"{name} (tinygguf random)")
    for k, v in (("tinygguf.source", source), ("tinygguf.seed", str(seed))):
        kvs[k] = KV(k, T_STRING, v)
    return kvs


def _kind(name: str) -> tuple[str, float]:
    """(value kind, std) following Intel's tiny-random recipe: logits must not be flat."""
    n = name.lower()
    if re.search(r"norm", n):
        return "norm", 0.0
    if re.search(r"(^|\.)ssm_a($|\.)", n):
        return "neg", 0.0
    if n.startswith("token_embd") or "per_layer_token_embd" in n:
        return "weight", 1.0
    if n.startswith("output."):
        return "weight", 2.0
    if "gate_inp" in n:
        return "weight", 1.0
    return "weight", -1.0  # -1: 1/sqrt(n_embd)


def fit_type(t: int, shape: list[int]) -> int:
    bs = TYPES[t][1]
    if shape[0] % bs == 0:
        return t
    for f in _FALLBACK:
        if shape[0] % TYPES[f][1] == 0:
            return f
    return 0


def build(h: Header, plan: Plan, shapes: dict[str, list[int]], out: Path, source: str,
          seed: int = 0, log=print, fill: bool = True) -> dict:
    kvs = new_metadata(h, plan, source, seed)
    n_embd = plan.new[h.arch + ".embedding_length"]
    tensors, changed = [], []
    off, align = 0, h.alignment
    for t in h.tensors:
        shape = shapes[t.name]
        gt = fit_type(t.ggml_type, shape)
        if gt != t.ggml_type:
            changed.append(f"{t.name}: {type_name(t.ggml_type)} -> {type_name(gt)} (row {shape[0]})")
        ti = TensorInfo(t.name, shape, gt, off)
        tensors.append(ti)
        off += nbytes(gt, shape)
        off = (off + align - 1) // align * align
    nh = Header(version=3, kvs=kvs, tensors=tensors)
    head = encode_header(nh)
    pad = (-len(head)) % align
    tmp = out.with_suffix(out.suffix + ".part")
    params = 0
    with open(tmp, "wb") as f:
        f.write(head + b"\0" * pad)
        base = f.tell()
        for ti in tensors if fill else []:
            kind, std = _kind(ti.name)
            if std < 0:
                std = 1.0 / math.sqrt(n_embd)
            hs = int.from_bytes(hashlib.sha256(f"{seed}:{ti.name}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(hs)
            data = random_tensor(ti.ggml_type, ti.shape, rng, kind, std)
            f.seek(base + ti.offset)
            f.write(data)
        params = sum(ti.nelements for ti in tensors)
        end = base + off
        f.truncate(end)
    tmp.replace(out)
    return {"params": params, "bytes": out.stat().st_size, "type_changes": changed,
            "tensors": len(tensors), "types": Counter(type_name(t.ggml_type) for t in tensors)}
