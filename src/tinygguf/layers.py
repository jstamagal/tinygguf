"""Keep a real-width prefix covering each structural layer kind and any loop.

A kind is the set of tensor suffixes and shapes in a block. Report quantization
coverage separately so mixed quants don't force a nearly full-size model.
Keeping a prefix preserves index-based patterns such as periodic full attention.
Drop trailing MTP blocks and trim per-layer metadata to match.
"""
from __future__ import annotations

import re

from .gguf_io import Header, T_ARRAY, KV

BLK = re.compile(r"^blk\.(\d+)\.(.+)$")


def _nbytes(t) -> int:
    from .quants import nbytes
    return nbytes(t.ggml_type, list(t.shape))


def layer_kinds(h: Header, n_main: int) -> list[tuple]:
    per = [[] for _ in range(n_main)]
    for t in h.tensors:
        m = BLK.match(t.name)
        if m and int(m.group(1)) < n_main:
            per[int(m.group(1))].append((m.group(2), tuple(t.shape)))
    return [tuple(sorted(x)) for x in per]


def slice_layers(h: Header, min_layers: int = 2, log=print) -> int:
    """Cut h in place to the shortest layer prefix covering every layer kind. Returns the new layer count."""
    arch = h.arch
    n = int(h.get(f"{arch}.block_count", 0))
    if not n:
        raise ValueError(f"{arch}.block_count missing; cannot pick layers")
    nextn = int(h.get(f"{arch}.nextn_predict_layers", 0) or 0)
    n_main = n - nextn
    if not 0 <= nextn < n:
        raise ValueError(f"invalid nextn count {nextn} for {n} blocks")
    # The loop uses physical blocks [start, end) on every pass.
    loop_end = int(h.get(f"{arch}.loop.end", 0))
    if not 0 <= loop_end <= n_main:
        raise ValueError(f"{arch}.loop.end={loop_end} outside the {n_main} main blocks")
    kinds = layer_kinds(h, n_main)
    first = {}
    for i, k in enumerate(kinds):
        first.setdefault(k, i)
    keep = min(n_main, max(min_layers, loop_end, max(first.values()) + 1))
    log(f"speed: {len(first)} layer kind(s) in {n_main} layers"
        f"{f' (+{nextn} nextn dropped)' if nextn else ''}; keeping blk.0..{keep - 1} "
        f"(first of each kind at {sorted(first.values())})")

    # Stored bytes include every routed expert, even when only a few run.
    nbytes = [0] * n_main
    layouts = [[] for _ in range(n_main)]
    for t in h.tensors:
        m = BLK.match(t.name)
        if m and int(m.group(1)) < n_main:
            i = int(m.group(1))
            nbytes[i] += _nbytes(t)
            layouts[i].append((m.group(2), tuple(t.shape), t.ggml_type))
    variants = [tuple(sorted(layer)) for layer in layouts]
    log(f"speed: kept {len(set(variants[:keep]))}/{len(set(variants))} distinct layer layouts "
        "(including quant types)")
    kept, avg = sum(nbytes[:keep]) / keep, sum(nbytes) / n_main
    log(f"speed: stored weights average {kept / 2**20:.1f} MiB/layer kept, "
        f"{avg / 2**20:.1f} MiB/layer across all main blocks")

    h.tensors = [t for t in h.tensors if not (BLK.match(t.name) and int(BLK.match(t.name).group(1)) >= keep)]
    for key, kv in list(h.kvs.items()):
        if not key.startswith(arch + "."):
            continue
        if kv.vtype == T_ARRAY and isinstance(kv.value, list) and len(kv.value) == n:
            h.kvs[key] = KV(key, T_ARRAY, list(kv.value[:keep]), kv.atype)
    bc = h.kvs[f"{arch}.block_count"]
    h.kvs[f"{arch}.block_count"] = KV(bc.key, bc.vtype, keep)
    if nextn:
        nk = h.kvs[f"{arch}.nextn_predict_layers"]
        h.kvs[nk.key] = KV(nk.key, nk.vtype, 0)
    return keep


def shrink_hash_tables(h: Header, keep_bytes: int = 1 << 30, log=print) -> None:
    """Shrink large hashed lookup tables while keeping their row width.

    Recompute offsets and padded row counts. Collisions and cache behavior
    can differ from the full table.
    """
    from .shrink import HASHVOCAB_RE, _is_exclusive_cumsum
    arch = h.arch
    p = arch + "."

    def pads(x):
        return {x, -(-x // 128) * 128, -(-x // 256) * 256}

    for key, kv in list(h.kvs.items()):
        if not key.startswith(p) or not HASHVOCAB_RE.search(key[len(p):]):
            continue
        v = kv.value if isinstance(kv.value, list) else [kv.value]
        if not v or not isinstance(v[0], int) or max(v) < 1_000_000:
            continue
        total = sum(v)
        rows = pads(total)
        tabs = [t for t in h.tensors if any(d in rows for d in t.shape)]
        if not tabs:
            continue
        big = max(_nbytes(t) for t in tabs)
        d = max(1, big // keep_bytes)
        if d == 1:
            continue
        nv = [max(1, -(-x // d)) for x in v]
        ntotal = sum(nv)
        h.kvs[key] = KV(key, kv.vtype, nv if isinstance(kv.value, list) else nv[0], kv.atype)
        for ok, okv in list(h.kvs.items()):   # offsets: exclusive cumulative sums of the sizes
            if ok.startswith(p) and isinstance(okv.value, list) and isinstance(kv.value, list) \
                    and _is_exclusive_cumsum(okv.value, v):
                acc, out = 0, []
                for y in nv:
                    out.append(acc)
                    acc += y
                h.kvs[ok] = KV(ok, okv.vtype, out, okv.atype)
        remap = {}
        for old_r in rows:
            new_r = ntotal if old_r == total else -(-ntotal // (128 if old_r % 256 else 256)) * (128 if old_r % 256 else 256)
            remap[old_r] = new_r
        for t in tabs:
            t.shape = [remap.get(x, x) for x in t.shape]
        log(f"speed: hash table {key[len(p):]}: {total} -> {ntotal} rows (/{d}); "
            f"{', '.join(t.name for t in tabs)} now ~{max(_nbytes(t) for t in tabs) / 2**30:.2f} GiB")
