"""Speed mode: keep every tensor at its real shape and quant type, keep only
the first few layers.

Every layer of one kind has the same shapes and does the same work, so the
time per layer measured on a few real-width layers, times the layer count,
plus the embedding/output head, gives the full model's speed. The file loads
in seconds instead of minutes.

Which layers: the shortest prefix blk.0..blk.L-1 that holds one of every layer
kind, a kind being the set of (tensor suffix, shape) in that layer. Quant types
are not part of a kind: per-layer quant mixes give every layer
its own types. The kept layers keep their real types, and the log gives their
bytes per layer against the model's average, the factor to scale a
bandwidth-bound (decode) time by. A prefix, not a pick, so index-based layer patterns (every 4th layer full
attention, the first k layers dense, sliding-window patterns) still hold for
the layers kept. Per-layer arrays are cut to the same prefix. Trailing MTP /
nextn layers are dropped and nextn_predict_layers set to 0."""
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
    kinds = layer_kinds(h, n_main)
    first = {}
    for i, k in enumerate(kinds):
        first.setdefault(k, i)
    keep = min(n_main, max(min_layers, max(first.values()) + 1))
    log(f"speed: {len(first)} layer kind(s) in {n_main} layers"
        f"{f' (+{nextn} nextn dropped)' if nextn else ''}; keeping blk.0..{keep - 1} "
        f"(first of each kind at {sorted(first.values())})")

    nbytes = [0] * n_main
    for t in h.tensors:
        m = BLK.match(t.name)
        if m and int(m.group(1)) < n_main:
            nbytes[int(m.group(1))] += _nbytes(t)
    kept, avg = sum(nbytes[:keep]) / keep, sum(nbytes) / n_main
    log(f"speed: kept layers average {kept / 2**20:.1f} MiB/layer, model {avg / 2**20:.1f} MiB/layer "
        f"(scale decode per-layer time by {avg / kept:.3f})")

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
    """Hashed lookup tables (n-gram / engram / PLE vocabularies, *vocab_size(s) >= 1e6) are read a few rows
    per token, so their size does not change the work per token; only whether lookups miss cache does. Cut
    each to about keep_bytes (default 1 GiB, far above any GPU's last-level cache, so lookups still miss as
    they do on the real table). Sizes shrink by one divisor, offset arrays are recomputed, and every tensor
    dim equal to the table's row count (the sum, padded to 128 or 256) follows."""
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
