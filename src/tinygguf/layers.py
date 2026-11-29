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
