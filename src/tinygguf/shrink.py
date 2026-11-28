"""Shrink a GGUF header: new hparams + new tensor shapes, same tensor names/types.

Generic, no per-arch code. Works from GGUF key names (standardized across archs)
and from the tensor shapes themselves:

  * widths   (embedding_length, *feed_forward_length, *_rank, inner_size, ...)
             -> scaled down by wf = n_embd / target_embd, rounded up to 256
  * counts   (head_count, head_count_kv, group_count, time_step_rank, ...)
             -> scaled by the same factor, min 4, divisibility kept
  * experts  (*expert_count)  -> 2 x expert_used_count
  * hash vocabs (*vocab_size(s) >= 1e6) -> /~10^4, offset arrays recomputed
  * per-head dims, layers, vocab, rope, tokenizer -> unchanged

Each tensor dim is then explained as an expression over the ORIGINAL hparams
(v, k*v, a*b, a*b+c, a*b/c, ...) and re-evaluated with the NEW hparams.
"""
from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass

from .gguf_io import INT_TYPES, KV, T_ARRAY, Header, TensorInfo

ALIGN = 256

COUNT_RE = re.compile(r"(head_count(_kv)?|(?<!expert_)group_count|time_step_rank)$")
EXPERT_RE = re.compile(r"(?<![a-z])expert_count$")
_WIDTH_ANY = re.compile(r"(_length|_rank|_size)$|^(length|rank)$|^embedding_length")
_NOT_WIDTH = re.compile(r"(key_length|value_length|head_dim|state_size|dimension_count|kv_lora_rank|"
                        r"context_length|window|vocab|block_size|conv|chunk|kernel|ngram|token|pad|"
                        r"group_size|batch|top_k|compress|pool|markov)")


class _WidthRe:
    """A width is any *_length/*_rank/*_size key that is not a per-head dim, context,
    window, vocab or kernel size (embedding_length, *feed_forward_length, q_lora_rank,
    expert_latent_length, ssm.inner_size, hyper_connection.low_rank, ...)."""

    @staticmethod
    def search(rel_key: str):
        last = rel_key.rsplit(".", 1)[-1]
        return (bool(_WIDTH_ANY.search(last)) and not _NOT_WIDTH.search(rel_key)
                and not COUNT_RE.search(rel_key) and not EXPERT_RE.search(rel_key))


WIDTH_RE = _WidthRe()
HEADDIM_RE = re.compile(r"(key_length|value_length|state_size|head_dim|dimension_count|kv_lora_rank)(_\w+)?$")
HASHVOCAB_RE = re.compile(r"vocab_sizes?$")
LAYER_RE = re.compile(r"^blk\.(\d+)\.")


@dataclass
class Plan:
    old: dict          # key -> int or list[int]
    new: dict          # key -> int or list[int]
    n_layer: int
    notes: list


def _ints(h: Header) -> dict:
    arch = h.arch
    out = {}
    for k, kv in h.kvs.items():
        if not k.startswith(arch + "."):
            continue
        if kv.vtype in INT_TYPES:
            out[k] = int(kv.value)
        elif kv.vtype == T_ARRAY and kv.atype in INT_TYPES and kv.value:
            out[k] = [int(x) for x in kv.value]
    return out


def _round_up(x: float, m: int) -> int:
    return max(m, int(math.ceil(x / m)) * m)


def _is_exclusive_cumsum(a: list[int], b: list[int]) -> bool:
    if len(a) != len(b) or len(a) < 2:
        return False
    s = 0
    for x, y in zip(a, b):
        if x != s:
            return False
        s += y
    return True


def ratio_candidates(h: Header) -> list[str]:
    """Width keys that divide (or are multiples of) n_embd: candidates for exact-ratio scaling
    when the engine ties them to n_embd (e.g. ple head_dim * n_heads == n_embd)."""
    p = h.arch + "."
    old = _ints(h)
    n = old.get(p + "embedding_length", 0)
    out = []
    for k, v in old.items():
        if k == p + "embedding_length" or isinstance(v, list) or not v or not WIDTH_RE.search(k[len(p):]):
            continue
        if n % v == 0 or v % n == 0:
            out.append(k[len(p):])
    return out


def plan_hparams(h: Header, target_embd: int = 256, experts: int | None = None,
                 overrides: dict | None = None, min_heads: int = 4, ratio_keys=()) -> Plan:
    arch = h.arch
    p = arch + "."
    old = _ints(h)
    new = {k: (list(v) if isinstance(v, list) else v) for k, v in old.items()}
    notes = []
    n_embd = old.get(p + "embedding_length")
    if not n_embd:
        raise ValueError(f"{p}embedding_length missing; cannot scale")
    wf = n_embd / target_embd
    n_layer = old.get(p + "block_count", 0)

    def rel(k):
        return k[len(p):]

    def mapv(k, f):
        v = old[k]
        new[k] = [f(x) for x in v] if isinstance(v, list) else f(v)

    # counts: ascending, keep divisibility between counts
    counts = sorted([k for k in old if COUNT_RE.search(rel(k))],
                    key=lambda k: max(old[k]) if isinstance(old[k], list) else old[k])

    def sc_count(c):
        return 0 if c == 0 else max(min(c, min_heads), round(c / wf))

    for k in counts:
        mapv(k, sc_count)
    # divisibility: if a % b == 0 originally (scalar counts), make a' a multiple of b'
    scal = [k for k in counts if not isinstance(old[k], list)]
    for a in scal:
        for b in scal:
            if a != b and old[b] and old[a] > old[b] and old[a] % old[b] == 0 and new[b]:
                if new[a] % new[b]:
                    new[a] = (new[a] // new[b] + 1) * new[b]
    # per-layer count arrays vs scalar divisors (e.g. head_count[] vs head_count_kv)
    for a in [k for k in counts if isinstance(old[k], list)]:
        for b in scal:
            if new[b]:
                new[a] = [x if (x == 0 or o % old[b] or x % new[b] == 0) else (x // new[b] + 1) * new[b]
                          for x, o in zip(new[a], old[a])]

    # experts
    used = {}
    for k in old:
        if k.endswith("expert_used_count") and not isinstance(old[k], list):
            used[k[: -len("expert_used_count")]] = old[k]
    for k in old:
        if EXPERT_RE.search(rel(k)) and not isinstance(old[k], list):
            pre = k[: -len("expert_count")]
            u = used.get(pre, 2)
            e = experts or max(2 * u, 4)
            g = old.get(pre + "expert_group_count")
            if g:
                e = _round_up(e, g)
            new[k] = min(old[k], e)

    head_dims = {k: old[k] for k in old if HEADDIM_RE.search(rel(k)) and not isinstance(old[k], list)}
    fixed_small = {k: old[k] for k in old if not isinstance(old[k], list) and 2 <= old[k] <= 16
                   and not COUNT_RE.search(rel(k)) and not EXPERT_RE.search(rel(k))}

    # widths
    widths = [k for k in old if WIDTH_RE.search(rel(k))]
    new[p + "embedding_length"] = target_embd
    for k in widths:
        if k == p + "embedding_length":
            continue

        def sc_w(w, k=k):
            if w == 0:
                return 0
            if rel(k) in ratio_keys:
                return max(1, w * target_embd // n_embd)
            def ns(key):
                r = rel(key)
                return r.rsplit(".", 1)[0] if "." in r else ""
            pairs = []  # w == count * head_dim; prefer keys from w's own namespace (ssm.* with ssm.*)
            for c in counts:
                cv = old[c]
                if isinstance(cv, list) or not cv:
                    continue
                for hk, hv in head_dims.items():
                    if cv * hv == w:
                        score = (ns(c) == ns(k)) + (ns(hk) == ns(k))
                        pairs.append((-score, c, hv))
            if pairs:
                _, c, hv = min(pairs)
                return new[c] * hv
            for fk, fv in fixed_small.items():  # w == small_fixed * n_embd
                if fv * n_embd == w:
                    return fv * target_embd
            return _round_up(w / wf, ALIGN)
        mapv(k, sc_w)

    # hash vocabularies (n-gram / engram tables): huge -> small, keep offsets consistent
    for k in old:
        if HASHVOCAB_RE.search(rel(k)):
            v = old[k]
            big = max(v) if isinstance(v, list) else v
            if big >= 1_000_000:
                d = 10 ** (len(str(big)) - 4)
                mapv(k, lambda x: max(1, -(-x // d)))
    for a in old:
        for b in old:
            if a != b and isinstance(old[a], list) and isinstance(old[b], list) and _is_exclusive_cumsum(old[a], old[b]):
                acc, out = 0, []
                for y in new[b]:
                    out.append(acc)
                    acc += y
                new[a] = out

    for k, v in (overrides or {}).items():
        kk = k if k.startswith(p) else p + k
        new[kk] = v
    for k in sorted(old):
        if old[k] != new[k]:
            o, n = old[k], new[k]
            if isinstance(o, list) and len(o) > 8:
                o, n = f"[{o[0]}, ... x{len(o)}]", f"[{n[0]}, ...]"
            notes.append(f"{rel(k)}: {o} -> {n}")
    return Plan(old, new, n_layer, notes)


# ------------------------------------------------------------- dim solver

class Solver:
    """Explain each original tensor dim as an expression of original hparams,
    then evaluate it on the new hparams. Cached per distinct per-layer context."""

    def __init__(self, plan: Plan, h: Header):
        self.plan = plan
        self.arch = h.arch
        self.vocab = len(h.get("tokenizer.ggml.tokens") or [])
        self._cache = {}
        self.learned = {}
        self.pinned = {}   # tensor base name -> {dim index: {expr}} confirmed by the referee

    def pin(self, t: TensorInfo, expected: list[int]):
        """No expression explains the referee's shape: use it as-is for this tensor kind."""
        self.pinned[_base(t.name)] = list(expected)

    def learn(self, t: TensorInfo, expected: list[int]):
        """Referee said tensor t must have shape `expected`: remember which
        expressions produce it so every layer of this tensor kind follows."""
        m = LAYER_RE.match(t.name)
        T = self._table(int(m.group(1)) if m else None)
        rec = self.learned.setdefault(_base(t.name), {})
        for i, (d, e) in enumerate(zip(t.shape, expected)):
            exprs = {x for _, nv, x in T.get(d, []) if nv == e}
            if d == e:
                exprs.add("=keep")
            rec[i] = exprs

    def _ctx(self, layer: int | None):
        p = self.arch + "."
        old, new = {}, {}
        for k, v in self.plan.old.items():
            nv = self.plan.new[k]
            name = k[len(p):]
            if isinstance(v, list):
                if layer is not None and len(v) >= self.plan.n_layer and layer < len(v):
                    old[name], new[name] = v[layer], nv[layer]
                old[name + "#sum"], new[name + "#sum"] = sum(v), sum(nv)
                # offsets/sizes pair: table rows = max(offset + size)
                for k2, v2 in self.plan.old.items():
                    if k2 != k and isinstance(v2, list) and len(v2) == len(v) and "offset" in k:
                        nv2 = self.plan.new[k2]
                        nm = name + "+" + k2[len(p):] + "#max"
                        old[nm] = max(a + b for a, b in zip(v, v2))
                        new[nm] = max(a + b for a, b in zip(nv, nv2))
                old[name + "#len"], new[name + "#len"] = len(v), len(nv)
            else:
                old[name], new[name] = v, nv
        if self.vocab:
            old["vocab"] = new["vocab"] = self.vocab
        keep = {k for k in old if 2 <= old[k] < 10**12}
        return {k: old[k] for k in keep}, {k: new[k] for k in keep}

    def _table(self, layer):
        old, new = self._ctx(layer)
        sig = tuple(sorted(old.items())) + tuple(sorted(new.items()))
        if sig in self._cache:
            return self._cache[sig]
        T = defaultdict(list)  # orig value -> [(cost, newval, expr)]

        def add(ov, nv, cost, expr):
            if ov > 1 and nv > 0 and nv == int(nv):
                T[ov].append((cost, int(nv), expr))
        keys = list(old)
        for a in keys:
            add(old[a], new[a], 1, a)
            if "#" in a:  # padded table sizes (converter pads rows)
                for m in (32, 64, 128, 256, 512, 1024):
                    add(-(-old[a] // m) * m, -(-new[a] // m) * m, 1.5, f"pad{m}({a})")
            for k in (2, 3, 4):
                add(k * old[a], k * new[a], 2.5, f"{k}*{a}")
        for a, b in itertools.combinations_with_replacement(keys, 2):
            ab, nab = old[a] * old[b], new[a] * new[b]
            add(ab, nab, 2, f"{a}*{b}")
            add(old[a] + old[b], new[a] + new[b], 3, f"{a}+{b}")
            add(2 * ab, 2 * nab, 3.5, f"2*{a}*{b}")
            for c in keys:
                add(ab + old[c], nab + new[c], 4, f"{a}*{b}+{c}")
                add(2 * ab + old[c], 2 * nab + new[c], 4.5, f"2*{a}*{b}+{c}")
                add(old[c] * (old[a] + old[b]), new[c] * (new[a] + new[b]), 4, f"{c}*({a}+{b})")
                if ab % old[c] == 0 and nab % new[c] == 0:
                    add(ab // old[c], nab // new[c], 4, f"{a}*{b}/{c}")
                add(ab * old[c], nab * new[c], 5, f"{a}*{b}*{c}")
        self._cache[sig] = T
        return T

    def solve(self, t: TensorInfo):
        if _base(t.name) in self.pinned:
            return list(self.pinned[_base(t.name)]), ["pinned by referee"] * len(t.shape)
        m = LAYER_RE.match(t.name)
        layer = int(m.group(1)) if m else None
        T = self._table(layer)
        toks = set(re.split(r"[._]", t.name))
        shape, why = [], []
        for d in t.shape:
            cands = T.get(d)
            lr = self.learned.get(_base(t.name), {}).get(len(shape))
            if lr is not None and "=keep" in lr and not (lr - {"=keep"}):
                shape.append(d)
                why.append("keep (referee)")
                continue
            if not cands:
                shape.append(d)
                why.append("keep")
                continue
            best = {}
            for cost, nv, expr in cands:
                c = cost + _expr_penalty(expr, toks)
                if expr in self.learned.get(_base(t.name), {}).get(len(shape), ()):
                    c -= 100
                if nv not in best or c < best[nv][0]:
                    best[nv] = (c, expr)
            nv, (c, expr) = min(best.items(), key=lambda kv: (kv[1][0], kv[0]))
            shape.append(nv)
            why.append(expr + ("" if len(best) == 1 else f" (ambiguous: {sorted(best)})"))
        return shape, why


_NS_ALIASES = {"hyper_connection": {"hc"}, "expert": {"exps", "shexp", "exp", "gate_inp"},
               "ssm": {"ssm"}, "indexer": {"indexer"}, "ple": {"ple", "per_layer"},
               "engram": {"engram"}, "dspark": {"dspark"}}
_RARE = re.compile(r"(#len|top_k|used_count|block_size|window|context_length|markov|source_layer|"
                   r"token_id|_id$|candidate|sinkhorn|compressed_vocab|conv_kernel|ngram_size|"
                   r"heads_per_ngram|block_count|leading|nextn|interval)")


def _base(name: str) -> str:
    return LAYER_RE.sub("blk.N.", name)


def _expr_penalty(expr: str, toks: set) -> float:
    pen = 0.0
    for key in set(re.findall(r"[A-Za-z_][\w.#]*", expr)):
        if _RARE.search(key):
            pen += 2.0
        parts = key.split(".")
        for ns, al in _NS_ALIASES.items():
            if ns in parts[:-1] or (ns == "expert" and parts[-1].startswith("expert")):
                if toks & (al | {ns}):
                    pen -= 0.6
                else:
                    pen += 1.5
    return pen
