"""tinygguf: tiny random-weight GGUF with the architecture and per-tensor quant
types of any GGUF (local or Hugging Face)."""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

from .build import build
from .quants import type_name
from .referee import check, find_llama
from .shrink import Solver, plan_hparams, ratio_candidates
from .source import load_model_header


def _slug(name: str) -> str:
    stem = Path(name).name
    stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", stem).removesuffix(".gguf")
    return stem


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        v = v.strip()
        out[k] = json.loads(v) if v[:1] in "[0123456789-" else v
    return out


def _referee_loop(h, plan, solver, by_name, llama, out, name, a, log) -> bool:
    """Fix shapes until llama.cpp loads the model and builds its graph. True on success."""
    seen_fix, seen_pin = set(), set()
    for rnd in range(a.max_rounds):
        build(h, plan, {t.name: solver.solve(t)[0] for t in h.tensors}, out, name, a.seed, log, fill=False)
        status, info = check(out, llama)
        if status == "ok":
            log(f"referee: model loads and runs after {rnd} fix(es)")
            return True
        if status == "error":
            log(f"referee: not a shape error:\n    " + info.replace("\n", "\n    "))
            return False
        tname, exp = info
        t = by_name[tname]
        while len(exp) > 1 and exp[-1] == 1:
            exp = exp[:-1]
        if len(exp) > len(t.shape):  # ALLOW_RESHAPE tensors: same elements, fewer dims
            tail = 1
            for d in exp[len(t.shape) - 1:]:
                tail *= d
            exp = exp[: len(t.shape) - 1] + [tail]
        exp = exp + [1] * (len(t.shape) - len(exp))
        log(f"  fix {tname}: {solver.solve(t)[0]} -> {exp}")
        key = (tname, tuple(exp))
        if key in seen_pin:
            log(f"referee: {tname} still rejected after pinning")
            return False
        if key in seen_fix:
            seen_pin.add(key)
            solver.pin(t, exp)
        else:
            seen_fix.add(key)
            solver.learn(t, exp)
            if solver.solve(t)[0] != exp:
                solver.pin(t, exp)
    log("referee: round limit hit")
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tinygguf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="hf://org/repo/file.gguf | hf://org/repo:QUANT | org/repo:QUANT | URL | local path")
    ap.add_argument("-o", "--out", help="output .gguf (default: ./<model>-tiny.gguf)")
    ap.add_argument("--embd", type=int, default=256, help="new embedding_length (default 256; K/I-quants need multiples of 256)")
    ap.add_argument("--experts", type=int, help="new expert_count (default 2x expert_used_count)")
    ap.add_argument("--min-heads", type=int, default=4, help="floor for scaled head/group counts (default 4)")
    ap.add_argument("--seed", type=int, default=0, help="weight seed (same seed -> identical file)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override an arch hparam, e.g. --set expert_count=8")
    ap.add_argument("--referee", metavar="LLAMA_SIMPLE", help="llama-simple binary or its dir (default: auto)")
    ap.add_argument("--no-referee", action="store_true", help="trust the solver only")
    ap.add_argument("--max-rounds", type=int, default=200)
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    log = (lambda *x: None) if a.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))

    t0 = time.time()
    name, h = load_model_header(a.model, log)
    out = Path(a.out or f"{_slug(name)}-tiny.gguf")
    log(f"arch: {h.arch}  tensors: {len(h.tensors)}  header read in {time.time() - t0:.1f}s")
    by_name = {t.name: t for t in h.tensors}
    llama = None if a.no_referee else find_llama(a.referee)
    if llama:
        log(f"referee: {llama}")
    elif not a.no_referee:
        log("referee: llama-simple not found; using solver shapes only (see --referee)")

    def attempt(ratio_keys):
        plan = plan_hparams(h, a.embd, a.experts, _parse_set(a.set), a.min_heads, ratio_keys)
        solver = Solver(plan, h)
        ok = _referee_loop(h, plan, solver, by_name, llama, out, name, a, log) if llama else True
        return ok, plan, solver

    ok, plan, solver = attempt(())
    if not ok:
        cands = ratio_candidates(h)
        tried = [(k,) for k in cands] + [c for c in itertools.combinations(cands, 2)]
        for rk in tried:
            log(f"referee: retry with exact-ratio scaling for {', '.join(rk)}")
            ok, plan, solver = attempt(rk)
            if ok:
                break
        if not ok:
            log("referee: could not make the graph build; writing best effort (check notes above)")
            ok, plan, solver = attempt(())
    for n in plan.notes:
        log(f"  hparam {n}")

    def shapes():
        return {t.name: solver.solve(t)[0] for t in h.tensors}

    info = build(h, plan, shapes(), out, name, a.seed, log)
    for c in info["type_changes"]:
        log(f"  type fallback {c}")
    types = {}
    for t in h.tensors:
        types[type_name(t.ggml_type)] = types.get(type_name(t.ggml_type), 0) + 1
    log(f"types: {', '.join(f'{k}x{v}' for k, v in sorted(types.items()))}")
    log(f"wrote {out}  {info['params'] / 1e6:.1f}M params  {info['bytes'] / 2**20:.1f} MiB  "
        f"{info['tensors']} tensors  {time.time() - t0:.0f}s")
    print(out)


if __name__ == "__main__":
    main()
