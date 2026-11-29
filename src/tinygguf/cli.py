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

from .build import build, fit_type
from .quants import type_name
from .referee import check, find_llama
from .layers import shrink_hash_tables, slice_layers
from .shrink import Plan, Solver, _ints, plan_hparams, ratio_candidates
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
            if "GGML_ASSERT" not in info:
                log("referee: llama.cpp rejects this file for a reason unrelated to the shrink "
                    "(often: the source GGUF needs a re-convert, or the referee's llama.cpp is too old). "
                    "Writing solver shapes as-is.")
                return None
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


def _solve_all(attempt, h, log):
    ok, plan, solver = attempt(())
    if ok is False:
        cands = ratio_candidates(h)
        for rk in [(k,) for k in cands] + list(itertools.combinations(cands, 2)):
            log(f"referee: retry with exact-ratio scaling for {', '.join(rk)}")
            ok, plan, solver = attempt(rk)
            if ok:
                break
        if not ok:
            log("referee: could not make the graph build; writing best effort (see messages above)")
            ok, plan, solver = attempt(())
    return plan, solver


def _fallbacks(h, solver):
    out = []
    for t in h.tensors:
        shape = solver.solve(t)[0]
        if fit_type(t.ggml_type, shape) != t.ggml_type:
            out.append(f"{t.name} {type_name(t.ggml_type)} row {shape[0]}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tinygguf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="hf://org/repo/file.gguf | hf://org/repo:QUANT | org/repo:QUANT | URL | local path")
    ap.add_argument("-o", "--out", help="output .gguf (default: ./<model>-tiny.gguf)")
    ap.add_argument("--embd", type=int, default=256, help="new embedding_length (default 256; K/I-quants need multiples of 256)")
    ap.add_argument("--experts", type=int, help="new expert_count (default 2x expert_used_count)")
    ap.add_argument("--min-heads", type=int, default=4, help="floor for scaled head/group counts (default 4)")
    ap.add_argument("--strict-types", action="store_true",
                    help="never change a tensor's quant type: double --embd until every row fits its block")
    ap.add_argument("--seed", type=int, default=0, help="weight seed (same seed -> identical file)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override an arch hparam, e.g. --set expert_count=8")
    ap.add_argument("--referee", metavar="LLAMA_SIMPLE", help="llama-simple binary or its dir (default: auto)")
    ap.add_argument("--no-referee", action="store_true", help="trust the solver only")
    ap.add_argument("--max-rounds", type=int, default=200)
    ap.add_argument("--speed", action="store_true",
                    help="speed-tuning model: every tensor at its REAL shape and quant type, only the first "
                         "layers (one of each layer kind). Time per layer x layers ~ the full model")
    ap.add_argument("--layers", type=int, default=2, help="with --speed: keep at least this many layers (default 2)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    log = (lambda *x: None) if a.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))

    t0 = time.time()
    name, h = load_model_header(a.model, log)
    out = Path(a.out or f"{_slug(name)}-{'speed' if a.speed else 'tiny'}.gguf")
    log(f"arch: {h.arch}  tensors: {len(h.tensors)}  header read in {time.time() - t0:.1f}s")
    if a.speed:
        return _speed(h, name, out, a, log, t0)
    by_name = {t.name: t for t in h.tensors}
    llama = None if a.no_referee else find_llama(a.referee)
    if llama:
        log(f"referee: {llama}")
    elif not a.no_referee:
        log("referee: llama-simple not found; using solver shapes only (see --referee)")

    def attempt(ratio_keys):
        plan = plan_hparams(h, embd, a.experts, _parse_set(a.set), a.min_heads, ratio_keys)
        solver = Solver(plan, h)
        ok = _referee_loop(h, plan, solver, by_name, llama, out, name, a, log) if llama else True
        return ok, plan, solver

    embd = a.embd
    while True:
        plan, solver = _solve_all(attempt, h, log)
        if not a.strict_types or embd >= 4096:
            break
        fb = _fallbacks(h, solver)
        if not fb:
            break
        log(f"strict-types: {len(fb)} tensor(s) would change type at embd={embd} ({fb[0]}); retrying with {embd * 2}")
        embd *= 2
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


def _speed(h, name, out, a, log, t0):
    """Real shapes, real types, fewer layers: nothing is solved, so nothing can drift from the source."""
    keep = slice_layers(h, a.layers, log)
    shrink_hash_tables(h, log=log)
    old = _ints(h)
    plan = Plan(old, {k: (list(v) if isinstance(v, list) else v) for k, v in old.items()}, keep, [])
    shapes = {t.name: list(t.shape) for t in h.tensors}
    llama = None if a.no_referee else find_llama(a.referee)
    if llama:
        build(h, plan, shapes, out, name, a.seed, log, fill=False)
        status, info = check(out, llama)
        log("referee: loads and runs" if status == "ok" else f"referee: {status}: {info}")
    info = build(h, plan, shapes, out, name, a.seed, log)
    log(f"wrote {out}  {keep} layers  {info['params'] / 1e6:.1f}M params  {info['bytes'] / 2**30:.2f} GiB  "
        f"{info['tensors']} tensors  {time.time() - t0:.0f}s")
    print(out)


if __name__ == "__main__":
    main()
