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
from tempfile import TemporaryDirectory

from .build import build, fit_type
from .quants import type_name
from .referee import check, find_llama
from .layers import shrink_hash_tables, slice_layers
from .shrink import Plan, Solver, _ints, plan_hparams, ratio_candidates
from .naming import local_name
from .rename import rename_local
from .source import merge_headers, resolve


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


def _fallbacks(h, shapes):
    out = []
    for t in h.tensors:
        shape = shapes[t.name]
        if fit_type(t.ggml_type, shape) != t.ggml_type:
            out.append(f"{t.name} {type_name(t.ggml_type)} row {shape[0]}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tinygguf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="*", help="hf://org/repo/file.gguf | hf://org/repo:QUANT | org/repo:QUANT | URL | local path")
    ap.add_argument("-o", "--out", help="output .gguf (default: ./<model>-tiny.gguf)")
    ap.add_argument("--out-dir", type=Path, help="directory for generated files")
    ap.add_argument("--batch", metavar="FILE", help="one model spec per line, or - for stdin")
    ap.add_argument("--auto-name", action="store_true", help="use the HF name and include speed depth and nonzero seed")
    ap.add_argument("--search-hf", action="store_true",
                    help="search HF by GGUF metadata on a cache miss, verify by SHA-256 (implies --auto-name)")
    ap.add_argument("--name-repo", action="append", default=[], metavar="OWNER/REPO[@REV]",
                    help="look up local files by SHA-256 in this HF repo (repeatable, implies --auto-name)")
    ap.add_argument("--rename", action="store_true", help="restore matched HF filenames in place instead of generating models")
    ap.add_argument("--dry-run", action="store_true", help="preview names without writing files")
    ap.add_argument("--embd", type=int, default=256, help="new embedding_length (default 256; K/I-quants need multiples of 256)")
    ap.add_argument("--experts", type=int, help="new expert_count (default 2x expert_used_count)")
    ap.add_argument("--min-heads", type=int, default=4, help="floor for scaled head/group counts (default 4)")
    ap.add_argument("--strict-types", action="store_true",
                    help="never change a tensor's quant type: retry up to width 4096, then fail if needed")
    ap.add_argument("--seed", type=int, default=0, help="weight seed (same seed -> identical file)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override an arch hparam, e.g. --set expert_count=8")
    ap.add_argument("--referee", metavar="LLAMA_SIMPLE", help="llama-simple binary or its dir (default: auto)")
    ap.add_argument("--no-referee", action="store_true", help="trust the solver only")
    ap.add_argument("--max-rounds", type=int, default=200)
    ap.add_argument("--speed", action="store_true",
                    help="speed-tuning model: every tensor at its REAL shape and quant type, only the first "
                         "layers covering every structural layer kind")
    ap.add_argument("--layers", type=int, default=2, help="with --speed: keep at least this many layers (default 2)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_intermixed_args(argv)
    a.auto_name = a.auto_name or a.search_hf or bool(a.name_repo)
    if a.batch:
        try:
            lines = sys.stdin if a.batch == "-" else Path(a.batch).read_text().splitlines()
        except OSError as exc:
            ap.error(str(exc))
        a.model.extend(line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#"))
    if not a.model:
        ap.error("provide at least one model or --batch FILE")
    if a.rename and (a.out or a.out_dir or a.speed):
        ap.error("--rename operates on existing local files, without -o, --out-dir or --speed")
    batch = bool(a.batch) or len(a.model) > 1 or Path(a.model[0]).expanduser().is_dir()
    if a.out and (batch or a.out_dir):
        ap.error("use --out-dir for batches, or -o for one model")
    if a.embd < 1 or a.layers < 1:
        ap.error("--embd and --layers must be positive")
    log = (lambda *x: None) if a.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))

    validate = not (a.no_referee or a.rename or a.dry_run)
    llama = find_llama(a.referee) if validate else None
    if validate and a.referee and not llama:
        ap.error(f"cannot find llama-simple at {a.referee}")
    if llama:
        log(f"referee: {llama}")
    elif validate:
        log("referee: llama-simple not found; skipping validation (see --referee)")

    # Resolve all input sets before any optional renames. A glob may include every shard.
    jobs = {}
    failed = False
    for spec in a.model:
        path = Path(spec).expanduser()
        inputs = sorted(path.rglob("*.gguf")) if path.is_dir() else [spec]
        if not inputs:
            print(f"{spec}: no GGUF files", file=sys.stderr)
            failed = True
        for item in inputs:
            try:
                if a.rename and not Path(item).expanduser().is_file():
                    raise ValueError("--rename requires existing local files")
                name, shards = resolve(str(item))
                jobs.setdefault(shards[0], (name, shards))
            except Exception as exc:
                print(f"{item}: {exc}", file=sys.stderr)
                failed = True

    outputs = set()
    inputs = {Path(s).parent.resolve() / Path(s).name for _, shards in jobs.values()
              for s in shards} if a.rename else set()
    for name, shards in jobs.values():
        try:
            if a.rename:
                canonical = local_name(shards, a.name_repo, log, require_match=True, search_hf=a.search_hf)
                for path in rename_local(shards, canonical, a.dry_run, reserved=outputs, inputs=inputs):
                    print(path)
            else:
                _generate(name, shards, a, log, llama, outputs, batch)
        except Exception as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


def _generate(name, shards, a, log, llama, outputs, batch):
    t0 = time.time()
    _, h = merge_headers(name, shards, log)
    log(f"arch: {h.arch}  tensors: {len(h.tensors)}  header read in {time.time() - t0:.1f}s")
    keep = slice_layers(h, a.layers, log) if a.speed else None
    if a.out:
        out = Path(a.out)
    else:
        label = name
        suffix = "speed" if a.speed else "tiny"
        if a.auto_name:
            if not shards[0].startswith(("https://", "http://")):
                label = local_name(shards, a.name_repo, log, search_hf=a.search_hf, header=h)
            if a.speed:
                suffix += f"-L{keep}"
            if a.seed:
                suffix += f"-seed{a.seed}"
        out = (a.out_dir or Path(".")) / f"{_slug(label)}-{suffix}.gguf"
    if out in outputs:
        raise ValueError(f"duplicate batch output {out} (use separate output directories)")
    outputs.add(out)
    if out.resolve() in (Path(s).resolve() for s in shards if not s.startswith(("https://", "http://"))):
        raise ValueError(f"output would replace the source {out}")
    protect = batch or (a.auto_name and not a.out)
    if protect and (out.exists() or out.is_symlink()):
        raise FileExistsError(f"output exists: {out}")
    if a.dry_run:
        print(out)
        return
    if a.out_dir:
        out.parent.mkdir(parents=True, exist_ok=True)
    # Never expose a sparse probe or a rejected model at the requested path.
    with TemporaryDirectory(dir=out.parent, prefix=".tinygguf-") as tmp:
        candidate = Path(tmp) / "candidate.gguf"
        if a.speed:
            info = _speed(h, name, candidate, a, log, llama)
        else:
            info = _tiny(h, name, candidate, a, log, llama)
        if protect:
            out.hardlink_to(candidate)  # fail if another job created this name
        else:
            candidate.replace(out)
    for c in info["type_changes"]:
        log(f"  type fallback {c}")
    log("types: " + ", ".join(f"{k}x{v}" for k, v in sorted(info["types"].items())))
    layers = f"{info['layers']} layers  " if a.speed else ""
    size = f"{info['bytes'] / 2**30:.2f} GiB" if a.speed else f"{info['bytes'] / 2**20:.1f} MiB"
    log(f"wrote {out}  {layers}{info['params'] / 1e6:.1f}M params  {size}  "
        f"{info['tensors']} tensors  {time.time() - t0:.0f}s")
    print(out)


def _tiny(h, name, out, a, log, llama):
    by_name = {t.name: t for t in h.tensors}

    def attempt(ratio_keys):
        plan = plan_hparams(h, embd, a.experts, _parse_set(a.set), a.min_heads, ratio_keys)
        solver = Solver(plan, h)
        ok = _referee_loop(h, plan, solver, by_name, llama, out, name, a, log) if llama else True
        return ok, plan, solver

    embd = a.embd
    while True:
        plan, solver = _solve_all(attempt, h, log)
        shapes = {t.name: solver.solve(t)[0] for t in h.tensors}
        fb = _fallbacks(h, shapes) if a.strict_types else []
        if not fb:
            break
        if embd >= 4096:
            raise ValueError(f"--strict-types: {len(fb)} tensor(s) still need a fallback at embd={embd} ({fb[0]})")
        wider = min(embd * 2, 4096)
        log(f"strict-types: {len(fb)} tensor(s) would change type at embd={embd} ({fb[0]}); retrying with {wider}")
        embd = wider
    for n in plan.notes:
        log(f"  hparam {n}")
    return build(h, plan, shapes, out, name, a.seed, log)


def _speed(h, name, out, a, log, llama):
    shrink_hash_tables(h, log=log)
    old = _ints(h)
    keep = h.get(h.arch + ".block_count")
    plan = Plan(old, old.copy(), keep, [])
    shapes = {t.name: list(t.shape) for t in h.tensors}
    fb = _fallbacks(h, shapes)
    if fb:
        raise ValueError(f"--speed requires the original quant types ({fb[0]})")
    info = build(h, plan, shapes, out, name, a.seed, log)
    if llama:
        status, detail = check(out, llama)
        if status != "ok":
            raise ValueError(f"referee rejected speed model ({status}): {detail or 'llama-simple failed'}")
        log("referee: loads and runs")
    info["layers"] = keep
    return info


if __name__ == "__main__":
    sys.exit(main())
