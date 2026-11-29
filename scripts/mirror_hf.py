#!/usr/bin/env python3
"""Mirror the LLMs in a Hugging Face "friendly view" tree (owner/repo/file.gguf,
default ~/.cache/huggingface/models) as tiny GGUFs under models/, same layout.

  .venv/bin/python scripts/mirror_hf.py --list        # show keep/skip table only
  .venv/bin/python scripts/mirror_hf.py -j 8          # build + verify the kept ones

Kept: a GGUF is an LLM when its header says general.type == model, it has a
tokenizer and token_embd.weight, and its blk.N tensors start at 0 and cover
block_count. This drops mmproj/clip, LoRA adapters, imatrices, dflash/dspark
drafters, standalone MTP heads (blk.N only at the tail), diffusion and other
tokenizer-less models. A few LLM-shaped files that serve a non-LLM pipeline
(diffusion text encoders) are dropped by the local exclude list (see EXCLUDE_FILE).

Splits are merged into one file named without the -0000N-of-0000M suffix.
Each build goes to a temp name and is only renamed into place after it runs in
llama.cpp and gives identical greedy output twice. MANIFEST.tsv records every
source: OK, FAIL, or SKIP with the reason."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tinygguf.source import load_model_header  # noqa: E402

SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
# relpath regex -> reason, for LLM-shaped files that are not used as chat/completion
# LLMs (e.g. diffusion text encoders). Local and gitignored: scripts/mirror-exclude.tsv,
# one "regex<TAB>reason" per line.
EXCLUDE_FILE = Path(__file__).resolve().parent / "mirror-exclude.tsv"
EXCLUDE = {}
if EXCLUDE_FILE.exists():
    for _line in EXCLUDE_FILE.read_text().splitlines():
        if _line.strip() and not _line.startswith("#"):
            _rx, _, _why = _line.partition("\t")
            EXCLUDE[_rx] = _why or "excluded"
LLAMA = Path(os.environ.get("TINYGGUF_LLAMA_BIN", "~/Repos/llama.cpp/build-cpu/bin")).expanduser()


def classify(path: Path, rel: str) -> str | None:
    """None if this is an LLM to mirror, else the reason to skip it."""
    for rx, why in EXCLUDE.items():
        if re.search(rx, rel):
            return f"excluded: {why}"
    if not path.is_file():  # broken symlink; never let it fall through to an hf:// lookup
        return "broken symlink (blob not downloaded)"
    try:
        _, h = load_model_header(str(path), log=lambda *a: None)
    except FileNotFoundError as e:
        return f"missing shard: {Path(e.filename).name}"
    except Exception as e:  # noqa: BLE001
        return f"unreadable: {e!r}"[:120]
    a = h.arch
    gtype = h.get("general.type")
    if gtype not in (None, "model"):
        return f"general.type={gtype}"
    if not a:
        return "no general.architecture (not a llama.cpp model)"
    if "tokenizer.ggml.model" not in h.kvs:
        return f"{a}: no tokenizer"
    names = {t.name for t in h.tensors}
    if "token_embd.weight" not in names:
        return f"{a}: no token_embd.weight (drafter / head only)"
    blks = {int(m.group(1)) for n in names if (m := re.match(r"blk\.(\d+)\.", n))}
    nb = h.get(f"{a}.block_count")
    if blks and (min(blks) != 0 or (nb and len(blks) < int(nb) // 2)):
        return f"{a}: only blk.{min(blks)}..{max(blks)} of {nb} (MTP/draft head)"
    return None


def scan(src: Path):
    for p in sorted(src.rglob("*.gguf")):
        if p.is_dir():
            continue
        rel = p.relative_to(src).as_posix()
        m = SPLIT_RE.search(rel)
        if m and m.group(1) != "00001":
            continue
        out_rel = SPLIT_RE.sub(".gguf", rel) if m else rel
        yield p, rel, out_rel


def _greedy(f: Path) -> str:
    r = subprocess.run([str(LLAMA / "llama-completion"), "-m", str(f), "-p", "The quick brown fox",
                        "-n", "16", "--temp", "0", "-no-cnv", "-t", "4", "-c", "512"],
                       capture_output=True, timeout=600, env=dict(os.environ, LLAMA_ARG_N_GPU_LAYERS="0"))
    if r.returncode == 0 and r.stdout.strip():
        return hashlib.md5(r.stdout).hexdigest()
    with open(f.with_name(f.name.replace(".tmp.gguf", ".log")), "ab") as lf:
        lf.write(b"\n--- llama-completion rc=%d ---\n" % r.returncode + r.stderr[-3000:])
    return ""


def build_one(p: Path, rel: str, out: Path, extra: list[str]) -> tuple[str, str]:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp.gguf")
    log = out.with_name(f".{out.name}.log")
    t0 = time.time()
    with open(log, "w") as lf:
        r = subprocess.run([str(ROOT / ".venv/bin/tinygguf"), str(p), "-o", str(tmp), *extra],
                           stdout=lf, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        tail = text.strip().splitlines()[-1:] or ["?"]
        return "FAIL", f"build: {tail[0][:160]}  (log {log.relative_to(ROOT)})"
    a, b = _greedy(tmp), _greedy(tmp)
    if not a or a != b:
        tmp.unlink(missing_ok=True)
        if "unrelated to the shrink" in text:
            return "FAIL", f"source itself is rejected by this llama.cpp (stale conversion?)  (log {log.relative_to(ROOT)})"
        return "FAIL", f"run: {'no output' if not a else 'nondeterministic'}  (log {log.relative_to(ROOT)})"
    tmp.rename(out)
    log.unlink()
    fb = len(re.findall(r"^  type fallback", text, re.M))
    m = re.search(r"wrote \S+\s+(.*?)\s+\d+ tensors", text)
    best = " best-effort-shapes" if "best effort" in text or "as-is" in text else ""
    return "OK", f"{m.group(1) if m else ''}  {fb} type fallback(s){best}  {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="~/.cache/huggingface/models")
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("-j", "--jobs", type=int, default=6)
    ap.add_argument("--list", action="store_true", help="print the keep/skip table and stop")
    ap.add_argument("--only", help="regex on relpath: build only matching sources")
    ap.add_argument("--force", action="store_true", help="rebuild outputs that already exist")
    ap.add_argument("extra", nargs="*", help="extra tinygguf args (after --)")
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.out).expanduser()

    rows, todo = [], []
    for p, rel, out_rel in scan(src):
        why = classify(p, rel)
        if why:
            rows.append(("SKIP", rel, why))
        elif a.only and not re.search(a.only, rel):
            continue
        elif (dst / out_rel).exists() and not a.force:
            rows.append(("OK", rel, "exists"))
        else:
            todo.append((p, rel, dst / out_rel))
    for st, rel, why in rows:
        print(f"{st:5} {rel}  -- {why}")
    for _, rel, out in todo:
        print(f"BUILD {rel}  -> {out.relative_to(dst)}")
    print(f"{len(todo)} to build, {sum(r[0] == 'SKIP' for r in rows)} skipped, "
          f"{sum(r[0] == 'OK' for r in rows)} already built", flush=True)
    if a.list:
        return

    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(build_one, p, rel, out, a.extra): rel for p, rel, out in todo}
        for f in cf.as_completed(futs):
            st, msg = f.result()
            rows.append((st, futs[f], msg))
            print(f"{st:5} {futs[f]}  {msg}", flush=True)

    man = dst / "MANIFEST.tsv"
    old = {}
    if man.exists():
        for line in man.read_text().splitlines()[1:]:
            st, rel, msg = (line.split("\t") + ["", ""])[:3]
            old[rel] = (st, rel, msg)
    for r in rows:
        if not (r[2] == "exists" and r[1] in old):
            old[r[1]] = r
    man.write_text("status\tsource\tnote\n" + "".join("\t".join(r) + "\n" for r in sorted(old.values(), key=lambda r: r[1])))
    n = {s: sum(r[0] == s for r in old.values()) for s in ("OK", "FAIL", "SKIP")}
    print(f"\n{n['OK']} OK, {n['FAIL']} FAIL, {n['SKIP']} SKIP  -> {man}")


if __name__ == "__main__":
    main()
