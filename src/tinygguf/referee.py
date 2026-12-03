"""Optional shape referee: llama.cpp's model loader.

A GGUF does not say how tensor dims derive from hparams; the engine does. We
write a sparse (header-only) candidate file, let llama.cpp load it, and parse
`tensor 'X' has wrong shape; expected A, B, ...`. The solver then learns the
expression for that tensor kind and the loop repeats until the model loads."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

WRONG = re.compile(r"tensor '([^']+)' has wrong shape; expected ([\d,\s]+), got ([\d,\s]+)")
CANDIDATES = [
    os.environ.get("TINYGGUF_LLAMA_BIN", ""),
    "~/Repos/llama.cpp/build-cpu/bin",
    "~/Repos/llama.cpp/build/bin",
]


def find_llama(explicit: str | None = None) -> Path | None:
    for d in ([explicit] if explicit else []) + CANDIDATES:
        if d:
            p = Path(d).expanduser()
            if p.is_file():
                return p
            if (p / "llama-simple").exists():
                return p / "llama-simple"
    if explicit:
        return None
    w = shutil.which("llama-simple")
    return Path(w) if w else None


def check(model: Path, llama_simple: Path, timeout: int = 300) -> tuple[str, object]:
    """Return ('ok', None) | ('shape', (name, expected)) | ('error', text)."""
    env = dict(os.environ, LLAMA_ARG_N_GPU_LAYERS="0")
    r = subprocess.run([str(llama_simple), "-m", str(model), "-n", "1", "hi"],
                       capture_output=True, text=True, errors="replace", timeout=timeout, env=env)
    out = r.stdout + r.stderr
    m = WRONG.search(out)
    if m:
        exp = [int(x) for x in m.group(2).replace(" ", "").split(",") if x]
        return "shape", (m.group(1), exp)
    if r.returncode == 0:
        return "ok", None
    err = [l for l in out.splitlines() if re.search(r"error|failed|missing|wrong|assert|exception|abort", l, re.I)
           and not l.startswith("#")]
    return "error", "\n".join(err[-8:]) or out[-1500:]
