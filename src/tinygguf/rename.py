"""Restore matched Hugging Face filenames on local GGUF files."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .source import SPLIT_RE


def rename_local(paths: list[str], canonical: str, dry_run: bool, *, reserved=None, inputs=()) -> list[Path]:
    """Rename ordered shards in place, leaving managed cache entries alone."""
    src = [Path(p).expanduser() for p in paths]
    if not src or len(set(src)) != len(src):
        raise ValueError("expected distinct local files")
    name = Path(canonical).name
    if not name.lower().endswith(".gguf"):
        raise ValueError(f"expected a GGUF filename, got {canonical!r}")
    match = SPLIT_RE.search(name)
    if match and not 1 <= int(match[1]) <= int(match[2]):
        raise ValueError(f"invalid shard number in {name}")
    names = [name]
    if len(src) > 1:
        if not match or int(match[2]) != len(src):
            raise ValueError(f"{name} does not match the {len(src)} local shards")
        stem = name[:match.start()]
        names = [f"{stem}-{i:05d}-of-{len(src):05d}.gguf" for i in range(1, len(src) + 1)]

    dst = [p.with_name(n) for p, n in zip(src, names)]
    moves = []
    for old, new in zip(src, dst):
        if not old.is_file():
            raise ValueError(f"expected a local file: {old}")
        if old == new:
            continue
        # Resolve parent aliases, never follow the final symlink into the cache.
        parts = old.parent.resolve().parts
        if any(a.startswith("models--") and b in ("blobs", "snapshots")
               for a, b in zip(parts, parts[1:])):
            raise ValueError(f"cannot rename a managed Hugging Face cache entry: {old}")
        if old.is_symlink():
            target = old.parent / old.readlink()
            if target.parent.resolve() / target.name in inputs:
                raise ValueError(f"link target is also in this batch: {old}")
        if os.path.lexists(new) or (reserved is not None and new in reserved):
            raise FileExistsError(f"destination already exists: {new}")
        moves.append((old, new))

    if reserved is not None:
        reserved.update(dst)
    for old, new in moves:
        print(f"{old} -> {new}", file=sys.stderr)
    if dry_run:
        return dst

    # link() refuses collisions even after preflight. Publish all names before
    # removing any original, so a failed link leaves the complete input intact.
    created = []
    try:
        for old, new in moves:
            os.link(old, new, follow_symlinks=False)
            created.append((old, new))
    except OSError:
        for old, new in created:
            if os.path.samestat(old.lstat(), new.lstat()):
                new.unlink()
        raise
    for old, new in created:
        if not os.path.samestat(old.lstat(), new.lstat()):
            raise OSError(f"file changed during rename: {old}")
        old.unlink()
    return dst
