"""Recover a local GGUF's filename from HF snapshot links or a repo's LFS metadata."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from functools import cache
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode

from . import source
from .source import iter_hf_files


def _hub() -> Path:
    home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    hub = Path(os.environ.get("HF_HOME", home)) / "hub"
    return Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or hub).expanduser()


def _blob_id(path: Path) -> str | None:
    if path.parent.name == "blobs" and re.fullmatch(r"[a-fA-F0-9]{64}", path.name):
        return path.name.lower()
    return None


@cache
def _snapshots(hub: Path):
    """Index filenames without opening any weights. HF snapshot links point to LFS object IDs."""
    index = defaultdict(lambda: defaultdict(set))
    for path in hub.glob("models--*/snapshots/*/**/*.gguf"):
        try:
            blob = path.resolve(strict=True)
            oid = _blob_id(blob)
            if oid:
                index[blob.stat().st_size][oid].add(path.name)
        except (FileNotFoundError, PermissionError):
            continue
    return index


@cache
def _repo_files(spec: str):
    repo, _, rev = spec.removeprefix("hf://").partition("@")
    index = defaultdict(lambda: defaultdict(set))
    for entry in iter_hf_files(repo, rev or "main"):
        lfs = entry.get("lfs") or {}
        oid = lfs.get("oid") or lfs.get("sha256")
        if oid and entry["path"].lower().endswith(".gguf"):
            size = lfs.get("size", entry.get("size"))
            index[size][oid.lower()].add(Path(entry["path"]).name)
    return index


@cache
def _search(query: str) -> list[str]:
    params = urlencode(dict(search=query, filter="gguf", limit=12))
    with source._req(f"{source.HF}/api/models?{params}") as response:
        return [model["id"] for model in json.load(response)]


def _candidates(header, log):
    # Names only narrow the search. Require a matching LFS digest before using a filename.
    repos = []
    for key in ("general.repo_url", "general.source.repo_url", "general.url"):
        match = re.match(r"https?://huggingface[.]co/([\w.-]+/[\w.-]+)", header.get(key, ""))
        if match:
            repos.append(match[1])
    query = header.get("general.name") or header.get("general.basename")
    if query:
        query = "-".join(query.split())
        log(f"naming: searching Hugging Face for {query!r}")
        repos.extend(_search(query))
    for repo in dict.fromkeys(repos):
        try:
            yield _repo_files(repo)
        except HTTPError as exc:
            if exc.code not in (401, 403, 404):
                raise
            log(f"naming: skipping {repo} (HTTP {exc.code})")


def local_name(paths: list[str], repos: list[str], log=print, require_match: bool = False,
               search_hf: bool = False, header=None) -> str:
    """Use one shard as a naming hint, never as proof that the whole model matches.

    Snapshot paths already carry a name. Otherwise search the specified repos
    or, by default, the local HF cache. Only hash a file if a size matches.
    """
    first = Path(paths[0])
    # A friendly link may point to a snapshot outside the default hub.
    # Resolving the final link would discard the snapshot filename.
    target = first
    for _ in range(40):
        target = target.parent.resolve() / target.name
        if target.suffix.lower() == ".gguf" and any(
            p.name == "snapshots" and p.parent.name.startswith("models--") for p in target.parents
        ):
            return target.name
        if not target.is_symlink():
            break
        target = target.parent / target.readlink()

    part, shard = min(enumerate(map(Path, paths), 1), key=lambda item: item[1].stat().st_size)
    size = shard.stat().st_size
    indexes = [_repo_files(repo) for repo in repos] if repos else [_snapshots(_hub())]
    oid = _blob_id(shard.resolve())

    def matches(trees):
        nonlocal oid
        names = set()
        for index in trees:
            if size not in index:
                continue
            if oid is None:
                log(f"naming: hashing {shard} ({size} bytes)")
                with shard.open("rb") as f:
                    oid = hashlib.file_digest(f, "sha256").hexdigest()
            names.update(index[size].get(oid, ()))
        return names

    names = matches(indexes)
    if not names and search_hf and not repos:
        if header is None:
            header = source.read_remote_header(str(first))
        names = matches(_candidates(header, log))
    if len(paths) > 1:
        # A digest matching a different position must never label a whole set.
        names = {n for n in names if n.endswith(f"-{part:05d}-of-{len(paths):05d}.gguf")}
    if len(names) == 1:
        return names.pop()
    reason = f"ambiguous names {sorted(names)}" if names else "no matching Hugging Face filename"
    if require_match:
        raise ValueError(f"{first}: {reason}")
    log(f"naming: {reason}, keeping {first.name}")
    return first.name
