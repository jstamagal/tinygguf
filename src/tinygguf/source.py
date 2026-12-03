"""Resolve a model spec to GGUF shard URLs and read their headers remotely.

Accepted specs:
  hf://org/repo/path/file.gguf        (hf CLI style; first shard of a split is enough)
  hf://org/repo:QUANT  or org/repo:QUANT   (llama.cpp -hf style, e.g. :UD-Q2_K_XL)
  https://huggingface.co/org/repo/resolve/<rev>/file.gguf
  /local/path/file.gguf
"""
from __future__ import annotations

import io
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

from .gguf_io import Header, read_header

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    for p in (os.environ.get("HF_HOME"), "~/.cache/huggingface"):
        if p:
            f = Path(p).expanduser() / "token"
            if f.exists():
                return f.read_text().strip()
    return None


def _req(url: str, headers: dict | None = None):
    hdr = {"User-Agent": "tinygguf/0.1"}
    tok = _token()
    if tok and urllib.parse.urlparse(url).netloc.endswith("huggingface.co"):
        hdr["Authorization"] = f"Bearer {tok}"
    hdr.update(headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120)


def iter_hf_files(repo: str, rev: str = "main"):
    """Yield file entries (including LFS digests) across all tree pages."""
    url = f"{HF}/api/models/{repo}/tree/{urllib.parse.quote(rev, safe='')}?recursive=1"
    while url:
        with _req(url) as response:
            for entry in json.load(response):
                if entry["type"] == "file":
                    yield entry
            link = response.headers.get("Link", "")
        nxt = re.search(r'<([^>]+)>\s*;\s*rel="?next\b', link)
        url = urllib.parse.urljoin(url, nxt.group(1)) if nxt else None


def _list_files(repo: str, rev: str = "main") -> list[str]:
    return [entry["path"] for entry in iter_hf_files(repo, rev)]


def _expand_split(path: str) -> list[str]:
    m = SPLIT_RE.search(path)
    if not m:
        return [path]
    n = int(m.group(2))
    if not 1 <= int(m.group(1)) <= n:
        raise ValueError(f"invalid shard number in {path}")
    stem = path[: m.start()]
    return [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def resolve(spec: str) -> tuple[str, list[str]]:
    """Return (display name, list of shard locations: URLs or local paths)."""
    if os.path.exists(os.path.expanduser(spec)):
        p = os.path.abspath(os.path.expanduser(spec))
        shards = _expand_split(p)
        return Path(p).name, shards
    rev = "main"
    s = spec
    if s.startswith("https://") or s.startswith("http://"):
        m = re.match(r"https?://[^/]+/([^/]+/[^/]+)/(?:resolve|blob)/([^/]+)/(.+)$", s)
        if not m:
            raise ValueError(f"cannot parse URL {spec}")
        repo, rev = m.group(1), m.group(2)
        path = urllib.parse.unquote(m.group(3).split("?")[0].split("#")[0])
    else:
        s = s.removeprefix("hf://").removeprefix("models/")
        if "/" not in s or s.startswith(("/", "./", "../")):
            raise FileNotFoundError(spec)
        parts = s.split("/")
        repo_part = "/".join(parts[:2])
        path = "/".join(parts[2:])
        quant = None
        if ":" in repo_part:
            repo_part, quant = repo_part.split(":", 1)
        if "@" in repo_part:
            repo_part, rev = repo_part.split("@", 1)
        repo = repo_part
        if not path:
            files = [f for f in _list_files(repo, rev) if f.endswith(".gguf")]
            cands = [f for f in files if "mmproj" not in f.lower() and not Path(f).name.startswith("mtp-")]
            if quant:
                q = quant.lower()
                cands = [f for f in cands if re.search(rf"(^|[-_./]){re.escape(q)}([-_./]|$)", f.lower())]
            if not cands:
                raise ValueError(f"no GGUF matching {quant!r} in {repo}; have: {sorted(files)[:40]}")
            firsts = sorted({SPLIT_RE.sub("-00001-of-\\2.gguf", f) for f in cands})
            if len(firsts) > 1:
                raise ValueError(f"ambiguous quant {quant!r} in {repo}: {firsts}")
            path = firsts[0]
    shards = _expand_split(path)
    base = f"{HF}/{repo}/resolve/{rev}/"
    return f"{repo}/{path}", [base + urllib.parse.quote(p) for p in shards]


class _RangeFile(io.RawIOBase):
    """Sequential reader over HTTP range requests, fetched in growing chunks."""

    def __init__(self, url: str, chunk: int = 4 << 20):
        self.url, self.pos, self.chunk = url, 0, chunk
        self.buf, self.buf_start = b"", 0

    def readable(self):
        return True

    def _fill(self, need_end: int):
        while self.buf_start + len(self.buf) < need_end:
            start = self.buf_start + len(self.buf)
            end = start + max(self.chunk, need_end - start) - 1
            with _req(self.url, {"Range": f"bytes={start}-{end}"}) as r:
                if start and r.status != 206:
                    raise OSError("server ignored the GGUF byte range")
                data = r.read(end - start + 1)
            if not data:
                raise EOFError(self.url)
            self.buf += data
            self.chunk = min(self.chunk * 2, 64 << 20)

    def read(self, n=-1):
        self._fill(self.pos + n)
        off = self.pos - self.buf_start
        b = self.buf[off: off + n]
        self.pos += len(b)
        return b


def read_remote_header(loc: str) -> Header:
    if loc.startswith("http"):
        return read_header(_RangeFile(loc))
    with open(loc, "rb") as f:
        return read_header(io.BufferedReader(f, 1 << 20))


def load_model_header(spec: str, log=print) -> tuple[str, Header]:
    """Read every shard's header and merge into one Header (shard 1 holds the metadata)."""
    return merge_headers(*resolve(spec), log=log)


def merge_headers(name: str, shards: list[str], log=print) -> tuple[str, Header]:
    log(f"source: {name} ({len(shards)} shard{'s' if len(shards) > 1 else ''})")
    merged = None
    for i, loc in enumerate(shards):
        h = read_remote_header(loc)
        if merged is None:
            merged = h
        else:
            merged.tensors.extend(h.tensors)
    count = merged.get("split.count", len(shards))
    if count != len(shards):
        raise ValueError(f"header declares {count} shards, found {len(shards)}. Pass a numbered GGUF path")
    for k in [k for k in merged.kvs if k.startswith("split.")]:
        del merged.kvs[k]
    return name, merged
