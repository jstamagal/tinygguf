"""GGUF header read/write. Pure Python, no llama.cpp. Reads only the header
(metadata + tensor infos), so remote files are fetched with HTTP range requests."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF value types
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, \
    T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(13)
_SCALAR = {T_UINT8: "B", T_INT8: "b", T_UINT16: "H", T_INT16: "h", T_UINT32: "I",
           T_INT32: "i", T_FLOAT32: "f", T_BOOL: "?", T_UINT64: "Q", T_INT64: "q",
           T_FLOAT64: "d"}
INT_TYPES = {T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_UINT64, T_INT64}


@dataclass
class KV:
    key: str
    vtype: int
    value: Any
    atype: int | None = None  # element type when vtype == T_ARRAY


@dataclass
class TensorInfo:
    name: str
    shape: list[int]          # ggml order: ne0 (row length) first
    ggml_type: int
    offset: int = 0           # relative to data section start

    @property
    def nelements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class Header:
    version: int
    kvs: dict[str, KV] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    header_size: int = 0      # bytes up to (not including) alignment padding

    def get(self, key, default=None):
        kv = self.kvs.get(key)
        return default if kv is None else kv.value

    @property
    def arch(self) -> str:
        return self.get("general.architecture")

    @property
    def alignment(self) -> int:
        return int(self.get("general.alignment", 32))


class _Reader:
    def __init__(self, f: BinaryIO):
        self.f = f
        self.pos = 0

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"short read at {self.pos}: wanted {n}, got {len(b)}")
        self.pos += n
        return b

    def unpack(self, fmt: str):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self) -> str:
        n = self.unpack("Q")
        return self.read(n).decode("utf-8", errors="surrogateescape")

    def value(self, vtype: int):
        if vtype in _SCALAR:
            return self.unpack(_SCALAR[vtype])
        if vtype == T_STRING:
            return self.string()
        raise ValueError(f"bad value type {vtype}")

    def array(self):
        atype = self.unpack("I")
        n = self.unpack("Q")
        if atype in _SCALAR:
            fmt = _SCALAR[atype]
            sz = struct.calcsize(fmt)
            raw = self.read(sz * n)
            return atype, list(struct.unpack(f"<{n}{fmt}", raw))
        if atype == T_STRING:
            return atype, [self.string() for _ in range(n)]
        if atype == T_ARRAY:
            out = []
            for _ in range(n):
                out.append(self.array())
            return atype, out
        raise ValueError(f"bad array type {atype}")


def read_header(f: BinaryIO) -> Header:
    r = _Reader(f)
    if r.read(4) != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version = r.unpack("I")
    n_tensors = r.unpack("Q")
    n_kv = r.unpack("Q")
    h = Header(version=version)
    for _ in range(n_kv):
        key = r.string()
        vtype = r.unpack("I")
        if vtype == T_ARRAY:
            atype, val = r.array()
            h.kvs[key] = KV(key, vtype, val, atype)
        else:
            h.kvs[key] = KV(key, vtype, r.value(vtype))
    for _ in range(n_tensors):
        name = r.string()
        nd = r.unpack("I")
        shape = [r.unpack("Q") for _ in range(nd)]
        t = r.unpack("I")
        off = r.unpack("Q")
        h.tensors.append(TensorInfo(name, shape, t, off))
    h.header_size = r.pos
    return h


# ---------------------------------------------------------------- writing

def _w_str(out: list, s: str):
    b = s.encode("utf-8", errors="surrogateescape")
    out.append(struct.pack("<Q", len(b)))
    out.append(b)


def _w_val(out: list, vtype: int, v):
    if vtype in _SCALAR:
        out.append(struct.pack("<" + _SCALAR[vtype], v))
    elif vtype == T_STRING:
        _w_str(out, v)
    else:
        raise ValueError(vtype)


def _w_arr(out: list, atype: int, vals):
    out.append(struct.pack("<IQ", atype, len(vals)))
    if atype in _SCALAR:
        out.append(struct.pack(f"<{len(vals)}{_SCALAR[atype]}", *vals))
    elif atype == T_STRING:
        for s in vals:
            _w_str(out, s)
    elif atype == T_ARRAY:
        for sub_t, sub_v in vals:
            _w_arr(out, sub_t, sub_v)


def encode_header(h: Header) -> bytes:
    out: list[bytes] = [GGUF_MAGIC, struct.pack("<IQQ", 3, len(h.tensors), len(h.kvs))]
    for kv in h.kvs.values():
        _w_str(out, kv.key)
        out.append(struct.pack("<I", kv.vtype))
        if kv.vtype == T_ARRAY:
            _w_arr(out, kv.atype, kv.value)
        else:
            _w_val(out, kv.vtype, kv.value)
    for t in h.tensors:
        _w_str(out, t.name)
        out.append(struct.pack("<I", len(t.shape)))
        out.append(struct.pack(f"<{len(t.shape)}Q", *t.shape))
        out.append(struct.pack("<IQ", t.ggml_type, t.offset))
    return b"".join(out)
