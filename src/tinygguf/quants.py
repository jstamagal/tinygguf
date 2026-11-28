"""Random-but-valid tensor data for every ggml type.

Every bit pattern of a quant block is a legal weight, so blocks are seeded random
bytes. Only the float scale fields are overwritten with small finite values so the
weights stay in a sane range (no inf/NaN, garbage in -> same garbage out)."""
from __future__ import annotations

import math

import numpy as np

# type id: (name, block_size, type_size)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}
NAME_TO_ID = {v[0]: k for k, v in TYPES.items()}

# fp16 scale fields: type id -> [(byte offset, value)]; value sized so |w| ~ 0.01-0.05
_F16_FIELDS = {
    2: [(0, 0.006)], 3: [(0, 0.006), (2, -0.045)], 6: [(0, 0.003)],
    7: [(0, 0.003), (2, -0.045)], 8: [(0, 0.0004)], 9: [(0, 0.0004), (2, 0.0)],
    10: [(80, 0.002), (82, 0.002)], 11: [(108, 0.0005)],
    12: [(0, 0.0001), (2, 0.0005)], 13: [(0, 0.00005), (2, 0.0005)], 14: [(208, 0.00001)],
    16: [(0, 0.0003)], 17: [(0, 0.0003)], 18: [(0, 0.0002)], 19: [(0, 0.003)],
    20: [(0, 0.0004)], 21: [(0, 0.0003)], 22: [(0, 0.0003)], 23: [(0, 0.00001)],
    34: [(52, 0.03)], 35: [(64, 0.03)], 41: [(0, 0.03)], 42: [(0, 0.02)],
}


def type_name(t: int) -> str:
    return TYPES[t][0] if t in TYPES else f"type{t}"


def row_bytes(t: int, ne0: int) -> int:
    _, bs, ts = TYPES[t]
    if ne0 % bs:
        raise ValueError(f"{type_name(t)} needs row length % {bs} == 0, got {ne0}")
    return ne0 // bs * ts


def nbytes(t: int, shape: list[int]) -> int:
    n = row_bytes(t, shape[0])
    for d in shape[1:]:
        n *= d
    return n


def _f16_bits(v: float) -> int:
    return int(np.array(v, dtype=np.float16).view(np.uint16))


def random_tensor(t: int, shape: list[int], rng: np.random.Generator, kind: str = "weight",
                  std: float = 0.03) -> bytes:
    """kind: 'weight' (~N(0,std)), 'norm' (~1.0), 'neg' (negative, e.g. ssm_a)."""
    mult = std / 0.03 if kind == "weight" else 1.0
    if t not in TYPES:
        raise ValueError(f"unsupported ggml type {t}")
    name, bs, ts = TYPES[t]
    n = int(np.prod(shape)) if shape else 1
    if bs == 1:  # plain element types
        if name in ("F32", "F16", "BF16", "F64"):
            if kind == "norm":
                x = 1.0 + rng.standard_normal(n, dtype=np.float32) * 0.02
            elif kind == "neg":
                x = -(0.5 + rng.random(n, dtype=np.float32))
            else:
                x = rng.standard_normal(n, dtype=np.float32) * std
            if name == "F32":
                return x.astype("<f4").tobytes()
            if name == "F16":
                return x.astype("<f2").tobytes()
            if name == "F64":
                return x.astype("<f8").tobytes()
            return (x.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        if name == "F8_E4M3":  # sign | exp 1..4 | mantissa: magnitudes 2^-6..2^-3, never NaN
            b = rng.integers(0, 256, n, dtype=np.uint8)
            e = rng.integers(1, 5, n, dtype=np.uint8)
            return ((b & 0x87) | (e << 3)).astype(np.uint8).tobytes()
        dt = {"I8": "<i1", "I16": "<i2", "I32": "<i4", "I64": "<i8"}[name]
        return rng.integers(-8, 8, n).astype(dt).tobytes()

    nblocks = n // bs
    raw = rng.integers(0, 256, (nblocks, ts), dtype=np.uint8)
    for off, val in _F16_FIELDS.get(t, []):
        jitter = 1.0 + 0.25 * rng.standard_normal(nblocks)
        bits = np.array(val * mult * jitter, dtype=np.float16).view(np.uint16)
        raw[:, off] = bits & 0xFF
        raw[:, off + 1] = bits >> 8
    if name == "Q8_K":  # f32 d at 0
        raw[:, 0:4] = np.frombuffer(np.full(nblocks, 1e-4, "<f4").tobytes(), np.uint8).reshape(nblocks, 4)
    elif name == "IQ1_M":  # fp16 scale is split across top nibbles of 4 u16 at bytes 48..55
        bits = _f16_bits(0.003 * mult)
        for i in range(4):
            nib = (bits >> (4 * i)) & 0xF
            hi = 48 + 2 * i + 1
            raw[:, hi] = (raw[:, hi] & 0x0F) | (nib << 4)
    elif name == "MXFP4":  # E8M0 shared exponent: 2^(e-127); fp4 max 6 -> ~0.05
        raw[:, 0] = int(np.clip(120 + round(math.log2(mult)), 1, 254))
    elif name == "NVFP4":  # 4 UE4M3 sub-block scales: 0x08 = 2^-6
        raw[:, 0:4] = 0x08
    return raw.tobytes()
