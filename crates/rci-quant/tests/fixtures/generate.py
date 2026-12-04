#!/usr/bin/env python3
"""Generate Q4_0/Q8_0 decode fixtures for rci-quant.

Independent reference implementation of the ggml block layouts,
written from the GGML spec — not from the Rust code — so the Rust
decoders are checked against a second implementation:

* Q8_0: 32 elements per block, 34 bytes — a 2-byte little-endian
  F16 scale, then 32 signed int8 values. Element i decodes to
  ``scale * q[i]``.
* Q4_0: 32 elements per block, 18 bytes — a 2-byte little-endian
  F16 scale, then 16 bytes of packed 4-bit values, low nibble
  first. Element i decodes to ``scale * (nibble[i] - 8)``.

Expected values are the exact IEEE-754 F32 results: the F16
scale is exact in F32, the quantized value is an exact small
integer, and the product is rounded once to F32 (Python does
the multiply in f64, then ``struct.pack('f', ...)`` rounds to
nearest F32 — the same result as a single F32 multiply).

Regenerate with: ``python3 tests/fixtures/generate.py``
(run from ``crates/rci-quant``). The generated JSON files are
checked in; the Rust test ``tests/fixtures.rs`` loads them.
"""

import json
import random
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f16_to_f32(bits: int) -> float:
    """Exact F16 value as a Python float (f64 holds it exactly)."""
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def f32_bits(value: float) -> int:
    """Round a Python float to F32 and return its bit pattern."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def decode_q8_0_block(data: bytes) -> list:
    scale = f16_to_f32(struct.unpack("<H", data[0:2])[0])
    out = []
    for q in struct.unpack("<32b", data[2:34]):
        v = scale * q
        out.append("nan" if v != v else f"0x{f32_bits(v):08x}")
    return out


def decode_q4_0_block(data: bytes) -> list:
    scale = f16_to_f32(struct.unpack("<H", data[0:2])[0])
    out = []
    for byte in data[2:18]:
        for nibble in (byte & 0x0F, byte >> 4):
            v = scale * (nibble - 8)
            out.append("nan" if v != v else f"0x{f32_bits(v):08x}")
    return out


def q8_0_block(scale_bits: int, values: list[int]) -> bytes:
    assert len(values) == 32
    return struct.pack("<H", scale_bits) + struct.pack("<32b", *values)


def q4_0_block(scale_bits: int, nibbles: list[int]) -> bytes:
    assert len(nibbles) == 32
    packed = bytes(
        (nibbles[2 * i] & 0x0F) | ((nibbles[2 * i + 1] & 0x0F) << 4)
        for i in range(16)
    )
    return struct.pack("<H", scale_bits) + packed


def edge_cases(dtype: str) -> list[dict]:
    """Hand-picked edge cases: zero / negative-zero / subnormal /
    max / infinite scales, extreme quantized values."""
    cases = []
    scales = [
        (0x0000, "+0.0"),
        (0x8000, "-0.0"),
        (0x0001, "smallest subnormal F16"),
        (0x3C00, "1.0"),
        (0xBC00, "-1.0"),
        (0x7BFF, "max F16 (65504)"),
        (0x7C00, "+inf"),
    ]
    if dtype == "Q8_0":
        patterns = [
            ([0] * 32, "all zero"),
            ([127] * 32, "all max"),
            ([-128] * 32, "all min"),
            ([1, -1] * 16, "alternating +-1"),
            (list(range(-16, 16)), "ramp -16..15"),
        ]
        for bits, label in scales:
            for values, plabel in patterns:
                data = q8_0_block(bits, values)
                cases.append({
                    "label": f"scale {label}, {plabel}",
                    "data_hex": data.hex(),
                    "expected": decode_q8_0_block(data),
                })
    else:
        patterns = [
            ([0] * 32, "all zero nibbles"),
            ([15] * 32, "all max nibbles"),
            ([8] * 32, "all mid nibbles (value 0)"),
            ([0, 15] * 16, "alternating 0/15"),
            (list(range(16)) * 2, "ramp 0..15 twice"),
        ]
        for bits, label in scales:
            for nibbles, plabel in patterns:
                data = q4_0_block(bits, nibbles)
                cases.append({
                    "label": f"scale {label}, {plabel}",
                    "data_hex": data.hex(),
                    "expected": decode_q4_0_block(data),
                })
    return cases


def random_cases(dtype: str, count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        # Random F16 scale bits, excluding NaN (exponent all ones
        # with a nonzero mantissa); inf is allowed and exercised.
        while True:
            bits = rng.randrange(0x10000)
            if (bits & 0x7C00) != 0x7C00 or (bits & 0x03FF) == 0:
                break
        if dtype == "Q8_0":
            values = [rng.randrange(-128, 128) for _ in range(32)]
            data = q8_0_block(bits, values)
            expected = decode_q8_0_block(data)
        else:
            nibbles = [rng.randrange(16) for _ in range(32)]
            data = q4_0_block(bits, nibbles)
            expected = decode_q4_0_block(data)
        cases.append({
            "label": f"random block {i} (seed {seed})",
            "data_hex": data.hex(),
            "expected": expected,
        })
    return cases


def main() -> None:
    for dtype, seed in (("Q8_0", 20261201), ("Q4_0", 20261202)):
        doc = {
            "format": 1,
            "dtype": dtype,
            "generated_by": "tests/fixtures/generate.py (independent GGML-spec implementation)",
            "cases": edge_cases(dtype) + random_cases(dtype, 64, seed),
        }
        path = HERE / f"{dtype.lower()}.json"
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(doc['cases'])} cases)")


if __name__ == "__main__":
    main()
