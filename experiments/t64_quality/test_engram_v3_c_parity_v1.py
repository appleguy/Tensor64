#!/usr/bin/env python3
"""Host-only million-tuple hash and quantized-row parity for Engram v3.

The Python oracle is the scalar ``engram_v2_hash`` function loaded directly
from export_engram_v2.py, so this check does not need to import PyTorch.
INT4 uses an explicit host-reference row format (signed two's-complement
nibbles, low nibble first, followed by a big-endian FP16 scale); it does not
claim that the existing T64ENG02 loader deploys INT4 rows.
"""
from __future__ import annotations

import ast
from array import array
import ctypes
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
COUNT = 1_000_000
SENTINEL = 8192
VOCAB_SIZE = 8192
D_HEAD = 64
INT8_ROW_BYTES = D_HEAD + 2
INT4_ROW_BYTES = D_HEAD // 2 + 2


def load_export_hash():
    """Load the hash implementation and its helpers from the exporter AST."""
    source = ROOT / "experiments/t64_quality/export_engram_v2.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    wanted = {"_splitmix", "hash_multipliers", "engram_v2_hash"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {node.name for node in functions} != wanted:
        raise AssertionError(f"missing exporter hash functions: {wanted - {node.name for node in functions}}")
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            ast.Assign(targets=[ast.Name(id="_U32", ctx=ast.Store())], value=ast.Constant(value=0xFFFFFFFF)),
            *functions,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = {"__name__": "engram_export_hash_oracle"}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["engram_v2_hash"]


def v3_spec_and_rows():
    jobs = json.loads((ROOT / "experiments/t64_quality/engram_v3_sweep_jobs_v1.json").read_text())
    job = next(j for j in jobs if j.get("id") == "L240_ev3_1b_int4_1x_cartfit")
    spec = job["arch"]["engram_v2"]
    if spec != {"orders": [2, 3], "heads": 4, "d_head": 64,
                "rows": [98304, 163840], "table_bits": 4, "seed": 0}:
        raise AssertionError(f"unexpected L240 Engram v3 spec: {spec}")
    # Match EngramV2.next_prime() for the configured nominal row counts.
    rows = [98317, 163841]
    if rows != [next_prime(n) for n in spec["rows"]]:
        raise AssertionError("v3 prime table size mismatch")
    return spec, rows


def next_prime(n: int) -> int:
    def prime(k: int) -> bool:
        if k < 2:
            return False
        if k % 2 == 0:
            return k == 2
        d = 3
        while d * d <= k:
            if k % d == 0:
                return False
            d += 2
        return True

    while not prime(n):
        n += 1
    return n


def u32_pointer(values: array):
    return values.buffer_info()[0] and ctypes.cast(values.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))


def u8_pointer(values: array):
    return values.buffer_info()[0] and ctypes.cast(values.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8))


def compile_bridge(build_dir: Path):
    lib_path = build_dir / ("engram_parity.dylib" if os.uname().sysname == "Darwin" else "engram_parity.so")
    command = ["cc", "-O2"]
    if os.uname().sysname == "Darwin":
        command += ["-dynamiclib"]
    else:
        command += ["-shared", "-fPIC"]
    command += [
        "-I", str(ROOT / "benchmarks/n64"),
        str(ROOT / "benchmarks/n64/engram_reference.c"),
        str(ROOT / "benchmarks/n64/test_engram_v3_parity_harness.c"),
        "-lm", "-o", str(lib_path),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(lib_path))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.t64_engram_hash_batch.argtypes = [u32p, ctypes.c_size_t, u32p]
    lib.t64_engram_dequantize_int8_batch.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, fp]
    lib.t64_engram_dequantize_int4_batch.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, fp]
    return lib


class EngramV3ParityTest(unittest.TestCase):
    def test_million_hash_tuples_and_random_int8_int4_rows(self):
        started = time.monotonic()
        spec, rows = v3_spec_and_rows()
        py_hash = load_export_hash()
        rng = random.Random(0x64A2485)

        # Each tuple is [two left-context tokens, current token]. The first
        # tuples exercise positions 0, 1, and 2 with the 8192 start sentinel.
        triples = array("I")
        triples.extend((SENTINEL, SENTINEL, 0))
        triples.extend((SENTINEL, 0, VOCAB_SIZE - 1))
        triples.extend((0, VOCAB_SIZE - 1, 1))
        for i in range(3, COUNT):
            a = rng.randrange(VOCAB_SIZE)
            b = rng.randrange(VOCAB_SIZE)
            c = rng.randrange(VOCAB_SIZE)
            if i % 65537 == 0:
                a, b, c = 0, VOCAB_SIZE - 1, SENTINEL
            elif i % 4093 == 0:
                a = SENTINEL  # additional order-3 boundary/sentinel coverage
            triples.extend((a, b, c))

        with tempfile.TemporaryDirectory(prefix="engram-v3-parity-") as td:
            lib = compile_bridge(Path(td))
            c_rows = (ctypes.c_uint32 * 8).in_dll(lib, "engram_table_rows")
            self.assertEqual(list(c_rows), [rows[0]] * 4 + [rows[1]] * 4)
            c_hashes = array("I", [0]) * (COUNT * 8)
            lib.t64_engram_hash_batch(u32_pointer(triples), COUNT, u32_pointer(c_hashes))

            for i in range(COUNT):
                off = i * 3
                t0, t1, t2 = triples[off], triples[off + 1], triples[off + 2]
                out = i * 8
                for head in range(4):
                    expected_o2 = py_hash(2, head, (t1, t2), rows[0], seed=spec["seed"])
                    expected_o3 = py_hash(3, head, (t0, t1, t2), rows[1], seed=spec["seed"])
                    self.assertEqual(c_hashes[out + head], expected_o2, f"o2 head={head} tuple={i}")
                    self.assertEqual(c_hashes[out + 4 + head], expected_o3, f"o3 head={head} tuple={i}")

            self._assert_dequant_parity(lib, rng)

        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 120.0, f"T2 parity test took {elapsed:.1f}s (limit 120s)")
        print(
            f"PASS: {COUNT:,} seeded tuples x 8 hashes; v3 rows={rows}, orders={spec['orders']}, "
            f"heads={spec['heads']}, d_head={spec['d_head']}, table_bits={spec['table_bits']}; "
            f"INT8/INT4 1024-row bit parity; {elapsed:.2f}s"
        )

    def _assert_dequant_parity(self, lib, rng):
        count = 1024
        rows8 = array("B")
        rows4 = array("B")
        q8_rows = []
        q4_rows = []
        scales8 = []
        scales4 = []
        for _ in range(count):
            scale8 = struct.unpack(">e", struct.pack(">e", rng.uniform(0.0001, 2.0)))[0]
            q8 = [rng.randrange(-128, 128) for _ in range(D_HEAD)]
            rows8.extend(x & 0xFF for x in q8)
            scale8_bytes = struct.pack(">e", scale8)
            rows8.extend(scale8_bytes)
            q8_rows.append(q8)
            scales8.append(scale8)

            scale4 = struct.unpack(">e", struct.pack(">e", rng.uniform(0.0001, 2.0)))[0]
            q4 = [rng.randrange(-8, 8) for _ in range(D_HEAD)]
            for j in range(0, D_HEAD, 2):
                rows4.append((q4[j] & 0x0F) | ((q4[j + 1] & 0x0F) << 4))
            rows4.extend(struct.pack(">e", scale4))
            q4_rows.append(q4)
            scales4.append(scale4)

        out8 = (ctypes.c_float * (count * D_HEAD))()
        out4 = (ctypes.c_float * (count * D_HEAD))()
        lib.t64_engram_dequantize_int8_batch(u8_pointer(rows8), count, D_HEAD, out8)
        lib.t64_engram_dequantize_int4_batch(u8_pointer(rows4), count, D_HEAD, out4)

        for row in range(count):
            for dim in range(D_HEAD):
                q8 = q8_rows[row][dim]
                expected8 = struct.pack("=f", q8 * scales8[row])
                actual8 = struct.pack("=f", out8[row * D_HEAD + dim])
                self.assertEqual(actual8, expected8, f"INT8 row={row} dim={dim}")
                q4 = q4_rows[row][dim]
                expected4 = struct.pack("=f", q4 * scales4[row])
                actual4 = struct.pack("=f", out4[row * D_HEAD + dim])
                self.assertEqual(actual4, expected4, f"INT4 row={row} dim={dim}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
