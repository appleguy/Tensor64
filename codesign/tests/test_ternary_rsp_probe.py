#!/usr/bin/env python3
"""Deterministic host contract for RSP base3 vs 2-bit ternary probe."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LUT = ROOT / "benchmarks/n64/rsp/ternary_base3_table.inc"
RSP = ROOT / "benchmarks/n64/rsp/rsp_ternary_decode_probe.S"


def weight(r, k):
    return ((r * 13 + k * 7 + 1) % 3) - 1


def pack(base):
    stride = 5 if base == 3 else 4
    output = bytearray()
    for group in range(40 // stride):
        for row in range(8):
            output.append(sum(
                (weight(row, group * stride + j) + 1) * base**j
                for j in range(stride)))
    return bytes(output)


def unpack(base, packed):
    stride = 5 if base == 3 else 4
    assert len(packed) == (40 // stride) * 8
    matrix = [[0] * 40 for _ in range(8)]
    for group in range(40 // stride):
        for row in range(8):
            code = packed[group * 8 + row]
            for j in range(stride):
                digit = code % base
                if digit == 3:
                    raise ValueError("reserved 2-bit code")
                matrix[row][group * stride + j] = digit - 1
                code //= base
    return matrix


class TernaryRSPContract(unittest.TestCase):
    def test_all_243_base3_lut_values(self):
        values = []
        for line in LUT.read_text().splitlines():
            line = line.partition("#")[0].strip()
            if line.startswith(".half"):
                values.extend(int(v.strip()) for v in line[5:].split(","))
        self.assertEqual(len(values), 243)
        self.assertEqual(len(set(values)), 243)
        for code in range(243):
            x, expected = code, 0
            for j in range(5):
                expected |= (x % 3) << (2 * j)
                x //= 3
            self.assertEqual(values[code], expected)

    def test_fixture_and_gemv_oracle(self):
        x = [((k * 37 + 11) % 255) - 127 for k in range(40)]
        outputs = []
        for base, size in ((3, 64), (4, 80)):
            raw = pack(base)
            self.assertEqual(len(raw), size)
            matrix = unpack(base, raw)
            for row in range(8):
                self.assertEqual(matrix[row], [weight(row, k) for k in range(40)])
            y = [sum(v * a for v, a in zip(row, x)) for row in matrix]
            self.assertTrue(all(-32768 <= v <= 32767 for v in y))
            self.assertEqual(sum((r + 1) * v for r, v in enumerate(y)), 573)
            outputs.append(y)
        self.assertEqual(outputs[0], outputs[1])

    def test_reserved_two_bit_digit(self):
        raw = bytearray(pack(4))
        raw[0] = 3
        with self.assertRaisesRegex(ValueError, "reserved"):
            unpack(4, raw)

    def test_overlay_abi_and_predicates(self):
        src = RSP.read_text()
        for fragment in (
            "RSPQ_DefineCommand TernCmd_Preload, 12",
            "RSPQ_DefineCommand TernCmd_Compute, 8",
            "andi s6, a0, 0xFFFF",
            "vlt $v04, $v02, $v00",
            "vmrg $v05, $v03, $v00",
            "vge $v04, $v02, $v01",
            "vmrg $v06, $v03, $v00",
        ):
            self.assertIn(fragment, src)


if __name__ == "__main__":
    unittest.main()
