"""HOST schedule mirror: decoded-slice reuse against int64 and pinned fixtures."""
import json
from pathlib import Path
import struct
import unittest

HERE = Path(__file__).resolve().parent
REUSE_M = {2, 4}
M_VALUES = (1, 2, 4, 8)
SCALES = (512, 1, 32767, 512)


def fnv(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value


def unpacked_weight(fixture, bank, row, col):
    nibble = (((row * 7 + col * 11 + (row ^ col) * 3 + 5) >> 1)
              + bank * (1 + row % 3)) & 15
    return nibble


def activation(fixture, position, col):
    if fixture == 3:
        return 8191 if (col + position) & 1 else -8191
    return (col * 173 + position * 97 + 41) % 4093 - 2046


def group_scale(fixture, bank, row, group):
    scale = SCALES[fixture]
    if bank and scale > 1:
        scale -= (group * 17 + (row // 8) * 31 + bank * 7) % (scale // 2)
    return scale


def int64_oracle(fixture, bank, positions):
    """Direct position-major reference with exact signed floor division."""
    output = [[0] * 32 for _ in range(positions)]
    for p in range(positions):
        for row in range(32):
            total = 0
            for group in range(8):
                dot = sum(unpacked_weight(fixture, bank, row, col)
                          * activation(fixture, p, col)
                          for col in range(group * 64, (group + 1) * 64))
                asum = sum(activation(fixture, p, col)
                           for col in range(group * 64, (group + 1) * 64))
                corrected = dot - 8 * asum
                total += (corrected * group_scale(fixture, bank, row, group)) // 512
            if not -(1 << 31) <= total < (1 << 31):
                raise AssertionError("fixture exceeds signed int32 output")
            output[p][row] = total
    return output


def decoded_reuse_schedule(fixture, bank, positions):
    """Position-shared decoded groups, then the same per-position correction."""
    output = [[0] * 32 for _ in range(positions)]
    for group in range(8):
        decoded = [[unpacked_weight(fixture, bank, row, col)
                    for col in range(group * 64, (group + 1) * 64)]
                   for row in range(32)]
        # The RSP candidate retains each decoded group while visiting every p.
        for p in range(positions):
            for row in range(32):
                dot = sum(decoded[row][i] * activation(fixture, p, group * 64 + i)
                          for i in range(64))
                asum = sum(activation(fixture, p, group * 64 + i)
                           for i in range(64))
                corrected = dot - 8 * asum
                output[p][row] += (corrected * group_scale(fixture, bank, row, group)) // 512
    return output


def baseline_schedule(fixture, bank, positions):
    """Position-major host mirror of schedule A, with the original decode scope."""
    output = [[0] * 32 for _ in range(positions)]
    for p in range(positions):
        for group in range(8):
            decoded = [[unpacked_weight(fixture, bank, row, col)
                        for col in range(group * 64, (group + 1) * 64)]
                       for row in range(32)]
            for row in range(32):
                dot = sum(decoded[row][i] * activation(fixture, p, group * 64 + i)
                          for i in range(64))
                asum = sum(activation(fixture, p, group * 64 + i) for i in range(64))
                corrected = dot - 8 * asum
                output[p][row] += (corrected * group_scale(fixture, bank, row, group)) // 512
    return output


def candidate_kernel_schedule(fixture, bank, positions):
    """Schedule R is opt-in at M=2/4; M=1/8 retain baseline schedule A."""
    if positions in REUSE_M:
        return decoded_reuse_schedule(fixture, bank, positions)
    return baseline_schedule(fixture, bank, positions)


def digest(output):
    raw = b"".join(struct.pack(">i", value) for position in output for value in position)
    return f"{fnv(raw):08x}"


class DecodedReuseHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracle = json.loads((HERE / "oracle.json").read_text())
        cls.records = {(row["fixture"], row["bank"]): row for row in cls.oracle["banks"]}

    def test_every_fixture_bank_and_position_count_matches_int64_and_pinned_hashes(self):
        for fixture in range(4):
            for bank in range(16):
                record = self.records[fixture, bank]
                for index, positions in enumerate(M_VALUES):
                    with self.subTest(fixture=fixture, bank=bank, M=positions):
                        candidate = candidate_kernel_schedule(fixture, bank, positions)
                        baseline = baseline_schedule(fixture, bank, positions)
                        reference = int64_oracle(fixture, bank, positions)
                        self.assertEqual(candidate, baseline)
                        self.assertEqual(candidate, reference)
                        self.assertEqual(digest(candidate), record["outputs"][index])

    def test_only_m2_and_m4_take_the_reuse_path(self):
        self.assertEqual(REUSE_M, {2, 4})


if __name__ == "__main__":
    unittest.main(verbosity=2)
