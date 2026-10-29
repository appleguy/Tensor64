"""HOST fixtures for the independent, standard-library-only manifest reader."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from student_v1_manifest import ManifestError, read_manifest


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _set_t64_code(data, rows, row, col, code):
    tile = (col // 64) * (rows // 8) + row // 8
    pos = tile * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
    word = (data[pos] << 8) | data[pos + 1]
    shift = 4 * (col % 4)
    word = (word & ~(15 << shift)) | ((code + 8) << shift)
    data[pos:pos + 2] = word.to_bytes(2, "big")


class ManifestFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_blob(self, name, data):
        (self.root / name).write_bytes(data)
        return _sha(data)

    def write_manifest(self, tensors):
        path = self.root / "manifest.json"
        path.write_text(json.dumps({
            "schema": "t64-student-artifact-v1",
            "artifact_version": 1,
            "endianness": "big",
            "tensors": tensors,
        }), encoding="utf-8")
        return path

    def q15_tensor(self, *, logical_cols=64, storage_cols=64, name="w"):
        rows = 8
        codes = bytearray([0x88] * (rows * storage_cols // 2))
        _set_t64_code(codes, rows, 0, 0, 1)
        if logical_cols > 64:
            _set_t64_code(codes, rows, 0, 64, 2)
        scales = bytearray()
        groups = storage_cols // 64
        row_tiles = rows // 8
        for group in range(groups):
            for row_tile in range(row_tiles):
                value = 3277 if row_tile == 0 and group == 0 else (
                    3 if row_tile == 0 and group == 1 else 0)
                scales.extend(value.to_bytes(2, "big"))
        code_name, scale_name = name + ".codes", name + ".scales"
        code_hash = self.write_blob(code_name, codes)
        scale_hash = self.write_blob(scale_name, scales)
        return {
            "name": name,
            "kind": "int4_q15",
            "logical_shape": [rows, logical_cols],
            "storage_shape": [rows, storage_cols],
            "code_file": code_name,
            "code_sha256": code_hash,
            "code_layout": "t64_8x64_be_word_low_nibble_first_v1",
            "code_layout_version": 1,
            "code_endianness": "big",
            "scale_file": scale_name,
            "scale_sha256": scale_hash,
            "scale_layout": "group_major_row_minor_v1",
            "scale_layout_version": 1,
            "scale_format": "q15",
            "scale_source": "fp32_tile_scale",
            "scale_conversion": "RNE(scale32*32768)",
            "scale_denominator": 32768,
            "scale_bridge": "none",
            "scale_endianness": "big",
        }

    def test_scale_direct_q15_witness_3277(self):
        tensor = self.q15_tensor()
        self.write_manifest([tensor])
        self.assertEqual(read_manifest(self.root / "manifest.json")["artifact_version"], 1)
        data = (self.root / "w.scales").read_bytes()
        self.assertEqual(int.from_bytes(data[:2], "big"), 3277)

    def test_bridge_label_fails_closed(self):
        tensor = self.q15_tensor()
        tensor["scale_bridge"] = "fp16"
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "direct binary32"):
            read_manifest(self.root / "manifest.json")

    def test_malformed_hash_fails_closed(self):
        tensor = self.q15_tensor()
        tensor["code_sha256"] = "xyz"
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "64 lowercase"):
            read_manifest(self.root / "manifest.json")

    def test_payload_hash_mismatch_fails_closed(self):
        tensor = self.q15_tensor()
        (self.root / "w.codes").write_bytes(b"changed")
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "SHA-256 mismatch"):
            read_manifest(self.root / "manifest.json")

    def test_short_group_checks_zero_padding(self):
        tensor = self.q15_tensor(logical_cols=65, storage_cols=128)
        self.write_manifest([tensor])
        read_manifest(self.root / "manifest.json")
        bad = bytearray((self.root / "w.codes").read_bytes())
        _set_t64_code(bad, 8, 1, 127, 1)
        (self.root / "w.codes").write_bytes(bad)
        tensor["code_sha256"] = _sha(bad)
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "padded input"):
            read_manifest(self.root / "manifest.json")

    def test_shape_mismatch_fails_closed(self):
        tensor = self.q15_tensor(logical_cols=65, storage_cols=128)
        tensor["storage_shape"] = [8, 64]
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "tile padding"):
            read_manifest(self.root / "manifest.json")

    def test_engram_storage_accepts_fp16_and_zero_sentinel(self):
        rows, width = 3, 64
        codes = bytearray([0x88] * (rows * width // 2))
        codes[0] = 0x98  # signed +1, then zero in the high-nibble-first row format
        scales = bytes.fromhex("251f00000000")  # 0.02 binary16, then two positive-zero sentinels
        code_name, scale_name = "engram.codes", "engram.scales"
        tensor = {
            "name": "engram.o2.h0",
            "kind": "engram_int4_fp16_rows",
            "logical_shape": [rows, width],
            "storage_shape": [rows, width],
            "code_file": code_name,
            "code_sha256": self.write_blob(code_name, codes),
            "code_layout": "row_major_high_nibble_first_v1",
            "code_endianness": "big",
            "scale_file": scale_name,
            "scale_sha256": self.write_blob(scale_name, scales),
            "scale_format": "fp16",
            "scale_bridge": "none",
            "scale_endianness": "big",
        }
        self.write_manifest([tensor])
        read_manifest(self.root / "manifest.json")
        codes[-32] = 0x98  # nonzero code row with zero FP16 scale
        (self.root / code_name).write_bytes(codes)
        tensor["code_sha256"] = _sha(codes)
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "zero FP16 scale"):
            read_manifest(self.root / "manifest.json")

    def test_nonfinite_engram_scale_rejected(self):
        codes = bytearray([0x88] * 32)
        codes[0] = 0x98
        code_name, scale_name = "engram.codes", "engram.scales"
        tensor = {
            "name": "engram.o2.h0", "kind": "engram_int4_fp16_rows",
            "logical_shape": [1, 64], "storage_shape": [1, 64],
            "code_file": code_name, "code_sha256": self.write_blob(code_name, codes),
            "code_layout": "row_major_high_nibble_first_v1", "code_endianness": "big",
            "scale_file": scale_name, "scale_sha256": self.write_blob(scale_name, bytes.fromhex("7c00")),
            "scale_format": "fp16", "scale_bridge": "none", "scale_endianness": "big",
        }
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "non-finite"):
            read_manifest(self.root / "manifest.json")

    def test_fp32_hash_shape_finite_and_zero_canonicalization(self):
        payload = struct.pack(">3f", 0.5, -1.0, 0.0)
        tensor = {"name": "router", "kind": "fp32", "shape": [3],
                  "file": "router.f32", "sha256": self.write_blob("router.f32", payload),
                  "endianness": "big"}
        self.write_manifest([tensor])
        read_manifest(self.root / "manifest.json")
        payload = struct.pack(">I", 0x7FC00000)
        (self.root / "router.f32").write_bytes(payload)
        tensor["shape"] = [1]
        tensor["sha256"] = _sha(payload)
        self.write_manifest([tensor])
        with self.assertRaisesRegex(ManifestError, "non-finite"):
            read_manifest(self.root / "manifest.json")


if __name__ == "__main__":
    unittest.main()
