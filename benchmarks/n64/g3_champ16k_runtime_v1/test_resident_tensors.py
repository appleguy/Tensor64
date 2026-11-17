#!/usr/bin/env python3
"""Narrow bit-preservation and runtime-staging checks for G3 tensor residency."""
import importlib.util
import json
import os
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MOD_PATH = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/stage_resident_tensors.py"
SPEC = importlib.util.spec_from_file_location("resident_tensors_test", MOD_PATH)
resident = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resident)


def synthetic_group():
    experts, shared, expert = 10, 980416, 64
    blob = bytearray(64)
    blob[:8] = b"T64MOE01"
    struct.pack_into(">II", blob, 8, 2, experts)
    prev = 64
    for layer in range(2):
        shared_off = len(blob)
        record = bytes(((i * 31 + layer * 7) & 255) for i in range(shared))
        blob.extend(record)
        expert_off = len(blob)
        expert_data = bytes(((i * 17 + layer * 13) & 255) for i in range(experts * expert))
        blob.extend(expert_data)
        struct.pack_into(">IIII", blob, 16 + 16 * layer, shared_off, shared, expert_off, expert)
        prev = expert_off + len(expert_data)
    assert prev == len(blob)
    return bytes(blob)


class ResidentTensorTests(unittest.TestCase):
    def test_plan_strict_budget_and_maximum(self):
        plan = resident.make_plan()
        self.assertEqual(plan["resident_bytes"], 928000)
        self.assertEqual(plan["rdram_increment_bytes"], 649984)
        self.assertLess(plan["rdram_increment_bytes"], plan["strict_headroom_bytes"])
        self.assertEqual(plan["steady_state_pi_bytes_saved_per_token"], 928000)
        self.assertEqual(plan["128_token_amortized_pi_bytes_saved_per_token"], 920750)

    def test_repack_preserves_all_source_bytes(self):
        plan = resident.make_plan()
        original = synthetic_group()
        packed, cache = resident.repack_group(original, 0, plan)
        for local in range(2):
            old_so, old_sb, old_eo, old_eb = struct.unpack_from(">IIII", original, 16 + 16 * local)
            new_so, new_sb, new_eo, new_eb = struct.unpack_from(">IIII", packed, 16 + 16 * local)
            self.assertEqual(new_eb, old_eb)
            self.assertEqual(packed[new_eo:new_eo + 10 * new_eb], original[old_eo:old_eo + 10 * old_eb])
            layer = plan["layers"][local]
            rebuilt = bytearray()
            for item, (_, off, size) in enumerate(resident.ITEMS):
                if layer["mask"] & (1 << item):
                    self.assertEqual(cache[layer["asset_offset"][item]:layer["asset_offset"][item] + size],
                                     original[old_so + off:old_so + off + size])
            packed_record = packed[new_so:new_so + new_sb]
            removed = sorted((off, off + size) for item, (_, off, size) in enumerate(resident.ITEMS)
                             if layer["mask"] & (1 << item))
            pos = 0
            for start, end in removed:
                rebuilt.extend(original[old_so + pos:old_so + start]); pos = end
            rebuilt.extend(original[old_so + pos:old_so + old_sb])
            self.assertEqual(packed_record, bytes(rebuilt))

    def test_runtime_stage_has_lifetime_and_size_guards(self):
        source = (ROOT / "benchmarks/n64/heldout_x5_v6/x5v6_main.c").read_text()
        staged = resident.stage(source, resident.make_plan())
        self.assertIn("g3_preload_resident()", staged)
        self.assertIn('int bytes = dfs_rom_size(name);', staged)
        self.assertIn('bytes != (int)G3_RESIDENT_BYTES', staged)
        self.assertIn("g3_resident_item(global_layer, k)", staged)
        self.assertIn("if (bytes > stream.cpu_off)", staged)
        self.assertIn("g3_resident_weights = NULL", staged)

    def test_real_build_group_repack(self):
        build = os.environ.get("T64_REAL_BUILD")
        if not build:
            self.skipTest("set T64_REAL_BUILD for the real-build repack check")
        build = Path(build)
        manifest = json.loads((build / "manifest.json").read_text())
        self.assertEqual((manifest["groups"], manifest["layers_per_group"], manifest["moe_e"]), (5, 2, 10))
        plan = resident.make_plan()
        total_resident = 0
        for group in range(5):
            source = (build / "build/obj/fsroot" / f"x5v6_core_{group}.bin").read_bytes()
            packed, cache = resident.repack_group(source, group, plan)
            total_resident += len(cache)
            self.assertEqual(len(packed), len(source) - 2 * plan["layers"][group * 2]["bytes"])
            for local in range(2):
                _, shared, _, _ = struct.unpack_from(">IIII", packed, 16 + local * 16)
                self.assertEqual(shared, 980416 - plan["layers"][group * 2 + local]["bytes"])
        self.assertEqual(total_resident, plan["resident_bytes"])


if __name__ == "__main__":
    unittest.main()
