"""HOST contract tests. ROM integration builds are recorded separately in receipt.json.

Run: python3 -m unittest discover -s scripts -p test_emit_deployment_layout_v1.py -v
Schema checks require the standard jsonschema package; the emitter is stdlib-only.
"""
import copy
import json
from pathlib import Path
import unittest

import emit_deployment_layout_v1 as emitter

try:
    from jsonschema import Draft202012Validator
except ImportError:
    Draft202012Validator = None


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.config = emitter.example_config()

    def test_context_geometry_matches_sco303(self):
        before = copy.deepcopy(self.config)
        a, b = (emitter.emit_layout(self.config, n) for n in (128, 256))
        self.assertEqual(self.config, before)
        self.assertEqual(a["kv_cache"]["rings"], 20)
        self.assertEqual(a["kv_cache"]["bytes_per_ring_row"], 136)
        self.assertEqual(a["kv_cache"]["committed_bytes"], 348160)
        self.assertEqual(b["kv_cache"]["committed_bytes"], 696320)
        self.assertEqual(a["kv_cache"]["staged_bytes"], 21760)
        self.assertEqual(a["kv_cache"]["undo_bytes"], 21760)
        self.assertEqual(b["rdram"]["extent_bytes"] - a["rdram"]["extent_bytes"], 348160)
        self.assertEqual(a, emitter.emit_layout(self.config, 128))
        self.assertFalse(a["deployment_fit"])

    def test_loop_sharing_and_nonuniform_groups(self):
        self.config["model"]["kv_share_loops"] = False
        self.config["model"]["loops_per_group"] = [1, 2, 3, 2, 1]
        a = emitter.emit_layout(self.config)
        self.assertEqual(a["kv_cache"]["layers"], 18)
        self.assertEqual(a["kv_cache"]["committed_bytes"], 18 * 2 * 136 * 128)
        self.config["model"]["kv_share_loops"] = True
        self.assertEqual(emitter.emit_layout(self.config)["kv_cache"]["layers"], 10)

    def test_partial_scale_groups_and_zero_journal(self):
        self.config["model"]["head_dim"] = 65
        self.config["deployment"]["max_staged_steps"] = 0
        a = emitter.emit_layout(self.config)
        self.assertEqual(a["kv_cache"]["bytes_per_ring_row"], 2 * (65 + 2 * 4))
        self.assertEqual(a["kv_cache"]["staged_bytes"], 0)
        self.assertNotIn("journal_undo", {r["id"] for r in a["rdram"]["regions"]})

    def test_assets_split_around_usb_with_exact_coverage(self):
        a = emitter.emit_layout(self.config)
        weights = [s for s in a["rom"]["segments"] if s["asset_id"] == "opaque_weights"]
        self.assertEqual(len(weights), 2)
        self.assertEqual(weights[0]["offset_bytes"] + weights[0]["stored_bytes"], emitter.USB_START)
        self.assertEqual(weights[1]["offset_bytes"], emitter.USB_END)
        self.assertEqual(weights[1]["asset_offset_bytes"], weights[0]["size_bytes"])
        self.assertEqual(sum(s["size_bytes"] for s in weights), 58700032)
        self.assertIn("decode_table", {x["id"] for x in a["rom"]["assets"]})
        self.assertNotIn("decode_table", {x["id"] for x in a["rdram"]["regions"]})

    def test_dma_plan_covers_odd_tail_and_buffer_rotation(self):
        self.config["deployment"]["assets"] = [
            {"id": "tiny", "size_bytes": 65539, "destination_region": "core_stream"}]
        a = emitter.emit_layout(self.config)
        p = a["dma"]["plans"][0]
        self.assertEqual((p["chunk_count"], p["last_chunk_bytes"]), (2, 8))
        self.assertEqual(p["buffer_count"], 2)
        self.assertEqual(p["buffer_stride_bytes"], 1312704)
        self.assertEqual(a["rom"]["segments"][0]["stored_bytes"], 65544)

    def test_invalid_configs_rejected(self):
        cases = [
            ("context above max", lambda c: c["deployment"].update(context_length=513)),
            ("boolean dimension", lambda c: c["model"].update(n_kv_heads=True)),
            ("zero group", lambda c: c["deployment"].update(kv_scale_group_elements=0)),
            ("short loops list", lambda c: c["model"].update(loops_per_group=[2])),
            ("negative steps", lambda c: c["deployment"].update(max_staged_steps=-1)),
            ("misaligned prefix", lambda c: c["deployment"].update(rom_prefix_bytes=4097)),
            ("misaligned chunks", lambda c: c["deployment"].update(dma_chunk_bytes=65535)),
            ("duplicate region", lambda c: c["deployment"]["regions"].append(copy.deepcopy(c["deployment"]["regions"][0]))),
            ("duplicate asset", lambda c: c["deployment"]["assets"].append(copy.deepcopy(c["deployment"]["assets"][0]))),
            ("unknown dest", lambda c: c["deployment"]["assets"][0].update(destination_region="absent")),
            ("no assets", lambda c: c["deployment"].update(assets=[])),
            ("ROM too big", lambda c: c["deployment"]["assets"][2].update(size_bytes=66977792)),
            ("save cap", lambda c: c["deployment"].update(save_reserved_bytes=1048576)),
            ("RAM cap", lambda c: c["deployment"]["regions"][0].update(size_bytes=7597480)),
        ]
        for name, mutation in cases:
            with self.subTest(name=name):
                c = copy.deepcopy(self.config)
                mutation(c)
                with self.assertRaises(ValueError):
                    emitter.emit_layout(c)

    def test_mutated_layouts_rejected(self):
        cases = [
            lambda a: a["kv_cache"].update(committed_bytes=1),
            lambda a: a["rdram"]["regions"][1].update(offset_bytes=0),
            lambda a: a["rdram"]["regions"][1].update(offset_bytes=524289),
            lambda a: a["rom"]["segments"][0].update(offset_bytes=emitter.USB_START),
            lambda a: a["rom"]["segments"][1].update(asset_offset_bytes=16),
            lambda a: a["rom"]["segments"][0].update(stored_bytes=8),
            lambda a: a["dma"]["plans"][0].update(chunk_count=1),
            lambda a: a["dma"]["plans"][0].update(last_chunk_bytes=7),
            lambda a: a["dma"]["plans"].pop(),
            lambda a: a["rdram"]["regions"][1].update(live_phases=["compute"]),
            lambda a: a["rom"].update(save_reserved_bytes=1048576),
            lambda a: a.update(deployment_fit=True),
        ]
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                a = emitter.emit_layout(self.config)
                mutate(a)
                with self.assertRaises(ValueError):
                    emitter.validate_layout(a)

    def test_synthetic_payload_independent_of_chunking(self):
        full = emitter.synthetic_block("weights", 0, 65539)
        self.assertEqual(full, emitter.synthetic_block("weights", 0, 65536)
                         + emitter.synthetic_block("weights", 65536, 3))
        self.assertEqual(full[37:1037], emitter.synthetic_block("weights", 37, 1000))

    def test_last_aligned_byte_under_rdram_limit(self):
        a = emitter.emit_layout(self.config)
        extra = emitter.RDRAM_LIMIT // 64 * 64 - a["rdram"]["extent_bytes"]
        self.config["deployment"]["regions"][0]["size_bytes"] += extra
        a = emitter.emit_layout(self.config)
        self.assertEqual(a["rdram"]["extent_bytes"], 7597440)
        self.config["deployment"]["regions"][0]["size_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "RDRAM safety"):
            emitter.emit_layout(self.config)

    @unittest.skipUnless(Draft202012Validator, "jsonschema is required for structural schema checks")
    def test_schema_accepts_contexts_and_rejects_invalid_contracts(self):
        schema_path = Path(__file__).resolve().parents[1] / "codesign/schemas/deployment_layout_v1.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for context in (128, 256):
            with self.subTest(context=context):
                a = emitter.emit_layout(self.config, context)
                validator.validate(a)
        a = emitter.emit_layout(self.config)
        for field in a:
            b = copy.deepcopy(a)
            del b[field]
            self.assertFalse(validator.is_valid(b), field)
        for mutation in (
            lambda a: a.update(schema_version="deployment-layout-v2"),
            lambda a: a.update(unexpected=1),
            lambda a: a["rdram"]["regions"][0].update(offset_bytes=1),
            lambda a: a["dma"]["plans"][0].update(last_chunk_bytes=7),
            lambda a: a.update(data_status="CLEAN"),
            lambda a: a.update(deployment_fit=True),
        ):
            b = copy.deepcopy(a)
            mutation(b)
            self.assertFalse(validator.is_valid(b))


if __name__ == "__main__":
    unittest.main()
