"""Additive curriculum generation/native mask integrity tests; no network or GPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import normalize_model_json_transport_v1 as transport
import verify_curated_native_v1 as native

class CuratedPipelineTests(unittest.TestCase):
    def test_full_json_fence_only(self):
        raw='```json\n{"reviews": []}\n```\n'
        clean,kind=transport.normalize(raw)
        self.assertEqual(kind,"EXACT_JSON_FENCE_REMOVED_WITH_RECEIPT")
        self.assertEqual(json.loads(clean),{"reviews":[]})
    def test_unfenced_unchanged(self):
        raw='{"records": []}'
        clean,kind=transport.normalize(raw)
        self.assertEqual(kind,"UNCHANGED")
        self.assertEqual(clean,raw)
    def test_partial_fence_rejected(self):
        with self.assertRaises(json.JSONDecodeError):
            transport.normalize('```json\n{"records": []}')
    def test_c1_frozen_contract_is_authority(self):
        c=ROOT/"contract_v1"
        spec=json.loads((c/"CURRICULUM_SPEC_v1.json").read_text())
        registry=json.loads((c/"SOURCE_FAMILY_REGISTRY_v1.json").read_text())
        self.assertEqual(spec["spec_id"],registry["spec_id"])
        self.assertEqual(sum(spec["weights"]["topic_bp"].values()),10000)
        self.assertEqual(sum(spec["weights"]["format_bp"].values()),10000)
        self.assertEqual(len(spec["concepts"]),56)
        self.assertEqual(sum(x["target_positions"] for x in
            json.loads((c/"DEFICIT_MATRIX_v1.json").read_text())["cells"]),5000000)
    def test_c1_seasons_hold_and_student_identity_only_persona(self):
        c=ROOT/"contract_v1"
        spec=json.loads((c/"CURRICULUM_SPEC_v1.json").read_text())
        reg=json.loads((c/"SOURCE_FAMILY_REGISTRY_v1.json").read_text())
        seasons=next(x for x in reg["sources"] if x["source_id"]=="earth-seasons")
        family=next(x for x in reg["families"] if x["family_id"]==seasons["family_id"])
        self.assertEqual(family["credit_state"],"held_overlap")
        self.assertEqual(spec["weights"]["joint_topic_format_bp"]["ultra_persona"]["grounded_dialogue"],0)
        self.assertGreater(spec["weights"]["joint_topic_format_bp"]["ultra_persona"]["persona_dialogue"],0)
    def test_starter_source_immutability(self):
        starter=ROOT/"starter_sources.jsonl"
        rows=[json.loads(x) for x in starter.read_text().splitlines()]
        self.assertEqual(len(rows),8)
        for r in rows:
            self.assertEqual(hashlib.sha256(r["text"].encode()).hexdigest(),r["source_sha256"])
    @unittest.skipUnless(os.environ.get("T64_PRIVATE_CURATED_EXPORT"),"optional isolated native integration")
    def test_native_scored_input_readback_and_mutation_rejection(self):
        root=Path(os.environ["T64_PRIVATE_CURATED_EXPORT"])
        good=native.check(root)
        self.assertTrue(good["all_file_shas_verified"])
        self.assertFalse(good["teacher_logits_present"])
        with tempfile.TemporaryDirectory() as td:
            target=Path(td)
            for file in root.iterdir():
                if file.is_file() and file.name in (
                        set(json.loads((root/"ULTRA16K_TRAIN_EXPORT_v1.json").read_text())["files"])
                        | {"ULTRA16K_TRAIN_EXPORT_v1.json"}):
                    shutil.copyfile(file,target/file.name)
            mask=target/"train_ultra.assistant_mask.bin"
            data=bytearray(mask.read_bytes());data[0]^=1;mask.write_bytes(data)
            with self.assertRaises(ValueError):
                native.check(target)
if __name__=="__main__":
    unittest.main()
