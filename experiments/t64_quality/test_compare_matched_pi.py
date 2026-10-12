"""Matched physical PI accept/reject tests with synthetic fixtures (no hardware)."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.compare_matched_pi import PROFILES, run
from experiments.t64_quality.pi_large_physical_attribution import SIZES


def make_pi_fixture(folder: Path, mode: str):
    contract = PROFILES[mode]
    payload = {
        "rom_telemetry_association": {
            "verified": True, "status": "verified",
            "method": "embedded-rom-build-id-v1", "rom_build_id": contract["id"],
        },
        "rom_sha256": contract["sha"], "telemetry_validation": "validated-complete",
        "save_size": 32768, "save_sha256": "a"*64,
        "telemetry_sha256": "b"*64, "captured_at": "2026-10-11T17:11:00-07:00",
    }
    (folder/"capture.json").write_text(json.dumps(payload))
    l,p,g,r=contract["reg"]
    rows=[
        f"META,rom_build_id={contract['id']}",
        "META,schema=17,kind=cost_primitives,cost_primitive_scope=pi_large",
        f"T64BENCH,PI_PROFILE,apply=passed,actual_lat={l},actual_pwd={p},actual_pgs={g},actual_rls={r}",
        "T64BENCH,PI_MATCHED_SOURCE,mod64k=16384,offset=57440",
    ]
    for size in SIZES:
        for al in (0,8):
            for sample in range(3):
                key=f"feature_value={size},rdram_mod_16={al},sample={sample}"
                rows.append("T64BENCH,COST_PRIMITIVE_VERIFY,event_kind=PI_SLAB_FETCH,"+key+
                            ",guard_ok=1,match=1,expected_signature=1234abcd,observed_signature=1234abcd,chunk_count=5")
                rows.append("T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH,"+key+
                            ",source_mod_64k=16384,duration_semantics=pi_chunk_sequence_issue_to_observed_completion,"
                            "work_boundary=pi_dma_to_rdram,duration_lower_ticks=100000,duration_upper_ticks=100010")
    rows += ["STATUS,cost_primitives,passed", "T64BENCH,COST_PRIMITIVES_DONE,1"]
    (folder/"telemetry.txt").write_text("\n".join(rows)+"\n")


class MatchedPhysicalPITests(unittest.TestCase):
    def setup_fixture(self, root):
        b,f=root/"boot",root/"fast"
        b.mkdir(); f.mkdir()
        make_pi_fixture(b,"boot")
        make_pi_fixture(f,"fast")
        a,z=root/"boot.blob",root/"fast.blob"
        a.write_bytes(b"identical-test-payload")
        z.write_bytes(b"identical-test-payload")
        return b,f,a,z

    def test_matching_pass(self):
        with tempfile.TemporaryDirectory() as d:
            report=run(*self.setup_fixture(Path(d)))
            self.assertEqual(report["physical_payload_signature_count"], 24)
            self.assertEqual(report["same_source_mod64k"], 16384)
            self.assertAlmostEqual(report["results"]["65536"]["observed_speedup"],1.0)

    def test_wrong_payload_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            b,f,a,z=self.setup_fixture(Path(d))
            z.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"payload bytes"):
                run(b,f,a,z)

    def test_mismatched_verified_signature_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            b,f,a,z=self.setup_fixture(Path(d))
            file=f/"telemetry.txt"
            file.write_text(file.read_text().replace("expected_signature=1234abcd,observed_signature=1234abcd",
                                                   "expected_signature=edcba432,observed_signature=edcba432",1))
            with self.assertRaisesRegex(ValueError, "signatures"):
                run(b,f,a,z)

    def test_wrong_pi_register_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            b,f,a,z=self.setup_fixture(Path(d))
            file=f/"telemetry.txt"
            file.write_text(file.read_text().replace("actual_pwd=7", "actual_pwd=18",1))
            with self.assertRaisesRegex(ValueError, "profile mismatch"):
                run(b,f,a,z)


if __name__=="__main__":
    unittest.main()
