"""HOST tests for ISA encoding/decoding, oracle semantics, and case manifest."""
import unittest
from gen_cases import build_manifest
from isa import RESERVED_VF, VF, decode, vec
from oracle import execute, fixture


class OracleTests(unittest.TestCase):
    def test_target_and_reserved_encodings_round_trip(self):
        for op in ("vrndp", "vmulq", "vrndn", "vmacq", *RESERVED_VF.keys()):
            w = vec(op, 4, 16, 17, 8)
            d = decode(w)
            self.assertEqual(d.op, op)
            self.assertEqual(d.rd, 4)
            self.assertEqual(d.rs, 16)
            self.assertEqual(d.rt, 17)
            self.assertEqual(d.e, 8)
            self.assertEqual(w & 63, VF[op])

    def test_unknown_silicon_op_requires_allow_unknown(self):
        initial = fixture(0x29417B53)
        for op in ("vmulq", "vmacq", "vrndp", "vrndn", "vres18"):
            img = [vec(op, 4, 16, 17, 0), 13] + [0] * 1022
            with self.assertRaisesRegex(ValueError, "unknown silicon opcode"):
                execute(img, initial, allow_unknown=False)
            res = execute(img, initial, allow_unknown=True)
            self.assertEqual(res.trace[-1].pc, 4)

    def test_vmulf_vmacf_vmudh_vmadl_and_vsar(self):
        initial = fixture(0x29417B53)
        from isa import mem
        loads = [mem("lqv", r, 0, 16 * r) for r in range(16, 24)]
        img = loads + [
            vec("vmudh", 30, 20, 21, 0),
            vec("vmadl", 30, 23, 19, 0),
            vec("vsar", 29, 0, 0, 8),
            vec("vsar", 30, 0, 0, 9),
            vec("vsar", 31, 0, 0, 10),
            13,
        ]
        img += [0] * (1024 - len(img))
        res = execute(img, initial)
        # Lane 0: v20[0]=0x0010, v21[0]=0x0101 -> prod=(16*257)<<16 = 0x1010_0000
        self.assertEqual(res.vectors[29][0], 0x0000)
        self.assertEqual(res.vectors[30][0], 0x1010)
        self.assertEqual(res.vectors[31][0], 0x0000)
        img2 = loads + [
            vec("vmudh", 30, 20, 21, 0),
            vec("vmulf", 4, 16, 17, 0),
            vec("vmacf", 5, 16, 17, 0),
            vec("vsar", 31, 0, 0, 10),
            13,
        ]
        img2 += [0] * (1024 - len(img2))
        res2 = execute(img2, initial)
        self.assertEqual(res2.vectors[31][0], 0x8000)

    def test_all_manifest_cases_have_equal_retired_null_and_valid_references(self):
        manifest, images, _, traces = build_manifest()
        self.assertEqual(len(manifest["cases"]), 44)
        for c in manifest["cases"]:
            cid = c["id"]
            self.assertEqual(len(traces[f"p{cid:03d}_case"]), len(traces[f"p{cid:03d}_null"]))
            self.assertEqual(len(images[f"p{cid:03d}_case"]), 4096)
            self.assertEqual(len(images[f"p{cid:03d}_null"]), 4096)
            if c["oracle_known"]:
                words = [int.from_bytes(images[f"p{cid:03d}_case"][i:i + 4], "big") for i in range(0, 4096, 4)]
                res = execute(words, fixture(manifest["seed"]), allow_unknown=False)
                self.assertEqual(f"{res.digest:08x}", c["roles"]["case"]["output_fnv1a32"])


if __name__ == "__main__":
    unittest.main()
