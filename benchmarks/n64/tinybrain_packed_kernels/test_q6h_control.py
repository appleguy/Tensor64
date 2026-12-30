"""Synthetic whole-epoch decisions for the ordinary packed Q6H adapter."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
STAGED = HERE.parent/"tinybrain_staged_native"
sys.path[:0] = [str(HERE), str(STAGED), str(HERE.parents[2])]
from joint_imem_v8 import deployed_epochs, verify_symbols
from linked_pages_v8 import images, replay, Q4S_ARTIFACTS
import q6h_control as control


def sample():
    # Different shape and layer order from the measured workload. Eligibility
    # alone never invents a price for these epochs.
    def expert(layer, half):
        down = dict(lookup_role=7 if half else 5, format=2 if half else 1,
                    rows=64, cols=512, bands=12, valid_bytes=26880 if half else 18944,
                    padded_bytes=27136 if half else 18944)
        return dict(layer=layer, group="HALF" if half else "Q4",
                    packets=[dict(role=r) for _ in range(8) for r in ("gate", "up")],
                    roles=dict(down=down))
    desc = dict(expert_layers=[expert(0, False), expert(1, True)],
                attention=[{x: dict(bands=12 if x in "qo" else 4) for x in "qkvo"}]*2,
                top_k=4, head=[None]*308)
    nm = "800c0000 00000d20 b projection_input\n80340000 000009c0 b strip_raw\n"
    for i, (key, (size, *_)) in enumerate(images("scheduled", "qw").items()):
        start = 0x80040000 + 2048*i
        nm += f"{start:x} R tb_pk_{key}_start\n{start+size:x} R tb_pk_{key}_end\n"
    pages = verify_symbols(nm, "scheduled", "qw")
    epochs = list(deployed_epochs(desc))
    p = replay(epochs, 63, strip="scheduled", q4s="qw", q6_down="scheduled")
    p.update(epochs=epochs, binding_backings=pages, strip_backing="scheduled",
             strip_zhash=control.resident.PIN, q4s_backing="qw",
             q4s_zhash=Q4S_ARTIFACTS["qw"][1], q6_down_backing="scheduled")
    for v in p["visits"]:
        lo, _, pc = pages[v["id"]]
        v.update(impl=v["id"], backing=int(lo, 16), pc=int(pc, 16))
    return dict(description=desc, program=p, nm=nm)


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = sample()

    def choose(self, epochs=(17, 23), live=(), **kw):
        return control.bind(**dict(self.inputs, epochs=epochs, live=live, **kw))

    def test_selected_service_not_expert_id(self):
        plan = self.choose()
        self.assertEqual(plan["masks"], [0, 9])
        self.assertEqual(plan["epochs"], [17, 23])
        self.assertEqual(plan["lease"], [[0, 288], [288, 576]])
        a, *rest = plan["visits"]
        self.assertEqual(a["inputs"], [[0xc0000, 0, 288], [0xc0120, 288, 288]])
        self.assertEqual(a["slab_pcs"], [0, 0])
        self.assertEqual(len(rest), 11)
        self.assertTrue(all(not x["inputs"] and x["slab_pcs"] == [92,92] for x in rest))
        self.assertEqual(control.rebind(json.loads(json.dumps(plan)), **self.inputs), plan)

    def test_ordinary(self):
        for seq in ([], [0], [5], [16], [17, 18], [24]):
            self.assertIsNone(self.choose(seq))
        for at in (0, 287, 288, 575, 576, 0xf60, 0xfc0):
            self.assertIsNone(self.choose(live=[[at,at+1]]))
        self.assertTrue(self.choose(live=[[0xf80,0xfa0]]))
        for patch in (dict(q6_down_backing="stock"), dict(q4s_mask=0),
                      dict(strip_zhash="stale"), dict(q4s_backing="qi")):
            self.assertIsNone(self.choose(program=dict(self.inputs["program"], **patch)))
        for name in ("native.c", "tinybrain.c", "packed_kernels.c"):
            self.assertEqual(control.apply(Path(name), "original", plan=None), "original")

    def test_malformed(self):
        for seq in ([17,17], [23,17], [-1], [True], ["17"]):
            with self.assertRaises(ValueError):
                self.choose(seq)
        for live in (None, [[0,0]], [[False,12]], [[-1,1]], [[1,4097]]):
            with self.assertRaises(ValueError):
                self.choose(live=live)

    def test_unsupported_geometry_keeps_incumbent(self):
        desc = self.inputs["description"]
        for top_k in (1, 3, 5, 8):
            self.assertIsNone(self.choose(description=dict(desc, top_k=top_k)))
        q4, half = desc["expert_layers"]
        for change in (dict(bands=11), dict(bands=6, rows=128, valid_bytes=53760,
                                            padded_bytes=53760),
                       dict(cols=768, valid_bytes=40320, padded_bytes=40448),
                       dict(format=1), dict(lookup_role=5), dict(padded_bytes=27648)):
            with self.subTest(change=change):
                role = dict(half["roles"]["down"], **change)
                other = dict(half, roles=dict(down=role))
                shape = dict(desc, expert_layers=[q4, other])
                self.assertIsNone(self.choose(description=shape))
        self.assertTrue(self.choose())

    def test_link_and_custody(self):
        plan = self.choose()
        nm = self.inputs["nm"]
        with self.assertRaises(ValueError):
            control.rebind(plan, **self.inputs, final=True)
        for section in ("d", "r"):
            final = dict(self.inputs, nm=nm + f"800a0000 00000002 {section} q6hc_masks\n")
            self.assertEqual(control.rebind(plan, **final, final=True), plan)
        with self.assertRaises(ValueError):
            control.rebind(plan, **dict(self.inputs, nm=nm + "800605f0 00000001 r q6hc_masks\n"), final=True)
        for patch in (dict(lease=[[0,288]]), dict(masks=[1,8]), dict(grant="partial"),
                      dict(generation="address"), dict(epochs=[17]),
                      dict(live=[[288,289]]), dict(fanout=2)):
            with self.assertRaises(ValueError):
                control.rebind(dict(plan, **patch), **final, final=True)
        moved = nm.replace("800c0000", "800d0000")
        with self.assertRaises(ValueError):
            control.rebind(plan, **dict(self.inputs, nm=moved))
        self.assertEqual(self.choose(nm=moved)["activation_phys"], 0xd0000)
        self.assertIsNone(self.choose(nm=nm.replace("800c0000", "80340000")))
        self.assertIsNone(self.choose(nm=nm.replace("800c0000", "800c0008")))

    def test_real_matrix_anchors(self):
        path = STAGED/"all_projection.inc"
        src = control.apply(path.with_name("tinybrain.c"), path.read_text(), plan=self.choose())
        wanted = ("q6hc_input || packed_sp.failed", "tb_pk_prepare(", "!q6hc_prepared(",
                  "q6hc_row=row;", "tb_pk_project(", "q6hc_close(&packed_sp,true",
                  "q6hc_close(&packed_sp,false")
        self.assertEqual(sorted(wanted, key=src.index), list(wanted))
        self.assertNotIn("q6h_report", src)


if __name__ == "__main__":
    unittest.main()

# rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
