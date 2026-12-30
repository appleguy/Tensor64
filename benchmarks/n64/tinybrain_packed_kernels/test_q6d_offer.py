"""Small synthetic linked-plan checks, without a guest or service-price assumption."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "tinybrain_staged_native")]
from linked_pages_v8 import replay, Q4S_ARTIFACTS
from q6d_offer import offer, PIN


class ResidentOffer(unittest.TestCase):
    def setUp(self):
        epochs = ((("up", 1),), (("down_q6", 12),))
        plan = replay(epochs, 63, strip="scheduled", q4s="qw", q6_down="scheduled")
        base = 0x80040000
        plan.update(strip_backing="scheduled", strip_zhash=PIN, q6_down_backing="scheduled",
                    q4s_backing="qw", q4s_zhash=Q4S_ARTIFACTS["qw"][1], epochs=epochs,
                    binding_backings={"strip": (hex(base), hex(base+1720), "0x0")})
        visits = plan["visits"][1:]
        for row in visits:
            row.update(impl="strip", backing=base, pc=0)
        self.args = dict(program=plan, visits=visits, activation_phys=0x120000,
                         generation=1, epoch=7, fanout=1,
                         role=dict(lookup_role=7, format=2, bands=12, rows=64,
                                   cols=512, valid_bytes=26880, padded_bytes=27136))

    def test_cold_once_and_persistent_slices(self):
        got = offer(**self.args, live=((0xf80, 0xfa0),))
        self.assertEqual((got.generation, got.epoch), (1, 7))
        self.assertEqual(got.lease, ((0, 288), (288, 576)))
        self.assertEqual(got.slab_pcs, ((0, 0),) + ((92, 92),)*11)
        self.assertEqual(len(got.calls), 12)
        for i, call in enumerate(got.calls):
            page, spans, inputs = call.bind()
            self.assertEqual(page, "strip")
            self.assertEqual((dict(spans)["activation"], dict(spans)["activation1"]), got.lease)
            self.assertEqual(inputs, ((0x120000, 0, 288), (0x120120, 288, 288)) if i == 0 else ())

    def test_reject_unreserved_or_ambiguous(self):
        for key, values in dict(fanout=(0, 2, True), generation=(0, -1, 2**32), epoch=(0, 2**32),
                                activation_phys=(-16, 0x120008, 0x7ff980, 0x80120000),
                                live=(((0x11f, 0x120),), ((0x120, 0x121),), ((0x23f, 0x240),)),
                                visits=(self.args["visits"][:11], self.args["visits"][::-1])).items():
            for v in values:
                with self.subTest(key=key, v=v):
                    self.assertIsNone(offer(**{**self.args, key: v}))

    def test_pin_geometry_and_phases(self):
        plan = self.args["program"]
        for obj, changes in [
            (plan, dict(strip_zhash="other", q4s_backing="qi", q6_down_backing="stock")),
            (self.args["role"], dict(lookup_role=6, bands=11, rows=104, cols=768,
                                     format=1, valid_bytes=26879, padded_bytes=26880)),
            (plan["pages"][2], dict(size=928, address=8)),
            (plan["visits"][3], dict(load=True, constants=32, op="scan", backing=0x80000000,
                                     role="head", pc=92, epoch=3, request=99)),
            (plan["drains"][0], dict(after=1)),
            (plan["drains"][1], dict(after=11, invalidate="high")),
        ]:
            for key, val in changes.items():
                with self.subTest(key=key, val=val):
                    old, obj[key] = obj[key], val
                    self.assertIsNone(offer(**self.args))
                    obj[key] = old
        plan["visits"].insert(5, dict(plan["visits"][0]))
        self.assertIsNone(offer(**self.args))


if __name__ == "__main__":
    unittest.main()

# rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
