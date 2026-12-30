"""TBJP placement, guarded slots and fanout over synthetic b18 sessions."""
from pathlib import Path
import re
import unittest

from joint_placement_receipt import PLACE_PIN, placement_pin, plan_rows, validate
from live_slots_receipt import decode_wave
from test_joint_receipt import sample as joint


def diagnostic():
    # The diagnostic moves one existing Q4 slot from L2 to L4. Use the
    # incumbent layout as an independent fixture without a solver checkout.
    layout = Path(__file__).with_name("multi_layout.inc").read_text()
    payloads = [[int(x, 16) for x in re.findall(r"0x[0-9a-f]+", row)]
                for row in layout.splitlines() if "{0x" in row]
    payloads[4].insert(0, payloads[2].pop())
    layers, slots = [], []
    for layer, bases in enumerate(payloads):
        half = layer in (0, 3, 6, 9, 10, 11)
        ids = []
        for base in bases:
            end = base + (784384 if half else 686080)
            ids.append(len(slots))
            slots.append(dict(id=ids[-1], group="HALF" if half else "Q4",
                              payload=[base, end], guard_before=base-4, guard_after=end))
        layers.append(dict(layer=layer, slots=ids))
    return dict(schema="tick-placement-v1", address_space="cart_pi_absolute",
                publication="prefill_once_through_stop", layers=layers, slots=slots)


def sample(tokens=(31928, 21661, 25, 7)):
    rows = joint(tokens).replace("TBJG,", "TBJP,").replace("tbjg28", "tbjp29").splitlines()
    # The two swapped layers have identical synthetic demand and format,
    # so EXP and JOINT must stay unchanged.
    for i, row in enumerate(rows):
        if ",WAVE," in row:
            if ",l=2," in row:
                rows[i] = row.replace("q=3", "q=2").replace("012o", "01oo")
            elif ",l=4," in row:
                rows[i] = row.replace("q=2", "q=3").replace("01oo", "012o")
    start = next(i for i, row in enumerate(rows) if ",WAVE," in row)
    rows[start:start] = plan_rows(diagnostic())
    return "\n".join(rows)


class TestPlacement(unittest.TestCase):
    def test_empty_and_full_layer_quota(self):
        quotas = [0, 4] + [3] * 8 + [2] * 2
        for layer, next_slots, hit, fill, bypass in (
                (0, "oooo", 0, 0, 15), (1, "0123", 15, 15, 0)):
            cold = decode_wave(
                f"TBLS,WAVE,i=1,l={layer},q={quotas[layer]},prior=oooo,next={next_slots},"
                "fan=nnnn00000000000000000000",
                1, layer, [24] * 4, fixed=True, quotas=quotas,
            )
            warm = decode_wave(
                f"TBLS,WAVE,i=2,l={layer},q={quotas[layer]},prior={next_slots},next={next_slots},"
                "fan=111100000000000000000000",
                2, layer, cold["next"], fixed=True, quotas=quotas,
            )
            self.assertEqual((cold["fill"], cold["bypass"], warm["hit"], warm["bypass"]),
                             (fill, bypass, hit, bypass))

    def test_registered_layout(self):
        self.assertEqual(placement_pin(plan_rows(diagnostic())), PLACE_PIN)
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            raw = sample(tokens)
            result = validate(raw.splitlines())
            self.assertEqual(result["media"]["build"], "tbjp29")
            self.assertEqual(result["terminal"], raw.splitlines()[-1])
            self.assertEqual(result["placement"]["quotas"], [3,3,2,3,3,2,3,2,2,3,3,3])
            self.assertEqual(len(result["placement"]["slots"]), 32)
            self.assertEqual([p["joint"]["early"] for p in result["phases"][1:]],
                             [3068, 728, 1248, 416][:len(tokens)])

    def test_reject_wrong_placement(self):
        raw = sample()
        first, second = plan_rows(diagnostic())[:2]
        # Swapping payloads together with their guards preserves shape,
        # alignment and disjointness. Only the linked pin distinguishes it.
        moved = diagnostic()
        moved["layers"][0]["slots"][:2] = [1, 0]
        with self.assertRaisesRegex(ValueError, "registered placement"):
            validate(raw.replace(first+"\n"+second, "\n".join(plan_rows(moved)[:2])))
        for bad in (joint(), raw.replace(first+"\n", ""), raw.replace(first, first+"\n"+first),
                    raw.replace(first, first.replace("rank=0", "rank=1")),
                    raw.replace(first, first.replace("ok=1", "ok=0")),
                    raw.replace(first, first.replace("bytes=784384", "bytes=686080")),
                    raw.replace(first, first.replace("lo=120207fc", "lo=120207f8")),
                    raw.replace(",l=2,q=2,", ",l=2,q=3,", 1),
                    raw.replace("next=012o", "next=102o", 1),
                    raw.replace("prior=01oo,next=01oo", "prior=01oo,next=31oo", 1),
                    raw.replace("early=728", "early=729"), raw.replace("tbjp29", "tbjg28")):
            self.assertNotEqual(bad, raw)
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
