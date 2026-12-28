"""Offline V6KV scorer tests using the shared decoder's synthetic stream."""
import unittest

from . import v6_k3_stripe_price as price
from scripts.test_v6_k3_stripe import decode, receipt


class Relocated(unittest.TestCase):
    def test_measurements_are_bound_to_the_code_placement(self):
        case = fixture()
        raw = receipt().replace(b"V6KV,", b"V6KC,").replace(b"v6kvs28", b"v6kvc28")
        result = decode(raw, price.COLOR_TARGET)
        case.update(result=result, terminal=result["terminal"], target=price.COLOR_TARGET, state=price.COLOR_TARGET)
        with self.assertRaises(ValueError):
            price.score(case)
        case["rom_zhash"] = price.COLOR_ROM
        data = price.score(case)
        self.assertEqual((data["target"], data["rom_zhash"]), (price.COLOR_TARGET, price.COLOR_ROM))
        self.assertEqual(data["paired"], price.score(fixture())["paired"])
        baseline = price.score(fixture())
        price.placement_change(baseline, data)
        self.assertEqual(data["metrics"]["placement_c_total"], 0)
        with self.assertRaises(ValueError):
            price.placement_change(data, baseline)
        baseline["cases"][4]["arm"] = "l"
        with self.assertRaises(ValueError):
            price.placement_change(baseline, data)


def fixture(busy=False):
    result = decode(receipt(busy=busy))
    return dict(action="capture", status="complete", phase="done", evidence="physical-capture",
                target=price.TARGET, state=price.TARGET, rom_zhash=price.ROM, rom_bytes=price.ROM_BYTES,
                readback_verified=True,
                sram_before="test", sram_after="test", result=result, terminal=result["terminal"],
                revision="synthetic", firmware=[2,20,2])


class StripePrice(unittest.TestCase):
    def test_shared_seam_read_and_clock_wrap(self):
        raw = fixture()
        self.assertEqual(raw["result"]["cases"][1]["seam_lo"], 0)
        c, p, low = [price.decompose(row) for row in raw["result"]["cases"][:3]]
        for row in (c,p,low):
            x = row["counts"]
            self.assertEqual((x["ready"], x["total"]), (1750,1760))
            self.assertEqual((x["issue"], x["clear"], x["seam"]), (30,30,10))
            self.assertEqual((x["k2"], x["k3"], x["v_first"], x["v_last"]), (20,80,240,290))
            self.assertEqual(x["total"], sum(x[k] for k in price.ADDITIVE))
            self.assertEqual(x["unresolved"], sum(g["count"] for g in row["gaps"]))
        self.assertEqual(c["counts"]["join"], 60)
        self.assertEqual(c["counts"]["k3_cpu"], 40)
        self.assertEqual(c["pi"]["v1h"]["overlap"]["v_last"], 290)
        self.assertEqual(c["pi"]["k3"]["overlap"]["v_first"], 0)
        self.assertEqual(p["pi"]["v1h"]["overlap"]["k3"], 80)
        self.assertEqual(p["pi"]["k3"]["overlap"]["v_first"], 240)
        self.assertEqual(low["pi"]["v1l"]["overlap"]["v_last"], 290)
        for row, part in ((p,"k3"),(low,"v1h")):
            self.assertTrue(row["pi"][part]["seam_observation"])
            self.assertEqual(row["pi"][part]["observed_join"], 20)
            self.assertEqual(row["counts"][part+"_join"], 10)
            self.assertEqual(row["counts"][part+"_cpu"], 30)
            self.assertEqual(row["counts"]["join"], 50)

    def test_busy_keeps_serial_fallback(self):
        report = price.score(fixture(busy=True))
        self.assertEqual(report["metrics"]["timed_pi_bytes"], 80640)
        for alt in "pl":
            self.assertEqual(report["metrics"][alt+"_hits"], 0)
            self.assertEqual(report["metrics"][alt+"_fallbacks"], 3)
            self.assertEqual(report["paired"][alt]["ties"], 3)
            self.assertEqual(report["paired"][alt]["median"]["total"], 0)
        c,p,low = report["cases"][:3]
        self.assertFalse(c["fallback"])
        for row in (p,low):
            self.assertTrue(row["fallback"])
            self.assertEqual(row["counts"]["join"], 60)
        self.assertEqual(p["pi"]["k3"]["overlap"]["v_last"], 290)
        self.assertEqual(low["pi"]["v1l"]["overlap"]["v_last"], 0)

    def test_mirrored_triplets_and_signed_losses(self):
        raw = fixture()
        extra = {"c":(0,20,20,20), "p":(50,8,22,0), "l":(0,10,0,21)}
        for row in raw["result"]["cases"]:
            fee = extra[row["arm"]][row["id"]//3]
            row["total"] += fee
            for k in ("ready","end"):
                row[k] = (row[k]+fee) % 2**32
        report = price.score(raw)
        cp, cl, pl = [report["paired"][k] for k in ("p","l","p_l")]
        self.assertEqual([p["ids"] for p in cp["pairs"]], [[0,1],[5,4],[7,6],[10,11]])
        self.assertEqual([p["included"] for p in cp["pairs"]], [False,True,True,True])
        self.assertEqual([p["difference"]["total"] for p in cp["pairs"]], [-50,12,-2,20])
        self.assertEqual([p["difference"]["total"] for p in pl["pairs"]], [50,-2,22,-21])
        self.assertEqual((cp["median"]["total"], cp["all_median"]["total"]), (12,5))
        self.assertEqual((cp["wins"], cp["losses"], cl["wins"], pl["wins"]), (2,1,2,1))
        # The idle check occupies 10 ticks within the candidate's K3 join.
        self.assertEqual((cp["median"]["join"], cp["median"]["unresolved"]), (10,2))
        self.assertEqual(report["metrics"]["c_p_saved_ms"], 12/46875)

    def test_reject_wrong_receipt_and_reused_poll(self):
        for key in ("rom_zhash","rom_bytes","sram_after","readback_verified","terminal"):
            r = fixture()
            r[key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                price.score(r)
        for mutate in ("hit","guard","address","window","seam","chronology","fallback"):
            r = fixture()
            data = r["result"]
            row = data["cases"][1]
            if mutate == "hit":
                row["hit"] = 0
            elif mutate == "guard":
                row["check"]["guard_bad"] = 1
            elif mutate == "address":
                data["geometry"]["v1l"]["dst"] += 16
            elif mutate == "window":
                data["profiles"][1]["window"] = row["total"]
            elif mutate == "seam":
                row["pi"][0]["join"] += 1
            elif mutate == "chronology":
                row["k3_lo"] = row["v_last_lo"]
            else:
                r["result"] = decode(receipt(physical=False))
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                price.score(r)

    def test_calendar_is_separate_from_measured_wall(self):
        trace = dict(id="b01", step=1, live=34, hz=price.HZ, decode_value=dict(mode="stripe32"),
                     spans=[[0,10,[],"L3 K3 part 1/1 · 28416 B issue"],
                            [10,60,[],"L3 K3 part 1/1 · 28416 B transfer"],
                            [10,45,[],"L3 K2 × row · exact Q4"],
                            [80,130,[],"L3 V1 part 1/2 · 34816 B transfer"],
                            [80,200,[],"L3 V0 × row · ordered FP32"],
                            [220,240,[],"L3 V1 part 2/2 · 17408 B transfer"],
                            [240,245,[],"L3 V1 part 2/2 · 17408 B join"]])
        r = price.score(fixture(), trace)
        ref = r["trace_reference"]
        self.assertEqual((ref["wall"], ref["k3_after_k2"], ref["v1_low_wire"]), (245,15,20))
        self.assertEqual(r["paired"]["p"]["median"]["total"], 0)
        trace["spans"][2][1] = 65
        with self.assertRaises(ValueError):
            price.trace_reference(trace)


if __name__ == "__main__":
    unittest.main()

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.194
