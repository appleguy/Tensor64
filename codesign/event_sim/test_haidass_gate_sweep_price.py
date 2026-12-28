"""Synthetic HGS timing, mirrored reductions and paid-service tests."""
import unittest
from . import haidass_gate_sweep_price as price
from scripts.test_haidass_gate_sweep_log import receipt


def fixture():
    result = price.hgs.verify(receipt().decode().splitlines())
    return dict(result=result, status="complete", phase="done", evidence="physical-capture",
                action="capture", readback_verified=True, sram_before="ok", sram_after="ok",
                target=price.TARGET, rom_zhash=price.PIN, rom_bytes=price.SIZE,
                terminal=price.hgs.END, revision="synthetic", firmware=[2,20,2])


class Scoring(unittest.TestCase):
    def test_full_partition_wrap_and_isolated_prices(self):
        d = price.score(fixture(), "synthetic")
        self.assertEqual(d["source"], "synthetic")
        self.assertEqual(d["metrics"]["active"], 156)
        self.assertEqual(d["metrics"]["tail_sites"], 78)
        self.assertEqual(d["metrics"]["checked_words"], 372736)
        self.assertEqual(d["sites"][1]["cut"]["bytes"], 33792)
        self.assertEqual(d["sites"][8]["base"], 6962928)
        self.assertEqual(d["sites"][14]["out"], 18944)
        self.assertEqual(d["sites"][14]["outputs"], 192)
        for row in d["decomposition"]:
            x = row["counts"]
            self.assertEqual((x["ingress"], x["ingress_gaps"]), (800, 280))
            self.assertEqual((x["interstitial"], x["gaps"]), (480, 1060))
            self.assertEqual((x["prep"], x["reformat"]), (220, 160))
            self.assertEqual((x["wide"], x["wide_paid"]), (4060, 4280))
            self.assertEqual(x["brackets"], 4570)
            self.assertEqual(x["full"], 7190)
            self.assertEqual(x["charged"], 6110)
            self.assertEqual(x["pack_cpu"], 160 if row["arm"] == "c" else 0)
            self.assertEqual(x["pack_wait"], 50 if row["arm"] == "d" else 0)
        first, active, tail = (d["rates"][i] for i in (0,1,14))
        self.assertEqual((first["c"]["launch"], first["c"]["wire"], first["c"]["charged"]),
                         (0, 0, 510))
        self.assertEqual(active["c"]["launch"] + active["c"]["wire"], 200)
        self.assertEqual(active["d"]["launch"] + active["d"]["wire"], 130)
        self.assertEqual((active["c"]["tail"], active["d"]["tail"]), (0, 10))
        self.assertEqual((active["d"]["run"], active["d"]["wall"]), (250, 290))
        self.assertEqual((tail["d"]["cmd0"], tail["d"]["cmd1"]), (160, 130))
        for a in "cd":
            self.assertEqual(sum(r[a]["charged"] for r in d["rates"]), 4570)

    def test_warmups_and_mirrored_deltas(self):
        record = fixture()
        for row in record["result"]["cases"]:
            if row["arm"] == "c":
                amount = 100 if row["warmup"] else row["id"]
                # Charge only the last c command return. The panel, incoming
                # reads and the other 14 brackets cannot be charged again.
                row["slabs"][-1]["wall1"] += amount
                row["slabs"][-1]["wall"] += amount
                for key in ("full1","charged","full","wall"):
                    row[key] += amount
        d = price.score(record)
        self.assertEqual([x["ids"] for x in d["paired"]["pairs"]],
                         [[2,3],[5,4],[6,7],[9,8],[10,11],[13,12]])
        self.assertEqual(d["paired"]["median"]["full"], 7.5)
        self.assertEqual(d["paired"]["median"]["brackets"], 7.5)
        self.assertEqual(d["paired"]["median"]["wide_paid"], 0)
        self.assertEqual(d["metrics"]["cd_tail_m_wins"], 6)
        self.assertEqual(d["paired"]["max"]["charged"], 13)
        self.assertEqual(d["rates"][-1]["c"]["wall"], 298)

    def test_excluded_serial_charge(self):
        record = fixture()
        for row in record["result"]["cases"]:
            if row["arm"] == "d":
                read = row["reads"][10]
                read["pi1"] += 5
                read["pi"] += 5
                read["pi_poll_width"] += 5
        d = price.score(record)
        p = d["paired"]["median"]
        self.assertEqual((p["interstitial"],p["gaps"]), (-5,5))
        self.assertEqual((p["brackets"],p["charged"],p["wide_paid"]), (0,0,0))

    def test_wrong_capture_or_order(self):
        for name in ("terminal","rom_zhash","sram_after","readback_verified"):
            r = fixture()
            r[name] = False
            with self.assertRaises(ValueError):
                price.score(r)
        for key in ("warmup","charged","full","reformat"):
            r = fixture()
            r["result"]["cases"][2][key] += 1
            with self.assertRaises(ValueError):
                price.score(r)
        for key in ("dest","original","bytes","cart"):
            r = fixture()
            r["result"]["cuts"][10][key] += 1
            with self.assertRaises(ValueError):
                price.score(r)

    def test_overlapping_or_invalid_intervals(self):
        for key in ("pi","piece","tail","work","wall1","at_sp"):
            r = fixture()
            r["result"]["cases"][0]["slabs"][1][key] += 1
            with self.assertRaises(ValueError):
                price.score(r)
        r = fixture()
        row = r["result"]["cases"][0]
        read = row["reads"][10]
        for k in ("wall0","len0","len1","pi_prev","pi1"):
            read[k] -= 50
        with self.assertRaisesRegex(ValueError, "premature PI reissue"):
            price.score(r)
        r = fixture()
        r["result"]["cases"][1]["check"]["guard_bad"] = 1
        with self.assertRaisesRegex(ValueError,"failed matrix checks"):
            price.score(r)


if __name__ == "__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.157
