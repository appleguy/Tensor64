"""Synthetic paired HCG accounting, wraparound and substitution checks."""
import unittest

from . import haidass_consecutive_gate_price as price
from .test_haidass_gate_sweep_price import fixture as hgs_fixture
from scripts.test_haidass_consecutive_gate_log import receipt


def fixture():
    return dict(result=price.hcg.verify(receipt()), status="complete", phase="done", action="capture",
                evidence="physical-capture", readback_verified=True, sram_before="ok", sram_after="ok",
                target=price.TARGET, rom_zhash=price.PIN, rom_bytes=2572288, terminal=price.hcg.END,
                revision="synthetic", firmware=[2,20,2])


class ConsecutivePrice(unittest.TestCase):
    def test_equal_work_and_disjoint_wall(self):
        data = price.score(fixture(), "synthetic")
        self.assertEqual(data["source"], "synthetic")
        self.assertEqual(data["hz"], 46875000)
        self.assertEqual([data["metrics"][k] for k in ("active", "active_bytes", "second_bytes",
                         "checked_words", "setup_clear", "tail_sites")], [228, 825600, 147552, 1118208, 12, 180])
        self.assertEqual([len(data[k]) for k in ("sites", "groups", "slabs", "pi_sites")], [45,3,15,19])
        for r in data["decomposition"]:
            x = r["counts"]
            self.assertEqual((x["ingress"], x["ingress_gaps"]), (800, 200))
            self.assertEqual((x["tail"], x["issue"], x["pi"], x["tail_m"]), (150,380,1960,960))
            self.assertEqual(x["full"], 1000+x["prep"]+x["wall"]+x["bridge"])
            self.assertEqual(x["charged"], sum(s["charged"] for s in r["pairs"]))
            self.assertEqual(x["charged"], x["gaps"]+x["reformat"]+sum(c["wall"] for c in r["commands"]))
            self.assertEqual(x["wide"], sum(s["charged"] for s in r["slabs"][:14]))
            self.assertEqual(x["wide_paid"], sum(s["brackets"] for s in r["pairs"][:42]))
            self.assertEqual(r["pi"][0]["slack"], -10)
            self.assertEqual(r["pi"][1]["slack"], 0)
            self.assertEqual(r["pi"][6]["setup_clear"], 1)
            self.assertEqual(r["pi"][6]["width"], 30)
            self.assertEqual([x[k] for k in ("charged", "reformat", "pack_wait", "wall", "bridge")],
                             [15230,780,0,13090,1180] if r["arm"] == "c" else [8090,390,150,6690,920])
        self.assertEqual(data["pi_sites"][1]["cut"]["piece"], 11)
        self.assertEqual(data["pi_sites"][1]["arms"]["c"]["median"]["i"], 2)
        self.assertEqual(data["pi_sites"][1]["arms"]["d"]["median"]["i"], 4)
        self.assertEqual(data["disputed"]["paired"]["median"]["slab_charged"], 5*480)
        self.assertEqual(data["paired"]["median"]["charged"], 7140)

    def test_pairs_exclude_warmup_and_keep_extreme(self):
        record = fixture()
        for row in record["result"]["cases"]:
            if row["arm"] == "c":
                amount = 100 if row["warmup"] else row["id"]
                cmd = row["cmds"][-1]
                cmd["end"] += amount
                cmd["wall"] += amount
                for k in ("full1", "full", "charged"):
                    row[k] += amount
        data = price.score(record)
        self.assertEqual([v["ids"] for v in data["paired"]["pairs"]],
                         [[2,3],[5,4],[6,7],[9,8],[10,11],[13,12]])
        self.assertEqual(data["warmup"]["paired"]["median"]["tail_m"], 100)
        self.assertEqual(data["metrics"]["cd_charged"], 7147.5)
        self.assertEqual(data["metrics"]["cd_tail_m"], 7.5)
        self.assertEqual(data["metrics"]["cd_wide"], 7140)
        self.assertEqual([b["ids"] for b in data["paired"]["blocks"]],
                         [[2,3,4,5],[6,7,8,9],[10,11,12,13]])
        self.assertEqual([b["difference"]["charged"] for b in data["paired"]["blocks"]],
                         [7143.5, 7147.5, 7151.5])
        self.assertEqual(data["extreme"]["ids"], [2,3])

    def test_five_reads_are_joint_and_keep_sd_external(self):
        layout = dict(groups=6, c=dict(charged=9000, elapsed=10689, excluded=[dict(start=5, end=1694)]),
                      projection=dict(pair_mid=dict(count=2000, saved=7000),
                                      pair_drain=dict(count=2250, saved=6750)))
        isolated = price.sweep.score(hgs_fixture())
        d = price.score(fixture(), layout=layout, hgs=isolated)
        self.assertEqual(d["comparison"]["isolated_five_serial"]["c"]["median"]["pi"], 400)
        self.assertEqual(d["comparison"]["projected_drain"], 250)
        self.assertEqual(d["comparison"]["prediction"]["pair_mid"]["residual"], 140)
        self.assertEqual(d["metrics"]["cd_charged"], 7140)
        layout["projection"]["pair_mid"]["count"] += 1
        with self.assertRaisesRegex(ValueError, "prediction"):
            price.score(fixture(), layout=layout, hgs=isolated)

    def test_invalid_capture_or_partition(self):
        record = fixture()
        row = record["result"]["cases"][1]
        for obj, key in ((record, "readback_verified"), (record, "rom_zhash"), (record, "sram_after"),
                         (record["result"], "timing_usable"), (record["result"]["profiles"][0], "fast_end")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                saved = obj[key]
                obj[key] = 0
                try:
                    price.score(record)
                finally:
                    obj[key] = saved
        for obj, key in ((record["result"]["rows"][2], "paired"), (record["result"]["cuts"][25], "bytes"),
                         (row, "wide1"), (row, "full"), (row, "reformat"), (row, "warmup"),
                         (row["check"], "carrier_bad"), (row["packs"][1], "pack1"),
                         (row["prep"][1], "imem"), (row["pi"][1], "piece"), (row["pi"][0], "tail"),
                         (row["pi"][2], "pi_prev"), (row["reads"][3], "pi"),
                         (row["cmds"][4], "wait"), (row["cmds"][5], "slab")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                obj[key] += 1
                try:
                    price.score(record)
                finally:
                    obj[key] -= 1


if __name__ == "__main__":
    unittest.main()

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.177
