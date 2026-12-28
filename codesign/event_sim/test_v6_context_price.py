"""Verify physical registration, signed comparisons and the two KV planes."""
from copy import deepcopy
import unittest

from scripts.test_v6_qkv_context import DISTRIBUTION, TARGET, receipt, runner
from .v6_context_price import compare
from .v6_kv_append_price import LIVE, TILE_ROM, TILE_TARGET
from .v6_layer_window import PHASES
from .v6_stream_price import PINS, score


def capture(physical=True, *, distribution=False):
    target = DISTRIBUTION if distribution else TARGET
    return dict(target=target, state=target, status="complete", evidence="physical-capture",
                readback_verified=True, sram_before="test", sram_after="test", rom_zhash=PINS[target],
                result=runner.logs.verify(target, receipt(physical, -2199975, distribution=distribution)))


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = capture()

    def test_context_geometry(self):
        self.assertEqual(runner.IMAGES[TARGET][1], PINS[TARGET])
        s = score(self.source)
        self.assertEqual(len(s["samples"]), 44)
        self.assertEqual([r["id"] for r in s["diagnostic_samples"]], [44, 45])
        self.assertEqual([r["ids"] for r in s["pairs"]["c34_minus_t34"]],
                         [[4, 3], [17, 18], [26, 25], [39, 40]])
        self.assertEqual([r["ids"] for r in s["pairs"]["t65_minus_t64"]],
                         [[7, 6], [14, 15], [29, 28], [36, 37]])
        self.assertEqual(set(s["curves"]["c"]), {"34"})
        self.assertEqual(len(s["curves"]["t"]), 10)
        self.assertEqual(s["metrics"]["t65_total"], 44000)
        self.assertEqual(s["metrics"]["t65_rotary_append_poll"], 300)
        self.assertEqual(s["metrics"]["t65_with_pre"], 44790)
        self.assertEqual(s["metrics"]["t34_reader"], 200)
        for cells in s["middle"].values():
            for p in cells.values():
                self.assertEqual(sum(p[k] for k in PHASES), p["total"])
        for d in s["diagnostic"].values():
            self.assertEqual(sum(d["parts"].values()), 14000)
            self.assertEqual(sum(d["qkv"]["parts"].values()), 30000)
            self.assertEqual(d["joins"]["tag_visits"], 96)
            self.assertEqual(d["joins"]["busy_wait"],
                             d["qkv"]["parts"]["busy_join_idle"]+d["parts"]["busy_join_idle"])
            self.assertEqual(d["busy"], 10)
            self.assertEqual([p["join_phase"] for p in d["o_pi"][:3]],
                             ["post-append", "post-reader", "post-prep"])
            self.assertEqual([p["band"] for p in d["o_pi"] if p["cache_lines"]], [4, 8])

    def test_bounded_comparison(self):
        s = score(self.source)
        layer = dict(s, target="v6-qkv-layer", rom_zhash=PINS["v6-qkv-layer"],
                     samples=[row for row in s["samples"] if row["reader_impl"] == "c"])
        tiles = dict(s, target=TILE_TARGET, rom_zhash=TILE_ROM,
                     curves={"t": {str(n): {"wall": 10*n} for n in LIVE}})
        rows = compare(s, tiles, layer)["rows"]
        self.assertEqual(rows["34"]["isolated"], 340)
        self.assertEqual(rows["34"]["point"], 200)
        self.assertEqual(rows["64"]["ratio"], round(640*200/340))
        self.assertEqual(rows["65"]["ratio"], 650)
        self.assertEqual(rows["65"]["minus_point"], -450)
        with self.assertRaises(ValueError):
            compare(s, dict(tiles, rom_zhash="not-the-tile-panel"), layer)

    def test_distribution_pairs(self):
        self.assertEqual(runner.IMAGES[DISTRIBUTION][1], PINS[DISTRIBUTION])
        src = capture(distribution=True)
        for c in src["result"]["cases"]:
            if c["dist"] == "r":
                delta = 0 if c["diag"] else c["live"]
                c["phase"]["attention_end"] = (c["phase"]["attention_end"]+delta) % 2**32
        s = score(src)
        self.assertEqual(len(s["samples"]), 80)
        self.assertEqual(set(s["diagnostic"]), {"q34", "r34", "q65", "r65"})
        self.assertEqual([r["ids"] for r in s["pairs"]["r128_minus_q128"]],
                         [[19,18], [20,21], [59,58], [60,61]])
        self.assertEqual(s["metrics"]["r128_minus_q128_reader"], 128)
        self.assertEqual(s["metrics"]["r34_minus_q34_nonreader"], -34)
        self.assertEqual(s["metrics"]["r65_minus_q65_total"], 0)
        self.assertEqual(s["metrics"]["q128_skip"], 894)
        self.assertEqual(s["metrics"]["r128_skip"], 0)
        for cells in s["middle"].values():
            self.assertEqual(len(cells), 10)
            for p in cells.values():
                self.assertEqual(sum(p[k] for k in PHASES), p["total"])
        src["result"]["cases"][1]["branch"]["skip"] = 1
        with self.assertRaisesRegex(ValueError, "census"):
            score(src)
        with self.assertRaises(ValueError):
            score(capture(False, distribution=True))

    def test_pair_sign_and_diag_exclusion(self):
        src = deepcopy(self.source)
        for c in src["result"]["cases"]:
            delta = (90 if c["diag"] else 40 if c["reader"] == "c" else 10 if c["live"] == 65 else 0)
            c["phase"]["attention_end"] = (c["phase"]["attention_end"]+delta) % 2**32
        s = score(src)
        self.assertEqual(s["metrics"]["c34_minus_t34_reader"], 40)
        self.assertEqual(s["metrics"]["t65_minus_t64_reader"], 10)
        self.assertEqual(s["metrics"]["t65_minus_t64_nonreader"], -10)
        self.assertEqual(s["metrics"]["t65_minus_t64_total"], 0)
        self.assertEqual(s["diagnostic_samples"][1]["reader"], 290)
        self.assertEqual(s["curves"]["t"]["65"]["reader_mean"], 210)
        self.assertEqual(s["curves"]["t"]["34"]["reader_max"], 200)

    def test_reject_bad_state(self):
        with self.assertRaises(ValueError):
            score(capture(False))
        for path, change in [
            (("plan", "high"), 0x15d3e0), (("lease", "heap"), 0xb93e1),
            (("cases", 4, "reader"), "t"), (("cases", 22, "pre", "seed"), 0),
            (("cases", 6, "live"), 65), (("cases", 7, "total"), 43999),
            (("cases", 11, "o_lines"), 0), (("cases", 28, "check", "kv_bad"), 1),
            (("cases", 44, "diag"), 0), (("cases", 45, "pi", 1, "dst"), 0),
        ]:
            src = deepcopy(self.source)
            target = src["result"]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = change
            with self.subTest(path=path), self.assertRaises(ValueError):
                score(src)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.267
