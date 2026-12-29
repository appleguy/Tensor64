"""Cross-check IMEM, cache and RDRAM alternatives on a small Tick guest."""
import unittest
from dataclasses import replace
from pathlib import Path
import json

from codesign.tick_e2e.joint_homes import select
from codesign.tick_e2e.joint_precision import Geometry, Access, Precision, metrics
from codesign.tick_e2e.precision_check import check
from homes_g3 import fixture, programs

BASE = 0x80000000
GEOMETRY = Geometry(BASE, 8, 1 << 20, 2048, 32, 512, 16, 512)


def contacts(wave, plan, detail):
    # Synthetic contacts, deliberately favoring opposite choices. The hot
    # line aliases the first landing. The SP stream shares the second bank.
    start = wave.grants["rdram"].windows[0][0]
    yield Access(0, 1, "W", BASE + 0x4000, 4)
    yield Access(1, 17, "PI", start, 512)
    yield Access(1, 17, "SP", BASE + 0x100000, 128)
    yield Access(17, 18, "R", start, 4)
    yield Access(18, 19, "R", BASE + 0x4000, 4)


def prices(**cost):
    return Precision(GEOMETRY, ((BASE, BASE + (2 << 20)),),
                     (("cache alias", ((BASE + 0x2000, BASE + 0x2200),)),
                      ("bank contention", ((BASE + 0x102040, BASE + 0x102240),))),
                     contacts, {"wall": 1, **cost}, 1.0, ((0, 0),))


class JointCosts(unittest.TestCase):
    def test_eight_waves_do_not_exhaust_budget_on_first_address(self):
        from codesign.tick_e2e.joint_horizon import Stage, select_horizon
        layout = Path(__file__).resolve().parents[1] / "rsp_g3_paging" / "layout.json"
        generic = programs(json.loads(layout.read_text()))[0]
        stage = Stage(fixture(), (), (generic,), prices(D_miss=20, writeback=20))
        # At each boundary both issue permissions leave identical hardware
        # state. Eight stages would visit 256 duplicates at the first address.
        result = select_horizon((stage,)*8, limit=4)
        self.assertEqual(result.state.layout, stage.precision.layouts[1][1])
        self.assertFalse(result.audit["truncated"])
        self.assertEqual(sum(v["load"] for _, _, d in result.waves for v in d["visits"]), 1)

    def test_serial_replay_keeps_page_and_compute_prices(self):
        layout = Path(__file__).resolve().parents[1] / "rsp_g3_paging" / "layout.json"
        generic, specialized = programs(json.loads(layout.read_text()))
        wave = fixture()  # One physical slot, so all schedules are serial.
        for p in (generic, specialized, replace(generic, compute=(550, 600, 450, 575))):
            ref, _ = select(wave, (), (p,))
            info, _ = select(wave, (), (p,), precision=prices())
            self.assertEqual({row["wall"] for row in info["precision"]["rows"]}, {ref["score"][0]})

    def test_search_crosses_complete_programs_layouts_and_issue_orders(self):
        layout = Path(__file__).resolve().parents[1] / "rsp_g3_paging" / "layout.json"
        generic, specialized = programs(json.loads(layout.read_text()))
        for bound, name, count, truncated in ((1, "specialized", 2, True),
                                               (4, "generic", 8, False)):
            info, _ = select(fixture(), (), (specialized, generic),
                             limit=bound, precision=prices())
            evidence = info["precision"]
            self.assertEqual(info["program"], name)
            self.assertEqual(evidence["rows"][evidence["index"]]["program"], name)
            self.assertEqual(len(evidence["rows"]), count)
            self.assertEqual(evidence["truncated"], truncated)

    def test_price_flip(self):
        layout = Path(__file__).resolve().parents[1] / "rsp_g3_paging" / "layout.json"
        program = programs(json.loads(layout.read_text()))[0]
        for penalty, expected in ((1, "bank contention"), (8, "cache alias")):
            result, _ = select(fixture(), (), (program,), precision=prices(
                D_miss=20, writeback=20, PI_SP_conflict=penalty))
            evidence = result["precision"]
            self.assertEqual(evidence["rows"][evidence["index"]]["label"], expected)

    def test_partial_lines_rows_and_dirty_boundary(self):
        tape = (Access(0, 1, "W", BASE + 15, 2),
                Access(1, 2, "wb", BASE, 16),
                Access(2, 6, "PI", BASE + 2046, 4),
                Access(2, 6, "SP", BASE, 64))
        result = metrics(GEOMETRY, tape)
        check(GEOMETRY, tape, result)
        self.assertEqual((result["D_miss"], result["writeback"], result["dirty_end"]), (2, 1, 1))
        self.assertEqual((result["PI_SP_same"], result["PI_SP_conflict"]), (2, 2))


if __name__ == "__main__":
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
