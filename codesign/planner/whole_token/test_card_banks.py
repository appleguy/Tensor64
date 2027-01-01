"""Card reads priced by cartridge memory bank, and pages placed by bank."""
import unittest

import plan
from geometry import PlacementError
from whole_reply import BANKS, evaluate, page_banks, search

MASK = 0x3000000
SIZE = 65536


def machine(bank=True):
    rows = {"pi": {"default": dict(rate_MBps=50., fixed_us=1., handover_us=1., irq_us=None)},
            "sd": {"default": dict(rate_MBps=51.2, fixed_us=100., jump_us=0)}, "sd_clock_mhz": 133, "source": "test"}
    if bank:
        rows["sd_bank"] = "test"
    return {"pi": {"min_start_us": 0}, "sd": {}, "build_prices": {"b": rows},
            "sd_bank_overlap": {"test": dict(source="test", sd_clock_mhz=133, bank_mask=MASK,
                                             idle_us_sector=10., same_us_sector=20., other_us_sector=10.)}}


def work():
    blocks = [dict(name=f"b{i}", pool=f"b{i}", bytes=SIZE, cpu=0., rsp=10.) for i in range(24)]
    return dict(model="test", build="b", sd_clock_mhz=133, ram_fixed=[], cart_fixed=[],
                pool=[dict(name=b["name"], bytes=SIZE, uses=1, home="card") for b in blocks],
                card_page_banks=[0, 1, 2, 3],
                stages=[dict(op="s", pre_cpu=0., pre_rsp=0., blocks=blocks)])


def run(banks, bank=True):
    return evaluate(plan, work(), machine(bank), 1, 1, (4, 1, 4, "first", 1), where=((BANKS, banks),))


class CardBanks(unittest.TestCase):
    def test_same_bank_slows_the_card_and_turns_remove_it(self):
        same, turns, free = run((3,)), run((0, 1, 2, 3)), run(None, bank=False)
        self.assertGreater(same["first_ms"], turns["first_ms"] + 5)
        self.assertAlmostEqual(turns["first_ms"], free["first_ms"], places=6)

    def test_pages_lie_in_the_named_banks(self):
        run((3, 1, 0))
        pages, free = plan.bank_pages((3, 1, 0), 4, SIZE, plan.CART)
        self.assertEqual([(a & MASK) >> 24 for a in pages.values()], [3, 1, 0, 3])
        self.assertEqual(len(set(pages.values())), 4)
        for address in pages.values():
            self.assertFalse(any(lo < address + SIZE and address < hi for lo, hi in free))

    def test_banks_need_a_price_and_room(self):
        with self.assertRaisesRegex(PlacementError, "need a price"):
            run((3, 2), bank=False)
        run((3,))
        with self.assertRaisesRegex(PlacementError, "no room"):
            plan.bank_pages((1,), 1, SIZE, [(0x10100000, 0x10200000)])

    def test_search_picks_turns_and_windows_name_the_banks(self):
        self.assertEqual(page_banks({}, MASK), [0, 1, 2, 3])
        self.assertEqual(page_banks(dict(cart_windows=[(0x11000000, 0x12000000)]), MASK), [1])
        best = search(plan, work(), machine(), 1, 1, carries=(1,))
        self.assertLessEqual(best["reply_ms"], run((0, 1, 2, 3))["reply_ms"] + 1e-6)


if __name__ == "__main__":
    unittest.main()
