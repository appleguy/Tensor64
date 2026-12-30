"""Check the distinction between issuing CACHE and actually moving a dirty line."""
import unittest
from dataclasses import replace

from . import joint_precision as jp
from .hot_memory import UnknownAccess
from .linked_contacts import choose_linked_prefix
from .precision_check import check


class CacheInstructions(unittest.TestCase):
    geometry = jp.Geometry(0, 2, 1 << 20, 2048, 32, 512, 16, 512)

    def score(self, tape):
        result = jp.metrics(self.geometry, tape)
        check(self.geometry, tape, result)
        return result

    def test_cold_tags_and_dirty_eviction(self):
        tape = (jp.Access(0, 1, "flush", 15, 2),
                jp.Access(1, 2, "W", 0, 1),
                jp.Access(2, 3, "wb", 0, 1),
                jp.Access(3, 4, "invalidate", 0, 1),
                jp.Access(4, 5, "index", 0, 1))
        result = self.score(tape)
        self.assertEqual([result[f"D_{op}_lines"] for op in
                          ("flush", "wb", "invalidate", "index")], [2, 1, 1, 512])
        self.assertEqual((result["writeback"], result["dirty_end"]), (1, 0))
        with self.assertRaises(ValueError):
            check(self.geometry, tape, dict(result, D_flush_lines=1))

    def test_select_complete_layout_on_line_cost(self):
        # The same DMA payload straddles two lines only at the first offset.
        rows = []
        for base in (8, 16):
            costs = self.score((jp.Access(0, 1, "flush", base, 16),
                                jp.Access(1, 6, "PI", base, 16),
                                jp.Access(6, 7, "invalidate", base, 16)))
            rows.append(dict(windows=((base, base + 16),), early=False,
                             wall=7, metrics=costs))
        self.assertEqual(jp.choose(rows, {"wall": 1}, 1)[0], 0)
        prices = dict(wall=1, D_flush_lines=1, D_invalidate_lines=1)
        self.assertEqual(jp.choose(rows, prices, 1)[0], 1)
        self.assertEqual(rows[1]["delta"], -2)
        # With a measured incumbent, sensitivity alone cannot change the winner.
        self.assertEqual(jp.choose(rows, prices, 1, incumbent=0)[0], 0)

    def test_entry_contacts_seed_tags_and_first_open_row(self):
        spec = jp.Precision(self.geometry, (), (), None, {}, 1, (),
                            entry_contacts=(jp.Access(0, 1, "W", 0, 16),
                                            jp.Access(1, 2, "PI", 2048, 16)))
        same = (jp.Access(0, 1, "R", 0, 16), jp.Access(1, 2, "PI", 2048, 16))
        conflict = (jp.Access(0, 1, "R", 8192, 16), jp.Access(1, 2, "PI", 2048, 16))
        hit = jp.candidate_metrics(spec, same)
        miss = jp.candidate_metrics(spec, conflict)
        self.assertEqual((hit["D_hit"], hit["dirty_end"], hit.get("row_change", 0)), (1, 1, 0))
        self.assertEqual((miss["D_miss"], miss["writeback"], miss["dirty_end"]), (1, 1, 0))
        self.assertEqual(miss["row_change"], 3)
        self.assertEqual(jp.candidate_metrics(spec, same), hit)
        cold = jp.candidate_metrics(replace(spec, entry_contacts=()), same)
        self.assertEqual(cold, self.score(same))

    def test_linked_prefix_replays_each_choice(self):
        spec = jp.Precision(self.geometry, (), (), None, {"wall": 1, "writeback": 20}, 1, ())
        load = jp.Access(2, 3, "R", 8192, 4)
        choices = [("aliases", (jp.Access(0, 1, "W", 0, 4), load)),
                   ("clear", (jp.Access(0, 1, "W", 16, 4), load))]
        selected, rows, _ = choose_linked_prefix(spec, choices, cut=2, end=3)
        self.assertEqual(selected, "clear")
        self.assertEqual([row["wall"] for row in rows], [1, 1])
        self.assertEqual([row["delta"] for row in rows], [0, -20])
        self.assertEqual([row["metrics"]["D_miss"] for row in rows], [1, 1])
        with self.assertRaises(UnknownAccess):
            choose_linked_prefix(spec, choices, cut=0, end=2)


if __name__ == "__main__":
    unittest.main()
