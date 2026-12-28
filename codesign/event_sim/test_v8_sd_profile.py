"""Synthetic endpoint, callback-order and held-out checks for the FAST transfer."""
from collections import Counter
import unittest

from . import v8_sd_profile as p
from .v8_sd_answer import Request


def fixture():
    shapes = {}
    for i, n in enumerate(p.FAST_WIDTHS):
        shape = dict(triplets=[], staged_intervals=[], fast_intervals=[])
        for rep, order in enumerate(p.ORDERS):
            d = 100*n + rep
            s = d + (8 if n <= 25 else -6)
            f = d + ((2 if rep == 0 else -1) if n == 1 else -12)
            ids = [i*6 + rep*3 + order.index(k) for k in "dsf"]
            shape["triplets"].append(dict(n=n, off=256*rep, rep=rep, direct=d,
                staged=s, fast=f, saved=d-s, saved_fast=d-f, staged_minus_fast=s-f,
                direct_id=ids[0], staged_id=ids[1], fast_id=ids[2]))
            for arm, price, keys in (("staged", s, p.INTERVALS), ("fast", f, p.FAST_INTERVALS)):
                parts = dict.fromkeys(keys, 1)
                parts["pi_wait"] += price-len(keys)
                shape[arm+"_intervals"].append(parts)
        shapes[str(n)] = shape
    return dict(target="tinybrain-stage-fast", rom_zhash=p.PIN, hz=p.HZ,
                evidence="MEASURED-PHYS", extent=p.EXTENT, shapes=shapes)


class ProfileReplay(unittest.TestCase):
    def test_callback_indices_skip_partial_hits_and_split_bounce(self):
        # First request leaves the partial cache on sector zero. The next
        # reads its remaining bytes then 17 whole sectors to a skewed buffer.
        events = list(p.callbacks((Request("init", "fixture", off, n), None)
                                  for off,n in [(0,1), (1,18*512-1), (512,512)]))
        self.assertEqual([r.index for r in events], [0,1,2,3])
        self.assertEqual([r.file_call for r in events], [0,1,1,2])
        self.assertEqual([(r.kind,r.file_sector,r.sectors) for r in events],
                         [("partial",0,1),("bounce",1,16),("bounce",17,1),("direct",1,1)])
        self.assertEqual([r.file_offset for r in events],[0,512,17*512,512])

    def test_both_direct_controls_and_paid_switch(self):
        clocks = p.observations(fixture())
        hist = {1:2, 2:3, 20:4, 204:5}
        r = p.weighted(hist, clocks, p.selection(hist, "fast", 1))
        self.assertEqual(r["saved_by_order"], [144,144])
        self.assertEqual(r["path_calls"], {"direct":2, "fast":12})
        self.assertEqual(r["planned_read_pi_pairs"], 14)
        self.assertEqual(r["component_mean_count"]["fast_restore"], 12)
        self.assertEqual(r["component_mean_count"]["stock_wall"], 201)
        native = p.weighted(hist, clocks, p.selection(hist, "direct", 0))
        self.assertEqual(native["planned_read_pi_pairs"], 2+3+8+65)
        gt16 = p.weighted(hist, clocks, p.selection(hist,"fast",16))
        self.assertEqual(gt16["saved_by_order"], [108,108])

    def test_offset_order_and_partition_failures(self):
        for mode in ("id","offset","rep","interval","missing","endpoint"):
            raw = fixture()
            shape = raw["shapes"]["204"]
            row = shape["triplets"][1]
            if mode == "id":
                row["direct_id"],row["fast_id"] = row["fast_id"],row["direct_id"]
            elif mode == "offset":
                row["off"] = 0
            elif mode == "rep":
                row["rep"] = 0
            elif mode == "interval":
                shape["fast_intervals"][1]["fast_restore"] += 1
            elif mode == "missing":
                del raw["shapes"]["14"]
            else:
                row["saved_fast"] += 1
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                p.observations(raw)

    def test_order_selection_is_held_out(self):
        clocks = p.observations(fixture())
        counts = {1:3,2:1,25:4,38:7}
        result = p.holdout(counts,clocks)["trained_on"]
        self.assertEqual(result["dsf"]["fast"]["selected_gt"], 1)
        self.assertEqual(result["fsd"]["fast"]["selected_gt"], 0)
        self.assertEqual(result["dsf"]["fast"]["saved_seconds"], 144/p.HZ)
        self.assertEqual(result["fsd"]["fast"]["saved_seconds"], (144-6)/p.HZ)
        self.assertEqual(result["dsf"]["staged"]["selected_gt"], 25)

    def test_guest_preserves_bounces_even_at_a_supported_width(self):
        def row(kind,n):
            return p.Callback(0,0,"init","test",kind,0,n,0,n*512)
        block = [row("bounce",14), row("direct",14), row("partial",1), row("direct",1)]
        summary = p.group(block,p.observations(fixture()))["policy"]
        guest = summary["guest_316"]
        self.assertEqual(guest["path_calls"], {"direct":3,"fast":1})
        self.assertEqual(guest["path_sectors"], {"direct":16,"fast":14})
        self.assertEqual(guest["saved_by_order"], [12,12])
        self.assertEqual(summary["fast_ge2"]["saved_by_order"], [24,24])
        self.assertEqual(p.guest_arm(row("direct",256)), "fast")
        self.assertEqual(p.guest_arm(row("direct",257)), "direct")

    def test_absolute_phase_is_unknown(self):
        clocks = p.observations(fixture())
        rows = [p.Callback(i,i,"init","test","direct",sector,n,sector*512,n*512)
                for i,(sector,n) in enumerate(((1,1),(257,20),(258,38)))]
        result = p.placement(rows,p.crossover(Counter({1:1,20:1,38:1}),clocks,rows))
        phases = result["by_hypothetical_base_mod256"]
        self.assertEqual(phases[(p.EXTENT["lba"]-1)%256],[2,21,20,12])
        self.assertEqual(sum(a[0] for a in phases),3)
        self.assertEqual(sum(a[1] for a in phases),59)


if __name__ == "__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.312
