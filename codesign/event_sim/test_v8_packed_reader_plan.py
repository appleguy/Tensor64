import unittest

from .v8_packed_reader_plan import export_gate_plan, join_observed_waits


class PackedReaderPlanTest(unittest.TestCase):
    def setUp(self):
        extents = []
        for expert in range(8):
            for stage in ("gate", "up"):
                for row in range(0, 512, 64):
                    name = f"blk.1.ffn_{stage}_exps.weight"
                    offset = len(extents)*28672
                    extents.append(dict(rows=64, cols=768, valid_bytes=28416, padded_bytes=28672,
                                        row_start=row, offset=offset, payload_offset=offset,
                                        name=name, expert=expert, id=f"{name}:{expert}:{row}",
                                        format="v6c-q4-k-slab8-be-half-v1"))
        self.manifest = dict(extents=extents, image_bytes=len(extents)*28672, sector_bytes=512,
                             schema="tensor64-packed-v8-v1")
        self.positions = [dict(id=0, experts=[0, 1, 2, 3]),
                          dict(id=1, experts=[4, 5, 6, 7]),
                          dict(id=2, experts=[3, 2, 1, 0])]

    def test_shared_fetch_preserves_fanout_and_rank(self):
        current = export_gate_plan(self.manifest, 1, self.positions)
        prior = export_gate_plan(self.manifest, 1, self.positions, position_major=True)
        current_reads = [r for e in current["experts"] for r in e["requests"]]
        prior_reads = [r for e in prior["experts"] for r in e["requests"]]
        self.assertEqual((len(current_reads), len(prior_reads)), (128, 192))
        self.assertEqual(sum(r["backing_bytes"] for r in prior_reads) -
                         sum(r["backing_bytes"] for r in current_reads), 1835008)
        self.assertEqual(current_reads[0]["consumers"],
                         [dict(position_id=0, rank=0), dict(position_id=2, rank=3)])
        self.assertEqual(current_reads[1]["synchronous_predecessor"],
                         current_reads[0]["op_id"] + ".release")
        self.assertEqual(current_reads[16]["synchronous_predecessor"], "l1.e0.native_down_done")
        self.assertIsNone(current["observed_waits"])

    def test_incomplete_receipt_retains_open_interval(self):
        plan = export_gate_plan(self.manifest, 1, self.positions)
        op_id = plan["experts"][0]["requests"][0]["op_id"]
        receipt = dict(schema="tick-packed-events-v1", source="observed", hz=46875000,
                       complete=False, lost=1, events=[
                           dict(event="wait_begin", op_id=op_id, wait_for="pi", count=10),
                           dict(event="wait_end", op_id=op_id, wait_for="pi", count=25),
                           dict(event="wait_begin", op_id=op_id, wait_for="sd", count=30),
                       ])
        waits = join_observed_waits(plan, receipt)["observed_waits"]
        self.assertEqual(waits["intervals"][0]["end"] - waits["intervals"][0]["begin"], 15)
        self.assertEqual(waits["unresolved"], [dict(op_id=op_id, wait_for="sd", begin=30)])
        with self.assertRaisesRegex(ValueError, "unclosed"):
            join_observed_waits(plan, dict(receipt, complete=True, lost=0))


if __name__ == "__main__":
    unittest.main()
