"""Small adversarial checks for one outstanding command across many cart pages."""
import unittest

from . import v8_native_buffers as b


def call(i, *, sector=None, n=128, work=0, sd=100, chain="within"):
    timing = (10, sd, 40, 30)
    return b.Call(i, n*i if sector is None else sector, n, 64, work*2, chain, (timing, timing))


class BufferTests(unittest.TestCase):
    def test_two_slots_can_overlap_fill_and_drain(self):
        calls = [call(0, work=20), call(1)]
        trace = []
        one = b.simulate(calls, 0, 1)
        two = b.simulate(calls, 0, 2, trace=trace)
        self.assertEqual(one["saved"], 20)
        self.assertEqual(two["saved"], 60)
        self.assertEqual(two["max_live"], 2)
        self.assertEqual(two["exposed_wait"], 140)
        self.assertIn(["issued", 1, 1, 120], trace)
        self.assertIn(["released", 0, 0, 160], trace)
        self.assertIn(["confirmed", 1, 1, 220], trace)
        self.assertEqual(b.simulate(calls, 0, 2, wire_blocked=True)["saved"], 30)

    def test_no_double_credit(self):
        calls = [call(0, work=300), call(1)]
        for depth in (1, 2, 4):
            result = b.simulate(calls, 0, depth, reserve=3)
            self.assertEqual(result["saved"], 97)
            self.assertEqual(result["commands"], 2)
            self.assertEqual(result["serial"]-result["elapsed"], result["saved"])

    def test_full_ring_held_until_last_reader(self):
        calls = [call(i, work=(i % 3)*200, sd=(i+1)*3) for i in range(31)]
        for depth in (1, 2, 3, 4, 8):
            log = []
            result = b.simulate(calls, 0, depth, trace=log, check=8, poll=5, reserve=3)
            active, pending, confirmed = {}, None, set()
            last = -1
            for op, i, slot, ts in log:
                self.assertGreaterEqual(ts, last)
                last = ts
                if op == "set":
                    self.assertNotIn(slot, active)
                    self.assertIsNone(pending)
                    active[slot] = pending = i
                elif op == "confirmed":
                    self.assertEqual(i, pending)
                    pending = None
                    confirmed.add(i)
                elif op == "begin_drain":
                    self.assertIn(i, confirmed)
                    self.assertEqual(active[slot], i)
                elif op == "released":
                    self.assertEqual(active.pop(slot), i)
            self.assertIsNone(pending)
            self.assertFalse(active)
            self.assertEqual(len(confirmed), len(calls))
            self.assertLessEqual(result["max_live"], depth)

    def test_deeper_queues_can_help_when_work_varies(self):
        calls = [call(0, work=1600)] + [call(i) for i in range(1, 9)]
        service = lambda depth: b.simulate(calls, 0, depth, check=4, poll=3)
        self.assertGreater(service(4)["saved"], service(2)["saved"])
        self.assertEqual(service(4)["max_live"], 4)
        self.assertGreater(service(4)["polls"], 0)

    def test_stop_forecast_at_dependency(self):
        calls = [call(0, chain=None), call(1), call(2, chain="between"),
                 call(3, chain="routed"), call(4, chain=None)]
        self.assertEqual([len(c) for c in b.chains(calls, "within")], [2, 1, 1, 1])
        self.assertEqual([len(c) for c in b.chains(calls, "chain")], [3, 1, 1])
        self.assertEqual([len(c) for c in b.chains(calls, "routed")], [4, 1])

    def test_merged_geometry_preserves_payload_and_page_fences(self):
        calls = [call(0, n=204), call(1, n=204), call(2, sector=408, n=25)]
        split = b.shape(calls, 1)
        wide = b.shape(calls, 2)
        self.assertEqual((split["sd_commands"], wide["sd_commands"]), (2, 1))
        self.assertEqual((split["pi_pieces"], wide["pi_pieces"]), (3, 4))
        self.assertEqual((split["sectors"], wide["sectors"]), (433, 433))
        with self.assertRaises(ValueError):
            b.shape([call(0), call(1, sector=129)], 2)
        with self.assertRaises(ValueError):
            b.simulate([call(0, n=257)], 0, 2)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.349
