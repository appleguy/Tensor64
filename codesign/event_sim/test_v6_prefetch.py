import unittest

from .v6_trace import Prediction
from .v6_schedule import K144, Service, PI_PAGE_BYTES, LAYERS
from .v6_prefetch import (WINDOW, predictions, propose, resolve, windows, encode)
from .v6_prefetch_table import (Table, blockers, calendar, classify, intervals, remap,
                                storage, body_plan, W8_MMAC_S)


def step(token, keys):
    return Prediction(token, 0, (tuple(keys),)*LAYERS)


def service():
    return Service("test", tuple(1000*n for n in K144)*4, (100,)*40,
                   (60000,)*112, (71000,)*4, (1600,)*7, {}, 150, 50)


class PredictionTests(unittest.TestCase):
    def test_held_out_route_cannot_predict_itself(self):
        before = step(0, range(4))
        a, b = step(42, range(4, 8)), step(42, range(8, 12))
        train = [before, step(99, range(12, 16))]
        def first(row, future):
            return next(predictions([[before, row, future], train], 0))
        self.assertEqual(first(a, b), first(b, a))
        scores = first(a, b)[2]
        self.assertEqual(scores["causal"][4], 0)
        self.assertGreater(scores["causal"][12], 0)

    def test_resolution_retains_false_predictions_and_order(self):
        scores = [1, 0.8, 0.2, 0.1, 0.05]
        issued = propose(scores, {0}, 4)
        self.assertEqual(issued, [(0, 1), (1, 0), (1, 1), (2, 0)])
        code, mask = resolve(issued, {0}, (2, 4, 0, 3))
        self.assertEqual((code, mask), (encode((1, 0, 2, 0)), 9))
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            resolve([(1, 1)], set(), (1, 0, 2, 3))

    def test_tagged_recent_cache_cannot_turn_a_collision_into_a_hit(self):
        train = [step(24, range(4))]
        table = Table(train, [{0}]*LAYERS, 128)
        self.assertEqual(table.lookup(24)[0], "table")
        self.assertEqual(table.lookup(2)[0], "fallback")
        table.remember(2, train[0].layers)
        index = table.lookup(2)
        self.assertEqual(index[0], "recent")
        self.assertEqual(table.choose(index, 0, 0, 7)[0], (0, 1))
        table.remember(66, train[0].layers)
        self.assertEqual(table.lookup(2)[0], "fallback")
        lengths = list(map(len, (table.tags, table.programs, table.fallback, table.recent)))
        self.assertEqual(sum(lengths), 18048)
        self.assertEqual(sum(storage(128).values()), 20320)

    def test_shared_leading_tokens_and_seen_buckets(self):
        def seq(*keys):
            return [step(k, range(4)) for k in keys]
        rows = classify([seq(0, 1, 2, 2, 1), seq(0, 1, 4)])
        self.assertEqual([row[2:] for row in rows[:4]], [
            ("all_lead", "training"), ("suffix", "unseen"),
            ("suffix", "online_only"), ("suffix", "training")])

    def test_body_occupancy_and_late_wrong_job_drain(self):
        plan = body_plan(128, "image_c", W8_MMAC_S)
        busy = {key: intervals(plan, key) for key in ("pi", "cpu")}
        self.assertEqual(plan.makespan_ticks, WINDOW)
        self.assertEqual(blockers(busy, 1850000, 350), (2086583, ["pi"]))
        self.assertEqual(blockers(busy, 2122000, 350), (WINDOW, ["cpu"]))
        early = calendar(service(), 7, "nominal", busy)
        late = windows(service(), 8, slowdown=.3, slip=100000)
        self.assertEqual((early["drain"], early["ready"]), (0, 7))
        self.assertLess(late["ready"], 8)
        self.assertGreaterEqual(WINDOW - 100000 + late["drain"] + service().poll//2,
                                late["raw"] + service().visibility)

    def test_nonadjacent_preloaded_pages_keep_band_fence(self):
        first, second = 20*PI_PAGE_BYTES, 26*PI_PAGE_BYTES
        plan = remap(service(), (2, 6, 4, 0), {(2, 0): first, (2, 1): second}, 0)
        pi = [e for e in plan["events"] if e["kind"] == "pi"]
        self.assertEqual(pi[0]["cart"], first)
        self.assertTrue(any(e["cart"] == second for e in pi))
        self.assertTrue(any(e["cart"] == 2*PI_PAGE_BYTES for e in pi))
        self.assertTrue(all(e["head"] >= e["required"] for e in pi))
