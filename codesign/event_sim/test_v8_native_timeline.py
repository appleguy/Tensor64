from unittest import TestCase

from .v8_native_timeline import floor_counts, partition, token_timeline


class NativeTimelineTests(TestCase):
    def test_overlapping_observers_close_wall_once(self):
        def request(start):
            from .v8_native_timeline import SPANS

            stamps = dict.fromkeys(k for pair in SPANS.values() for k in pair)
            stamps.update(zip(stamps, range(start, start + len(stamps)), strict=True))
            return dict(sectors=2, ticks=stamps)

        window = partition(dict(lo=100, hi=120), [request(100), request(106)])
        self.assertEqual(sum(window["exclusive_count"].values()), 20)
        self.assertEqual(window["exclusive_count"]["cpu_use+sd_window"], 1)
        self.assertEqual(window["requests"][1]["offset_counts"]["sd_lo"], 6)
        self.assertEqual(window["staged_bytes"], 2048)
        self.assertEqual(floor_counts(3, 10, 4), 8)

    def test_outside_window_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            partition(dict(lo=100, hi=120), [dict(sectors=2, ticks=dict(sd_lo=99))])

    def test_token_timeline_keeps_opaque_sdk_and_pending_sd_distinct(self):
        meter = dict(id=21661, sectors=6)
        aggregate = dict(hz=46_875_000, workload=dict(predictions=[31928, 21661]),
                         arms=dict(overlap=dict(decisions=[{}, meter])))
        trace = dict(
            schema="tbtp-observed-v1", waits=dict(complete=1), sense={},
            trace=dict(step=1, lo=100, hi=130, output=21661), core=[],
            requests=[
                dict(rail=0, sectors=4, ticks=dict(sd_lo=101, sd_result=107, pi_lo=109, pi_join=114),
                     use=dict(lo=115, hi=120, last=121)),
                dict(rail=1, sectors=2, ticks=dict(lo=103, hi=106), use=dict(lo=0, hi=0, last=0)),
            ],
        )
        result = token_timeline(aggregate, dict(boot=dict(hz=46_875_000),
                                               ids=[31928, 21661], tokens=[{}, meter], token_trace=trace))
        self.assertEqual(result["bytes_by_rail"], dict(staged=2048, sdk=1024))
        self.assertEqual(sum(result["exclusive_count"].values()), 30)
        self.assertEqual(result["exclusive_count"]["sd_window+sdk_call"], 3)
        self.assertEqual(result["observed_window_count"]["cart_lease"], 13)
        self.assertIsNone(result["unknown_count"]["pi_wire"])
