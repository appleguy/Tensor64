from unittest import TestCase

from .v8_native_timeline import floor_counts, partition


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
