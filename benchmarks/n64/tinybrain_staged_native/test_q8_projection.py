"""Check the original Q8 byte stream across projection and sector boundaries."""
import unittest

from q8_projection_plan import geometry


class ProjectionGeometry(unittest.TestCase):
    def check_span(self, cols, rows, offset, lane):
        # Independent Q8_0 size, one binary16 scale per 32 signed bytes.
        stride = cols // 32 * 34
        end = offset + rows * stride
        padded_end = (end + 511) // 512 * 512
        tensor = dict(kind=8, dims=[cols, rows], offset=offset, file_bytes=padded_end)
        source = offset // 512 * 512
        logical = offset
        packets = transfers = windows = edges = 0
        for w, sector, buffer in geometry(tensor, lane):
            self.assertEqual(sector, 512)
            self.assertEqual(w["source"], source)
            self.assertLessEqual(w["bytes"] + w["retained"], buffer)
            self.assertEqual(w["retained"], 512 if windows and logical % 512 else 0)
            edges += bool(w["retained"])
            windows += 1
            for packet in w["packets"]:
                self.assertEqual(packet["offset"], logical)
                self.assertEqual(packet["file"] + packet["skip"], source)
                self.assertEqual(packet["file"] % sector, 0)
                self.assertEqual(packet["padded"] % sector, 0)
                self.assertLessEqual(packet["padded"], lane)
                self.assertEqual(packet["bytes"] + packet["skip"], packet["padded"])
                logical += packet["rows"] * stride
                source += packet["bytes"]
                self.assertLessEqual(logical, source)
                self.assertLess(source - logical, sector)
                transfers += packet["padded"]
                packets += 1
            self.assertEqual(source, w["source"] + w["bytes"])
        self.assertEqual((logical, source), (end, padded_end))
        return windows, packets, edges, transfers

    def test_v6_original_query(self):
        self.assertEqual(self.check_span(768, 768, 27720928, 65536),
                         (6, 12, 5, 632832))

    def test_aligned_and_tail(self):
        self.assertEqual(self.check_span(768, 129, 512, 65536), (2, 3, 0, 105472))
        self.check_span(512, 411, 96, 32768)

    def test_no_room_for_row(self):
        with self.assertRaises(ValueError):
            self.check_span(768, 3, 128, 512)


if __name__ == "__main__":
    unittest.main()
