"""Bands in read order: exact runs on the V8 description, bytes on a small image."""
import io
import json
from pathlib import Path
import unittest

import expert_order as eo

HERE = Path(__file__).resolve().parent


class TestExpertOrder(unittest.TestCase):
    def test_v8_runs(self):
        desc = json.loads((HERE / "development/v6/description_v8.json").read_text())
        area = 20_000_000
        new = eo.reorder(desc, area, fold=True)
        cursor = area
        for _, lba, sectors, _ in eo.bands(new):
            self.assertEqual(lba, cursor)          # one unbroken run over the whole area
            cursor += sectors
        self.assertEqual(cursor - area, new["read_area"]["sectors"])
        experts = eo.reorder(desc, area)                          # attention stays where it is
        self.assertEqual(experts["read_area"]["sectors"], 413_568)
        self.assertEqual(experts["attention"], desc["attention"])
        cursor = area
        for (_, expert, *_), lba, sectors, _ in eo.bands(experts):
            if expert is not None:
                self.assertEqual(lba, cursor)
                cursor += sectors
        # The traced token read layer 0 expert 12 at these sectors.
        old = [b[1] for b in eo.bands(desc) if b[0][:2] == (0, 12)][:4]
        self.assertEqual(old, [16199960, 16210862, 16200016, 16210918])
        formats = {(k[2], m["format"], n["format"]) for (k, _, _, m), (_, _, _, n)
                   in zip(eo.bands(desc), eo.bands(new))}
        self.assertEqual(formats, {("q", 1, 4), ("k", 1, 4), ("v", 3, 3), ("o", 1, 4), ("gate", 1, 4),
                                   ("up", 1, 4), ("down", 1, 4), ("down", 2, 2)})

    def small(self):
        def matrix(lba, n, sectors, fmt=2):
            return dict(first_lba=lba, bands=n, padded_bytes=512 * sectors, format=fmt,
                        valid_bytes=1184 if fmt == 1 else 512 * sectors)
        packets = [dict(role=r, index=i) for i in range(2) for r in ("gate", "up")]
        packets += [dict(role="down", index=i) for i in range(3)]
        return dict(sector_bytes=512, image_lba=100, experts=3,
                    attention=[dict(q=matrix(140, 2, 3, 1), k=matrix(146, 1, 1),
                                    v=matrix(147, 1, 1), o=matrix(148, 1, 1))],
                    expert_layers=[dict(layer=0, packets=packets, roles=dict(
                        down=matrix(100, 3, 1), gate=matrix(110, 2, 2), up=matrix(124, 2, 2)))])

    def test_bytes(self):
        desc = self.small()
        image = io.BytesIO(b"".join(bytes([i]) * 512 for i in range(49)))
        for fold in (False, True):
            area, new = io.BytesIO(), eo.reorder(desc, 1000, fold)
            eo.write(desc, new, image, area)
            self.assertEqual(eo.check(desc, new, image, area), (5 if fold else 0) + 21)
            data = area.getvalue()
            self.assertEqual(len(data), 512 * new["read_area"]["sectors"])
            if not fold:
                self.assertEqual(data[0], 10)                     # expert 0, gate 0
                continue
            source = image.getvalue()[40 * 512:43 * 512]          # q band 0
            self.assertEqual(data[:1152], source[:1152])
            self.assertNotEqual(data[1152:1184], source[1152:1184])
            self.assertEqual(data[1184:1536], source[1184:])
            self.assertEqual(data[9 * 512], 10)                   # expert 0, gate 0
            area.seek(512 * 7)
            area.write(b"\xff")
            with self.assertRaises(ValueError):
                eo.check(desc, new, image, area)

    def test_uneven_order(self):
        desc = self.small()
        desc["expert_layers"][0]["packets"].reverse()
        with self.assertRaises(ValueError):
            eo.reorder(desc, 1000)


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
