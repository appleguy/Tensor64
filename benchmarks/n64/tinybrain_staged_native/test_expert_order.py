"""Expert bands in read order: exact runs on the V8 description, bytes on a small image."""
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
        new = eo.reorder(desc, area)
        cursor = area
        for *_, lba, sectors in eo.bands(new):
            self.assertEqual(lba, cursor)          # one unbroken run over all experts
            cursor += sectors
        self.assertEqual(cursor - area, new["expert_area"]["sectors"])
        # Old addresses: the traced token read layer 0 expert 12 at these sectors.
        old = [b[4] for b in eo.bands(desc) if b[:2] == (0, 12)][:4]
        self.assertEqual(old, [16199960, 16210862, 16200016, 16210918])

    def small(self):
        role = lambda lba, n, s: dict(first_lba=lba, bands=n, padded_bytes=512 * s)
        packets = [dict(role=r, index=i) for i in range(2) for r in ("gate", "up")]
        packets += [dict(role="down", index=i) for i in range(3)]
        return dict(sector_bytes=512, image_lba=100, experts=3, expert_layers=[
            dict(layer=0, packets=packets,
                 roles=dict(down=role(100, 3, 1), gate=role(110, 2, 2), up=role(124, 2, 2)))])

    def test_bytes(self):
        desc = self.small()
        image = io.BytesIO(b"".join(bytes([i]) * 512 for i in range(40)))
        area, new = io.BytesIO(), eo.reorder(desc, 1000)
        eo.write(desc, image, area)
        self.assertEqual(eo.check(desc, new, image, area), 21)
        self.assertEqual(len(area.getvalue()), 512 * new["expert_area"]["sectors"])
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
