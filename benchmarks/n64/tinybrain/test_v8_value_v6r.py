import unittest

import v8_value_v6r as v6r


class ValueV6RTest(unittest.TestCase):
    def test_layout_and_original_little_endian_scales(self):
        native = bytearray(v6r.BAND)
        for row in range(64):
            for group in range(24):
                block = (row * 24 + group) * 34
                native[block:block + 2] = bytes((row, group))
                native[block + 2:block + 34] = bytes(
                    (row * 37 + group * 13 + col) & 255 for col in range(32)
                )
        packed = v6r.pack_band(native)
        self.assertEqual(len(packed), v6r.BAND)
        for slab in range(3):
            for tile in range(8):
                base = (slab * 8 + tile) * v6r.TILE
                for group in range(8):
                    for lane in range(8):
                        row = tile * 8 + lane
                        g = slab * 8 + group
                        self.assertEqual(packed[base + 2048 + group * 16 + lane * 2:
                                                base + 2050 + group * 16 + lane * 2],
                                         bytes((row, g)))
                        for col in range(32):
                            self.assertEqual(packed[base + group * 256 + col * 8 + lane],
                                             (row * 37 + g * 13 + col) & 255)

    def test_rejects_partial_band(self):
        with self.assertRaises(ValueError):
            v6r.pack_band(bytes(v6r.BAND - 1))


if __name__ == "__main__":
    unittest.main()
