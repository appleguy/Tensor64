"""Machine-independent checks of the signed-Q8 float packet."""
import unittest
from struct import pack

from .q8_packet import BIAS, MAX_DOT, MIN_DOT, packet, unpack


class PacketTests(unittest.TestCase):
    def test_signed_extremes(self):
        for x, w in ((127, -128), (-128, -128), (127, 127), (0, 127)):
            dot = sum(x * w for _ in range(32))
            self.assertEqual(packet(dot), pack(">f", BIAS + dot))
            self.assertEqual(pack(">f", unpack(packet(dot))), pack(">f", dot))

    def test_high_half_carries(self):
        for n in range(-7, 9):
            for adjust in (-257, -256, -1, 0, 1, 255, 256):
                dot = n * 65536 + adjust
                if MIN_DOT <= dot <= MAX_DOT:
                    self.assertEqual(packet(dot), pack(">I", 0x4b400000 + dot))

    def test_separate_words(self):
        sequence = [0, -1, 1, MIN_DOT, -257, 255, 256, MAX_DOT]
        expected = pack(">8f", *(BIAS + v for v in sequence))
        self.assertEqual(b"".join(map(packet, sequence)), expected)

    def test_outside_fixture(self):
        for dot in (MIN_DOT - 1, MAX_DOT + 1):
            with self.assertRaises(ValueError):
                packet(dot)


if __name__ == "__main__":
    unittest.main()
