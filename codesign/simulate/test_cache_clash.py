import unittest

from cache_clash import clashes


def program(loop, callee):
    return [f"{loop:08x} <hot>:", f"{loop:08x}:\tlw\tv0,0(s7)", f"{loop + 4:08x}:\tjal\t{callee:08x} <peak>", f"{loop + 8:08x}:\tnop",
            f"{loop + 12:08x}:\tbne\ts7,s0,{loop:08x} <hot>", f"{loop + 16:08x}:\tnop", "",
            f"{callee:08x} <peak>:", f"{callee:08x}:\tjr\tra", f"{callee + 4:08x}:\tnop"]


class CacheClash(unittest.TestCase):
    def test_same_place_is_found(self):
        self.assertEqual(list(clashes(program(0x80021400, 0x80001400))), [("hot", 0, "the loop", "peak")])

    def test_same_line_and_other_places_are_fine(self):
        self.assertFalse(clashes(program(0x80021400, 0x80001440)))
        self.assertFalse(clashes(program(0x80021400, 0x80021418)))

    def test_partly_shared_line(self):
        self.assertTrue(clashes(program(0x80021410, 0x80001420)))


if __name__ == "__main__":
    unittest.main()
