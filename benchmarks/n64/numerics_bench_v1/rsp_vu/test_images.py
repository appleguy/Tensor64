import unittest
from cases import cases
from images import IMEM_WORDS, header, image


class ImageTest(unittest.TestCase):
    def test_control_only_differs_in_body(self):
        for c in cases():
            actual, control = image(c.body), image(c.control)
            self.assertEqual(len(actual), IMEM_WORDS)
            self.assertEqual(actual[:51], control[:51])
            self.assertEqual(actual[51:179], c.body)
            self.assertEqual(control[51:179], c.control)
            self.assertEqual(actual[179:], control[179:])
            self.assertIn(13, actual[179:])

    def test_limits_and_determinism(self):
        with self.assertRaises(ValueError): image([0]*IMEM_WORDS)
        self.assertEqual(header(), header())
        self.assertIn('#define VU_WORDS 1024', header())


if __name__ == '__main__': unittest.main()
