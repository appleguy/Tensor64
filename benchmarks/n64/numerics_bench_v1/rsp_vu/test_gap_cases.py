import unittest
from gap_cases import cases, vand
from images import image


class GapCasesTest(unittest.TestCase):
    def test_structure_and_image(self):
        for gap,c in enumerate(cases()):
            self.assertEqual(len(c.body),128)
            self.assertEqual(len(c.control),128)
            for i in range(16):
                a,b=c.body[i*8:(i+1)*8],c.control[i*8:(i+1)*8]
                self.assertEqual(a[0],b[0])
                self.assertEqual(a[1:gap+1],(0,)*gap)
                self.assertEqual(a[gap+1],vand(5,4,3))
                self.assertEqual(b[gap+1],vand(5,6,3))
                self.assertEqual(a[gap+2:],(0,)*(6-gap))
            self.assertEqual(len(image(c.body)),1024)
    def test_invalid_register(self):
        with self.assertRaises(ValueError): vand(32,0,0)


if __name__=='__main__': unittest.main()

class GapImagesTest(unittest.TestCase):
    def test_header(self):
        from gap_images import header
        self.assertEqual(header(),header())
        self.assertIn('#define VU_CASES 7',header())
        self.assertEqual(header().count('vmudh_vand_gap'),7)
