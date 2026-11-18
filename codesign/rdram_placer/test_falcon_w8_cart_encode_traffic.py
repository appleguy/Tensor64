import unittest

from codesign.rdram_placer.falcon_w8_cart_encode_traffic import BASE, pi_packets


class PIProjectionTest(unittest.TestCase):
    def test_even_padding_and_bank_split(self):
        self.assertEqual(list(pi_packets(BASE, 0, 512)), [(BASE, 512)])
        self.assertEqual(list(pi_packets(BASE, 1, 4)), [(BASE, 6)])
        self.assertEqual(list(pi_packets(BASE, 0xffff, 4)),
                         [(BASE + 0xfffe, 2), (BASE + 0x10000, 4)])

    def test_usb_save_and_low_address_refused(self):
        for base in (0x137ffffe, 0x13fdfffe, 0x0ffffffe):
            with self.assertRaises(ValueError):
                list(pi_packets(base, 0, 4))
