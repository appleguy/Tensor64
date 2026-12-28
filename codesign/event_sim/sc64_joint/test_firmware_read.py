"""Synthetic checks for the firmware register-window reducer."""
import unittest

from .firmware_read import check_transfer, histogram, requests, weight


class FirmwareReadTest(unittest.TestCase):
    def test_same_positions_in_the_guest_arms(self):
        main = list(requests(4, False))[:24]
        for start, size in zip((0, 8, 16), (204, 158, 25)):
            rows = main[start:start+8]
            self.assertEqual([r[2] for r in rows], [0, 1, 1, 0, 1, 0, 0, 1])
            self.assertEqual([r[3] for r in rows], [0, 0, 1, 1, 2, 2, 3, 3])
            self.assertEqual({r[1] for r in rows}, {size})
        self.assertEqual(sum(1 if s else (n+15)//16 for _, n, s, *_ in main), 112)

    def test_landing_complete_does_not_override_error(self):
        row = {"case": 27, "offset": 0, "lba": 9, "sectors": 16,
               "staged": 0, "error": 1, "response": 10, "rx": 100,
               "store": 110, "ack": 111, "dat": 135, "dma": 115, "sync": 200, "end": 239,
               "rx_bytes": 8192, "stores": 4096, "accepts": 4096, "cmds": 2, "stops": 1,
               "blocks": 17, "polls": 5, "pi": 0, "seen": 0}
        key = (27, 0, 9, 16, 0, 1)
        check_transfer(row, key)
        self.assertEqual(row["extra_blocks"], 1)
        with self.assertRaisesRegex(ValueError, "exposed"):
            check_transfer(dict(row, seen=1), key)
        with self.assertRaisesRegex(ValueError, "completion"):
            check_transfer(dict(row, sync=108), key)
        with self.assertRaisesRegex(ValueError, "order"):
            check_transfer(dict(row, offset=1), key)

    def test_decomposed_callback_weight(self):
        shots = {1: dict(direct=9, staged=10, saved=-1, removed=0, fewer_blocks=0),
                 25: dict(direct=130, staged=110, saved=20, removed=1, fewer_blocks=1)}
        row = dict(sectors=53, sector_calls=5, sc64_read_pi_pairs=7, calls_size_1=3, calls_size_25=2)
        records = {"all":row}
        total = weight(shots, dict(all=records, decode=records))["all"]
        self.assertEqual((total["saved"], total["above_16_saved"]), (37,40))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            histogram(dict(row, sectors=50))
        with self.assertRaisesRegex(ValueError, "missing measured length"):
            weight({1:shots[1]}, dict(all=records))
