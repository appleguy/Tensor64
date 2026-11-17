import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import sd_rows_card as card


class FakeSD:
    def __init__(self):
        self.blocks = {}
        self.writes = []

    def capacity_sectors(self):
        return 10_000_000

    def read(self, lba, count):
        return b''.join(self.blocks.get(lba + i, bytes(card.SECT)) for i in range(count))

    def write(self, lba, data):
        self.writes.append((lba, len(data) // card.SECT))
        for i in range(len(data) // card.SECT):
            self.blocks[lba + i] = data[i * card.SECT:(i + 1) * card.SECT]


class MonadCardBankTest(unittest.TestCase):
    def test_extent_is_exact_and_avoids_every_reserved_region(self):
        n = (card.MONAD_PACK_BYTES + card.SECT - 1) // card.SECT
        self.assertEqual(n, 55988)
        card._assert_monad_extent_safe(card.MONAD_LBA, n)
        for lo, _ in card.MONAD_PROTECTED:
            with self.subTest(lba=lo), patch.object(card, 'MONAD_LBA', lo):
                with self.assertRaises(ValueError):
                    card._assert_monad_extent_safe(lo, 1)
        with self.assertRaises(ValueError):
            card._assert_monad_extent_safe(card.MONAD_LBA + 1, n)

    def test_write_pads_only_last_sector_and_verifies_readback(self):
        payload = b'Monad test pack'
        with patch.object(card, 'MONAD_PACK_BYTES', len(payload)), \
             patch.object(card, 'MONAD_PACK_SHA256', hashlib.sha256(payload).hexdigest()):
            with tempfile.NamedTemporaryFile(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as f:
                f.write(payload)
                f.flush()
                sd = FakeSD()
                self.assertEqual(card.usb_monad_bank(f.name, sd, True), 0)
        self.assertEqual(sd.writes, [(card.MONAD_LBA, 1)])
        self.assertEqual(sd.read(card.MONAD_LBA, 1), payload + bytes(card.SECT - len(payload)))
        self.assertFalse(any(lo <= lba < hi for lba, n in sd.writes
                             for lo, hi in card.MONAD_PROTECTED))


if __name__ == '__main__':
    unittest.main()
