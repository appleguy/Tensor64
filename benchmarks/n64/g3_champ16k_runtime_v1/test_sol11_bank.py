"""SOL11 packer edge cases; production-sized bank is checked by the C job test."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'codesign/tools'))
import sol11_sd_bank as bank


class BankTests(unittest.TestCase):
    def test_full_index_padding_and_rejection(self):
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            d = Path(d)
            model = d / 'model'; model.write_bytes(b'model proof only')
            original = bank.ROWS
            bank.ROWS = (5,) * 4 + (7,) * 4
            try:
                tables = []
                for j, n in enumerate(bank.ROWS):
                    p = d / f't{j}'
                    p.write_bytes(b''.join(bytes([j, i]) * 16 + b'\x30\x00' for i in range(n)))
                    tables.append(p)
                out = d / 'out.bin'
                meta = bank.build(model, tables, out, synthetic=False)
                data = out.read_bytes()
                self.assertEqual(meta['checkpoint_sha256'], hashlib.sha256(model.read_bytes()).hexdigest())
                self.assertEqual(meta['sha256'], hashlib.sha256(data).hexdigest())
                self.assertEqual(len(data), 8 * 2 * 512)
                self.assertEqual(meta['tables'][7]['start_lba'], bank.BASE_LBA + 14)
                self.assertEqual(data[4*128:4*128+34], tables[0].read_bytes()[4*34:5*34])
                self.assertEqual(data[5*128:8*128], bytes(3*128))
                with self.assertRaises(FileExistsError): bank.build(model, tables, out, synthetic=False)
                with self.assertRaises(ValueError): bank.build(model, tables[:-1], d/'short', synthetic=False)
                tables[0].write_bytes(bytes(34))
                with self.assertRaises(ValueError): bank.build(model, tables, d/'partial', synthetic=False)
                # Reject a full-sized table whose scales would be altered by the guest.
                tables[0].write_bytes(bytes(5*34))
                with self.assertRaises(ValueError): bank.build(model, tables, d/'badscale', synthetic=False)
                self.assertFalse((d/'badscale.json').exists())
            finally:
                bank.ROWS = original

if __name__ == '__main__': unittest.main()
