import tempfile
import unittest
from pathlib import Path
from experiments.t64_quality.rdram_ledger import parse_map
class TestLedger(unittest.TestCase):
 def test_map_boundary(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.map';p.write_text(' 0x800933e8 __bss_end = .\n')
   self.assertEqual(parse_map(p)['static_footprint_bytes'],0x933e8)
 def test_reject_missing(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.map';p.write_text('no symbol')
   with self.assertRaises(ValueError):parse_map(p)
if __name__=='__main__':unittest.main()
