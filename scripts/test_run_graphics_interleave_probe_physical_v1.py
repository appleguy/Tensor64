"""Host-only parser and guard tests; no console I/O."""
import hashlib, pathlib,unittest
from scripts.run_graphics_interleave_probe_physical_v1 import normalize_log, ROM_SHA,FROZEN_SHA
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Runner(unittest.TestCase):
 def test_guest_log_extract(self):
  txt=normalize_log(b'123 noise\n[USB] T64GFX,START,x=1\r\nT64GFX,DONE,x=1\r\n')
  self.assertEqual(txt,'T64GFX,START,x=1\nT64GFX,DONE,x=1\n')
 def test_rom_digest(self):
  p=ROOT/'benchmarks/n64/graphics_interleave_probe/t64_graphics_interleave.z64'
  if p.exists():self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),ROM_SHA)
 def test_freeze_digest(self):
  p=ROOT/'codesign/graphics_interleave_v1/predictions_frozen_v1.json'
  self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),FROZEN_SHA)
if __name__=='__main__':unittest.main()
