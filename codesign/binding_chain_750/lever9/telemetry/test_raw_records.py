import struct
import subprocess
import unittest
from pathlib import Path
import raw_records

class RawTests(unittest.TestCase):
    def test_c_wire_roundtrip_and_rejections(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            exe = str(Path(d) / 'wire')
            subprocess.run(['cc', '-std=c99', '-Wall', '-Wextra', '-Werror', 'test_wire.c', '-o', exe], check=True)
            wire = subprocess.check_output([exe])
        rows = raw_records.decode(wire, 'main', 'B', 0)
        self.assertEqual([(r['token'], r['phase'], r['event']) for r in rows],
                         [(16, 'q', 'done'), (17, 'expert', 'poll')])
        self.assertEqual(rows[0]['tick'], 0xfffffffe)
        self.assertEqual(raw_records.decode(wire, 'irq', 'B', 0), rows)
        for data, part, arm, lost in [(wire[:-1], 'main', 'B', 0), (wire, 'main', 'A', 0),
                                      (wire, 'main', 'B', 1),
                                      (wire[:28]+struct.pack('>I',1)+wire[32:], 'main', 'B', 0),
                                      (wire[:32]+wire[:32], 'main', 'B', 0)]:
            with self.assertRaises(ValueError): raw_records.decode(data, part, arm, lost)

if __name__ == '__main__': unittest.main()
