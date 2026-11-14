import tempfile, unittest, struct, numpy as np
from pathlib import Path
import read_dump as r
class T(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'trace.bin'
            with open(p, 'wb') as f:
                f.write(struct.pack('<8I', 5, 3, 1, 0, 2, 1, 2, 0)); f.write(struct.pack('<2i', 7, -1))
                f.write(struct.pack('<8I', 11, 3, 0, 0, 0, 0, 2, 0)); f.write(struct.pack('<2f', 1.5, -2))
            got = list(r.records(p))
            self.assertEqual([g[:5] for g in got], [(5, 3, 1, 0, 2), (11, 3, 0, 0, 0)])
            self.assertEqual(got[0][5].tolist(), [7, -1]); self.assertEqual(got[1][5].tolist(), [1.5, -2.0])
if __name__ == '__main__': unittest.main()
