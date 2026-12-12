"""HOST invariants only. Synthetic transcripts never constitute device evidence."""
import hashlib
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_cases as cases
import verify
sys.path.pop(0)


class MatchedPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, cls.data = cases.build()

    def test_stream(self):
        self.assertEqual(hashlib.sha256(self.data).hexdigest(),
                         "1fa60927b86b7d6b91e72c3ada74cb2ffd4422ddd3a0ee32fc5902388b800200")
        self.assertEqual(len(self.table), 61)
        for n in cases.PANELS:
            rows = [k for k in self.table if k["n"] == n]
            self.assertEqual(sum(k["mask"] & 1 == 0 for k in rows), 3)
            for address in cases.DESTINATIONS:
                self.assertEqual([k["mask"] for k in rows if k["pi"]==address and k["mask"]&1],
                                 [1,3,5,7])
            self.assertTrue(all(k["other"] == n for k in rows))
            tail = n % cases.TILE
            self.assertEqual(tail % 8, 0)
        self.assertEqual({k["other"] for k in self.table if k["n"]==cases.LARGE}, {74304})
        self.assertEqual({k["selector"] for k in self.table}, {2,4,6})

    def mock_log(self):
        log = ["PANEL,MAP,8388608,0004f1b0,1370496",
               "PANEL,START,2,E3fix-ceea59df,1fa60927,1004bba0,1,61,1","PANEL,PRE,0000000c"]
        for i in verify.SMOKE:
            c = self.table[i]
            m, n = c["mask"], c["other"]
            sb = n if m&2 else 0
            cw = n//4 if m&4 else 0
            log.append(f'PANEL,R,{i},0,{m},{c["pi"]:08x},{c["n"]},{n},5,'
                       f'{int(bool(m&1))},{int(bool(m&2))},{int(bool(m&4))},'
                       f'{(sb+1031)//1032},{sb},{cw},0,0,'
                       f'{(c["crc"] if m&1 else 0):08x},{verify.checksum(cw):08x},'
                       '03071240,000f0305,03071240,00000001,1')
        log.append("PANEL,DONE,2,1,9")
        return log

    def test_required_readback(self):
        mock = self.mock_log()
        with patch.object(verify, "build", return_value=(self.table, self.data)):
            self.assertEqual(verify.check(mock, True)["three_way"], 4)
            self.assertEqual(verify.check(mock, True)["three_way_with_sample"], 0)
            with self.assertRaises(ValueError):
                verify.check(mock)
            with self.assertRaises(ValueError):
                verify.check(mock[:-1], True)
            for col, value in ((5, "00301000"), (6,"327680"), (12,"71"), (13,"1032"),
                               (17,"00000000"), (18,"00000000"), (20,"000f0405"),
                               (21,"000f0305"), (23,"0")):
                corrupted = mock.copy()
                values = corrupted[-2].split(",")
                values[col] = value
                corrupted[-2] = ",".join(values)
                with self.subTest(col=col), self.assertRaises(ValueError):
                    verify.check(corrupted, True)


if __name__ == "__main__":
    unittest.main()
