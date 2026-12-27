import unittest

from .recovery import verify


class RecoveryTest(unittest.TestCase):
    def test_complete_and_interrupted_sweeps(self):
        lines = []
        for i in range(64):
            if i:
                lines.append("FOLLOW_JOIN,1,30")
            lines.append(f"SAFE_CLEAR,{i},{i%4},{14 if i & 16 else 6},{i//4%4*5},{int(i>0)},1,0,0,1")
            lines.extend(["FOLLOW_JOIN,1,46", "FOLLOW_JOIN,2,59"])
            lines.append(f"SAFE_REARM,{i},3,2147680259,2")
        lines.append("SAFE_CLEAN,64")
        self.assertEqual(verify(lines)["metrics"]["bootloader_reads"], 16)
        self.assertEqual(verify(lines)["metrics"]["before_retirement"], 1)
        for bad in (lines[:-1], lines[2:], lines[:1]+[lines[3]]+lines[2:],
                    [lines[0][:-1]+"0"]+lines[1:], lines[:-2]+[lines[-2][:-1]+"1", lines[-1]]):
            with self.assertRaises(ValueError):
                verify(bad)
