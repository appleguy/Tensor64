"""Synthetic timing and corruption cases for the same entry point used on hardware."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q8_capture_log as capture
import q8_issue_log as issue


def sample():
    rows = [issue.PLAN]
    for arm in issue.ARMS:
        rows.append(f"Q8,ISSUE_RAW,case={arm},calls=128,load=1,input=2,run=10,read=3,errors=0")
        for cols, tiles, winner in ((768, 48, 80), (512, 32, 75)):
            rows.append(f"Q8,ISSUE_BAND,case={arm},cols={cols},tiles={tiles},early={tiles-1},"
                        "total=36,quant=1,setup=2,sp_in=3,launch=4,reduce=5,wait=6,sp_out=7,"
                        f"winner_ticks=8,winner={winner},errors=0")
    return ("\n".join(rows + [issue.END]) + "\n").encode()


class IssueTests(unittest.TestCase):
    def test_separate_kernels(self):
        packet = sample().replace(b"imem=0", b"imem=0,packet=biased")
        self.assertEqual(capture.verify("packet", packet)["mode"], "packet")
        for kind, rows in (("packet", sample()), ("issue", packet)):
            with self.assertRaises(ValueError):
                capture.verify(kind, rows)

    def test_equal_work(self):
        data = capture.verify("issue", sample().replace(b"\nQ8,", b"\n\x00Q8,"))
        self.assertEqual([x["case"] for x in data["cases"]], list(issue.ARMS))
        self.assertEqual(data["logits"], 2048)
        self.assertEqual(sum(x["raw"]["calls"] for x in data["cases"]), 1024)

    def test_corrupt(self):
        data = sample()
        for old, new in ((b"imem=0", b"imem=4"), (b"case=b2", b"case=b1"),
                         (b"calls=128", b"calls=127"), (b"read=3", b"input=3"),
                         (b"run=10", b"run=0"), (b"tiles=48", b"tiles=47"),
                         (b"cols=512", b"cols=768"), (b"total=36", b"total=35"),
                         (b"early=31", b"early=32"), (b"winner=80", b"winner=81"),
                         (b"winner=75", b"winner=80"), (b"errors=0", b"errors=1"),
                         (b"read=3", b"read=4294967296"), (b"reduce=5", b"reduce=-5"),
                         (b"winner=75,errors=0", b"winner=75,errors=1")):
            with self.subTest(change=new), self.assertRaises(ValueError):
                capture.verify("issue", data.replace(old, new, 1))

    def test_complete_only(self):
        data = sample()
        for bad in (data[:-1], data + data, data.split(b"\n", 1)[1],
                    b"T64BENCH,CRASH\n" + data, b"Q8,END,pass=1,errors=0\n"):
            with self.assertRaises(ValueError):
                capture.verify("issue", bad)


if __name__ == "__main__":
    unittest.main()
