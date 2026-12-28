"""Offline validation of Q4BG records."""
import unittest

from scripts import test_q8_capture  # Makes the operator modules importable.
import q8_capture_log as logs

BOOT = "Q4BG,BOOT,build=q4band28,memory=8388608,tile=0x80050300,band=0x80036700,map=1"
PLAN = "Q4BG,PLAN,arms=srw/rws/swr/wrs,rows=241,inputs=23,cols=768,skew=224,pi=0"
END = "Q4BG,END,cases=12,errors=0,restored=1,ok=1"


def sample():
    lines = [BOOT, PLAN]
    for index, arm in enumerate("srwrwsswrwrs"):
        lines.append(f"Q4BG,CASE,id={index},arm={arm},prep0=4294967295,start=0,end=3,"
                     "setup=1,work=3,words=5543,errors=0,guards=1,digest=6b69ff6e")
    return lines + [END]


def verify(lines):
    return logs.verify("tinybrain-q4-bands", ("\n".join(lines) + "\n").encode())


class Q4Bands(unittest.TestCase):
    def test_valid_and_wrap(self):
        result = verify(sample())
        self.assertEqual(len(result["cases"]), 12)
        self.assertEqual(result["cases"][0]["work"], 3)
        self.assertIn("Q4BG,CASE", result["cases"][0]["raw"])

    def test_reject_invalid(self):
        for index, old, new in (
            (0, "tile=0x80050300", "tile=0x80050310"),
            (2, "id=0", "id=1"), (2, "arm=s", "arm=r"),
            (2, "work=3", "work=4"), (2, "guards=1", "guards=0"),
            (2, "digest=6b69ff6e", "digest=00000000"),
            (-1, "ok=1", "ok=0"),
        ):
            rows = sample()
            rows[index] = rows[index].replace(old, new)
            with self.subTest(index=index, old=old), self.assertRaises(ValueError):
                verify(rows)
        with self.assertRaises(ValueError):
            verify(sample()[:-1])
