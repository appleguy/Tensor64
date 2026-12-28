"""Offline tests use in-memory records, without accessing builds or devices."""
import unittest

from .study import decode


def synthetic():
    rows = [
        "CONFIG,mode=3,group32=0,lo=65536,hi=524288",
        "SLICE,ticks=458752,pi_bytes=140,sd_bytes=112,rx_bytes=119",
        "PI,words=327680,bad=0,missing_oe=0,empty=0,span_ps=12800000000",
        "SD,rx=262144,writes=131072,head=1140000",
        "WAIT,demand=5,grant=1,refresh=1,pi_guard=1,row=1,memory=1,other=0",
        "PINS,visits=16384,addr_bad=0,sd_bad=0,violations=0",
        "DEBT,peak=17",
        "TAIL,rx0=5,commit0=6,tail0=1,rx1=8,commit1=10,tail1=2",
    ]
    for i in range(17):
        rows.append(f"BIN,id={i},pi=20,rx=17,commit=16,peak={i+1},ending={i+1}")
    return "\n".join(rows) + "\nJOINT_OK\n"


class TestStudy(unittest.TestCase):
    def test_rate_and_adjacent_bins(self):
        out = decode(synthetic())
        self.assertAlmostEqual(out["rates_MBps"]["pi_requests"], 51.2)
        self.assertEqual(out["bins"][7]["ending"] - out["bins"][0]["ending"], 7)

    def test_bad_sample_has_no_rate(self):
        log = synthetic().replace("bad=0,missing", "bad=1,missing")
        self.assertNotIn("rates_MBps", decode(log.replace("JOINT_OK", "joint data mismatch")))
        with self.assertRaises(ValueError):
            decode(log)

    def test_accounting(self):
        for old, new in (("ending=1\n", "ending=0\n"), ("pi_bytes=140", "pi_bytes=141"),
                         ("tail0=1", "tail0=2"), ("demand=5", "demand=6"),
                         ("addr_bad=0", "addr_bad=1"), ("JOINT_OK", "")):
            with self.subTest(changed=old), self.assertRaises(ValueError):
                decode(synthetic().replace(old, new))


if __name__ == "__main__":
    unittest.main()
