"""Focused generated-stream and receipt regressions. No model reads."""
import unittest

import joint_precision_q8_host as host
from q8_session import fragments, native_limits, plans, verify


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.streams = plans(host)

    def test_sector_edges_and_final_partial_sector(self):
        self.assertEqual(fragments(511, 65537, 100000), [(65536, 65536), (512, 512)])
        self.assertEqual(fragments(100000, 1, 100001), [(512, 161)])
        self.assertEqual(fragments(512, 65536, 100000), [(65536, 65536)])

    def test_generated_grants_change_landing_and_issue_order(self):
        serial = self.streams[1, 2]
        parallel = self.streams[2, 2]
        self.assertLess(serial.index((0, "RELEASE", 0, 0)), serial.index((1, "PI_ISSUE", 1, 0)))
        self.assertLess(parallel.index((1, "PI_ISSUE", 1, 1)), parallel.index((0, "USE", 0, 0)))
        self.assertEqual(parallel[-1], (1, "RELEASE", 1, 1))

    def test_native_limits(self):
        self.assertEqual(native_limits(host, "sky"), (12, 24, 4, 128, 32000, 14))
        self.assertEqual(native_limits(host, "mirror")[-1], 27)

    def test_receipt_rejects_changed_router_stop_transfer_and_lifetime(self):
        # One prediction from a one-token synthetic prompt, one unaligned read.
        routes = "ROUTE,0,0,0,1,17,23\n"
        stream = (
            "ARM,direct\nREAD,511,65537\n" + routes + "TOKEN,0,7\n"
            "END,1,65537,0,0,0,0,0,0,0,0,0,0\n"
            "ARM,one\nREAD,511,65537,100011102000300040005000600021103110411051106110,"
            "66048,66048,66048,65537\n" + routes + "TOKEN,0,7\n"
            "END,1,65537,2,66048,66048,2,66048,2,65537,2,0,0\n"
            "ARM,two\nREAD,511,65537,100011112000300040002111311150006000411151116111,"
            "66048,66048,66048,65537\n" + routes + "TOKEN,0,7\n"
            "END,1,65537,2,66048,66048,2,66048,2,65537,2,1,0\n"
            "FAULT,join_sticky,final_release_required\n"
        )
        limits = (1, 24, 4, 128, 32000, 1)
        self.assertEqual(verify(stream, self.streams, 100000, "sky", limits)["tokens"], [7])
        changed = (
            (stream.replace(routes, "ROUTE,0,0,0,1,23,17\n", 1), "differs.*routes"),
            (stream.replace("TOKEN,0,7", "TOKEN,0,13"), "natural STOP"),
            (stream.replace("66048,66048,66048,65537", "66048,66048,65536,65537", 1),
             "generated transfers"),
            (stream.replace("65537,2,1,0\n", "65537,2,1,1\n"), "final ownership"),
        )
        for receipt, error in changed:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                verify(receipt, self.streams, 100000, "sky", limits)


if __name__ == "__main__":
    unittest.main()


# Author · v6-q8-host · Codex GPT-6 · 01a2c2ee-be82-79f0-8a3d-2d08f7258979 · trial-r79.1
