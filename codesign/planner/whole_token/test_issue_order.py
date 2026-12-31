import unittest
from io_program import run_program
from reply import prompt_program


class IssueOrderTest(unittest.TestCase):
    def test_ready_read_cannot_overtake_earlier_issue(self):
        jobs = [
            dict(id="first", resource="PI", bytes=512, starts=1, after=["unlock"]),
            dict(id="second", resource="PI", bytes=512, starts=1),
            dict(id="unlock", resource="CPU", work_ns=5000),
            dict(id="boundary", resource="fence", ready_ns=26000, after=["second"]),
        ]
        rows = prompt_program(dict(jobs=jobs), pi_class="default", sd_class="default")
        self.assertEqual([r["id"] for r in rows], ["unlock", "first", "second", "boundary"])
        from prices import TransferPrice
        end, _, _ = run_program(rows, lambda _: TransferPrice(512, 1, 0, None))
        self.assertEqual(end, 26)
        rows = prompt_program(dict(jobs=jobs, issue_order={"PI":["second","first"]}),
                              pi_class="default", sd_class="default")
        self.assertLess([r["id"] for r in rows].index("second"), [r["id"] for r in rows].index("first"))
