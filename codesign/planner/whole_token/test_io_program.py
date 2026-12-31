import unittest
from prices import TransferPrice
from io_program import run_program


class OutputProgramTest(unittest.TestCase):
    def test_two_dependent_passes_and_counted_starts(self):
        jobs = [
            dict(id="scan", resource="RSP", work_us=100),
            dict(id="short0", resource="PI", bytes=500, starts=2, pi_class="rows", after=["scan"]),
            dict(id="short1", resource="PI", bytes=500, starts=2, pi_class="rows"),
            dict(id="rank0", resource="RSP", work_us=30, after=["short0"]),
            dict(id="rank1", resource="RSP", work_us=30, after=["short1"]),
            dict(id="rows", resource="PI", bytes=1000, starts=1, pi_class="rows", after=["rank1"]),
        ]
        end, work, transfers = run_program(jobs, lambda k: TransferPrice(50, 5, 2, None))
        self.assertEqual([t[0] for t in transfers], [100, 112, 124, 136, 182])
        self.assertEqual(work, dict(CPU=0, RSP=160, PI=65, SD=0))
        self.assertEqual(end, 207)
