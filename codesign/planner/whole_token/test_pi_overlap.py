import unittest
from pi_overlap import finish_transfer, probe_times


class PiOverlapTest(unittest.TestCase):
    def test_partial_copy_only_charges_its_own_overlap(self):
        self.assertEqual(finish_transfer(0,100,125,[(20,70),(200,300)]),110)
        self.assertEqual(finish_transfer(0,100,125,[(0,500)]),125)
        self.assertEqual(finish_transfer(50,100,125,[(0,50)]),150)

    def test_interpolates_measured_sizes(self):
        samples = [(100,10,20),(300,30,60)]
        self.assertEqual(probe_times(samples,150),(15,30))
        with self.assertRaises(ValueError):
            probe_times(samples,99)

    def test_fixed_program_prices_each_command_on_its_own_timeline(self):
        from types import SimpleNamespace
        from io_program import run_program
        jobs = [dict(id="read", resource="PI", starts=2, bytes=200, pi_class="irq")]
        wall, work, transfers = run_program(
            jobs, lambda _: SimpleNamespace(rate_MBps=1, fixed_us=0, handover_us=10),
            pi_probe=lambda job, size: (size, 1.25*size), copying=[(20,70),(122,172)])
        self.assertEqual(wall, 230)
        self.assertEqual(work["PI"], 220)
        self.assertEqual(transfers, [(0,110,120),(120,230,240)])
