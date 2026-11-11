import statistics
import unittest
from codesign.tick_e2e.coord_memory import PARAMETERS, cycles


class CoordinationMemoryTest(unittest.TestCase):
    def test_handshakes_reproduce_bounds(self):
        self.assertEqual(set(PARAMETERS['handshake']), {'status','semaphore','mailbox'})
        for name, row in PARAMETERS['handshake'].items():
            bounds=row['bounds_count']; self.assertEqual(len(bounds),11)
            self.assertEqual(cycles('handshake',name),statistics.median(a+b for a,b in bounds))
            self.assertEqual(row['observed_range_cycles'],[2*min(a for a,b in bounds),2*max(b for a,b in bounds)])

    def test_memory_windows_reproduce_observations(self):
        self.assertEqual(len(PARAMETERS['memory']),5)
        for name,row in PARAMETERS['memory'].items():
            vals=[(b-a)*PARAMETERS['cycles_per_count']/row['operations_difference'] for a,b in row['elapsed_count_pairs']]
            self.assertEqual(len(vals),7)
            self.assertEqual(cycles('memory',name),statistics.median(vals))
            self.assertEqual(row['observed_range_cycles'],[min(vals),max(vals)])
            self.assertGreater(min(vals),0)

    def test_unknown_case_rejected(self):
        with self.assertRaises(ValueError): cycles('memory','unknown')


if __name__=='__main__': unittest.main()
