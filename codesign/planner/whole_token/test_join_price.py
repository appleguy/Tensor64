import unittest
from geometry import PlacementError
from prices import prompt_pi_join_margin_us as margin

def job(n, **k): return dict(id="j", resource="PI", starts=1, prompt_pi_join_members=n, **k)

class JoinPrice(unittest.TestCase):
    machine = {"pi": {"join_extra_us": 2.}}
    def test_each_removed_start_is_charged(self):
        self.assertEqual(margin([job(3), job(2), dict(id="k", resource="PI", starts=1)], self.machine), 6.)
    def test_no_join_needs_no_price(self):
        self.assertEqual(margin([dict(id="k", resource="PI", starts=1)], {}), 0.)
    def test_unpriced_join_is_refused(self):
        with self.assertRaises(PlacementError): margin([job(2)], {"pi": {}})
    def test_join_on_another_resource_is_refused(self):
        with self.assertRaises(PlacementError): margin([dict(job(2), resource="SD")], self.machine)

if __name__ == "__main__": unittest.main()
