import unittest

from .v6_rate_frontier import body_resources, frontier


class RateFrontierTest(unittest.TestCase):
    def test_independent_resources_overlap_and_data_reduction_changes_only_pi(self):
        baseline = frontier(90, 10, 12_000_000, 60, 100)
        self.assertEqual(baseline["bound_ms"], 200)
        self.assertEqual(baseline["required_pi_mb_s"], 120)
        self.assertEqual(baseline["max_fraction_of_original_bytes"], 0.5)

        joint = frontier(90, 10, 12_000_000, 60, 100,
                         compute_speed=2, pi_speed=2, bytes_kept=0.5)
        self.assertEqual(joint["compute_path_ms"], 55)
        self.assertEqual(joint["pi_service_ms"], 50)
        self.assertEqual(joint["bound_ms"], 55)

    def test_perfect_memory_leaves_compute_and_unscalable_work(self):
        ideal = frontier(100, 20, 1_000_000, 50, 20, bytes_kept=0)
        self.assertEqual(ideal["bound_ms"], 120)
        self.assertIsNone(ideal["required_compute_speed"])
        with self.assertRaises(ValueError):
            frontier(100, 20, 1_000_000, 50, 100, pi_speed=0)

    def test_body_keeps_the_dependency_chain_without_pi(self):
        body = body_resources(128)
        service = body["resource_service_ms"]
        self.assertAlmostEqual(body["wall_ms"], 576.539904)
        self.assertAlmostEqual(body["zero_pi_ms"], service["cpu"] + service["rsp"])
        self.assertLess(body["zero_pi_ms"], body["wall_ms"])
        self.assertEqual(body["pi_bytes"], 20_054_016)


if __name__ == "__main__":
    unittest.main()
