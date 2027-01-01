import unittest
from route_workload import expand_routes


class RoutesTest(unittest.TestCase):
    def test_vary_experts_and_physical_groups(self):
        workload = dict(sd_clock_mhz=100, stages=[dict(op="mix", blocks=[], route_layer="mix",
                                     known_after="router")],
                        routes={"mix": ["y", "x"]},
                        route_layers={"mix": {
                            "x": [[dict(name="x.0")], [dict(name="x.1")]],
                            "y": [[dict(name="y.0"), dict(name="y.1")]],
                            "z": [[dict(name="z.0")]],
                        }})
        packed, = expand_routes(workload)["stages"]
        self.assertEqual([p["name"] for p in packed["blocks"]], ["y.0", "y.1", "x.0", "x.1"])
        self.assertEqual([p.get("joins") for p in packed["blocks"]], [False, None, False, False])
        self.assertEqual(packed["known_after"], "router")
        self.assertFalse(workload["stages"][0]["blocks"])
