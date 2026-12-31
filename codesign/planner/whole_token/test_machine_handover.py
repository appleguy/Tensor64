import unittest

from workload import expand_packets


class MachineHandoverTest(unittest.TestCase):
    def test_prices_can_be_replaced_at_the_machine(self):
        description = {
            "packet_kinds": {"sample": {"bytes": 64, "cpu_us": 0,
                                        "rsp_cycles": 200, "handover_class": "observed"}},
            "stages": [{"blocks": [{"name": "block", "kind": "sample", "count": 2}]}],
        }
        machine = {
            "rsp": {"clock_mhz": 50},
            "packet_handover": {"source": "fixture",
                                "classes": {"observed": {"stopped_us": 5, "beside_us": 1}}},
        }
        result = expand_packets(description, machine)["stages"][0]["blocks"][0]
        self.assertEqual(result["handover"], (10, 2))
        self.assertEqual(result["cpu"], 12)
        machine["packet_handover"]["classes"]["observed"]["stopped_us"] = 7
        result = expand_packets(description, machine)["stages"][0]["blocks"][0]
        self.assertEqual(result["handover"], (14, 2))
