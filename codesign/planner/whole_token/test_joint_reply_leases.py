import unittest

from geometry import PlacementError
from joint import place_reply_leases


class ReplyLeaseTest(unittest.TestCase):
    def test_reuses_ended_region_but_checks_every_prompt_position(self):
        window = [(0x80001000,0x80001100)]
        marks = dict(begin=100, end=200, position=14)
        scratch = dict(name="history", bytes=32, bytes_per_position=8, alignment=16,
                       **{"from":"begin","to":"end"})
        fixed = (0x80001000, 128, 0, 100, "prompt scratch")
        self.assertIn("history", place_reply_leases([scratch], window, [[fixed]], [marks],
                                                   seconds=2))
        crossing = (0x80001000, 128, 0, 110, "prompt scratch")
        with self.assertRaises(PlacementError):
            place_reply_leases([scratch], window, [[crossing]], [marks], seconds=2)
        with self.assertRaises(PlacementError):
            place_reply_leases([scratch], window, [[fixed],[fixed]],
                               [marks,dict(marks,position=36)], seconds=2)

    def test_joint_receipt_places_a_lease_beside_a_physical_landing(self):
        import joint
        import plan
        from test_joint_reply import MACHINE, WORK, layout, prompt

        layout_spec = dict(name="cart", layout=layout("cart"), choice=(1,1,0,"first",1),
                           rdram_leases=[dict(name="scratch", bytes=512,
                                              **{"from":"reply.start","to":"reply.end"})])
        case = dict(name="short", prompt_tokens=14, routes=[{}], mandatory_prompt=[],
                    prompts=dict(cart=prompt(10,500)))
        result = joint.solve_replies(plan, WORK, MACHINE, [case], [layout_spec], [2])
        self.assertGreaterEqual(result["layout"]["scratch"]["scratch"], 0x80000600)
