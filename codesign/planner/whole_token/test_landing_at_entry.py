import unittest

from homes import check
import joint
import plan
from test_joint_reply import MACHINE, WORK, layout


class EntryLandingTest(unittest.TestCase):
    def evaluate(self, packets, *, score_once=True):
        doc = dict(WORK, score_once=score_once, homes=joint.linked_homes(layout("cart")),
                   landing_at_entry=dict(first_slot=0, packets=packets))
        plan.configure(doc, MACHINE)
        return plan.run((1,1,0,"first",1), emit=True)

    def test_held_landing_is_work_without_a_transfer(self):
        result = self.evaluate(["weight"])
        self.assertEqual(result[3],[])
        self.assertEqual(result[1][1]["pi_starts"],0)
        self.assertEqual(result[5]["elapsed_ms"],1)
        loaded, = result[5]["initial_landings"]
        self.assertEqual((loaded["to"],loaded["released"]), (0x80000400,1000))
        with self.assertRaisesRegex(ValueError, "carried landings"):
            joint.certificate(plan,[plan.S])

    def test_entry_list_is_an_exact_single_cut_prefix(self):
        self.assertIn("one-shot prefix",self.evaluate(["unknown"])[1])
        self.assertIn("one-shot prefix",self.evaluate(["weight"],score_once=False)[1])

    def test_wrap_waits_for_the_carried_packet_to_release(self):
        links = layout("cart")
        links["landing"]["blocks"].append(0x80000600)
        names = ["weight", "second", "third"]
        blocks = [dict(WORK["stages"][0]["blocks"][0], name=n, pool=n) for n in names]
        links["homes"] = [dict(links["homes"][0], object=n, address=0x10000000+512*i)
                          for i,n in enumerate(names)]
        doc = dict(WORK, score_once=True, homes=joint.linked_homes(links),
                   stages=[dict(WORK["stages"][0], blocks=blocks)],
                   pool=[dict(WORK["pool"][0], name=n) for n in names],
                   landing_at_entry=dict(first_slot=1, packets=names[:2]))
        plan.configure(doc, MACHINE)
        result = plan.run((2,1,0,"first",1), emit=True)
        first,second = result[5]["initial_landings"]
        move, = result[3]
        self.assertEqual((first["to"], second["to"], move["to"]),
                         (0x80000600,0x80000400,0x80000600))
        self.assertEqual(move["start"],first["released"])
        self.assertIn(("landing or queue release",0,1000),
                      result[5]["pi_idle_intervals_us"])

    def test_seed_cannot_alias_a_live_landing(self):
        ram = 0x80000400
        errors = check(dict(memory={"ram":[(ram,ram+512,"")],"cart":[]}, homes=[], reads=[],
                            transfers=[], uses=[
                                dict(name="a",first=0,last=10,gate_time=0),
                                dict(name="b",first=10,last=20,gate_time=0)],
                            initial_landings=[
                                dict(use=0,name="a",to=ram,bytes=512,released=10),
                                dict(use=1,name="b",to=ram,bytes=512,released=20)]))
        self.assertTrue(any("share bytes at one time" in error for error in errors))
