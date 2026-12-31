"""Check packed residency identities, action custody and final link boundaries."""
from copy import deepcopy
import unittest

from joint_rdram_packed import bind_floorplan, early_waves


def inputs():
    band = dict(id="dense.k.0.0",image="image",layer=0,expert=None,role="k",row=0,
                file_offset=0,lba=16136448,sd_sectors=56,pi_bytes=28672,
                valid_bytes=28416,pi_offset=0)
    request = dict(row=0,lba=band["lba"],sectors=56,valid_bytes=28416,pi_bytes=28672,
                   cart=0x12200800,skip=0)
    row = dict(id=band["id"],band=band,size=28672,address=0x80440040,
               guarded_range=[0x8044003c,0x80447044],
               original_cart_range=[0x12200800,0x12207800],pi_valid_offset=0,
               cold_cart_address=0x12000200,warm_cart_backing=False,
               acquire="prefill.join_restore",release="quiesced_handback")
    layout = dict(section=[0x80440000,0x80448000],allocations=[row],payload_bytes=28672,
                  reservations={"rebased_heap":[0x80447050,0x8045c1c0]})
    plan = dict(schema="b50-full-memory-v1",selected_case_id="example",
                cases={"example":{"image":"image","rdram":layout}})
    placement = {"groups":[dict(id="dense.k.0",mode="resident",role="k",layer=0,
                               requests=[request])]}
    return plan,placement


class PackedBindingTest(unittest.TestCase):
    def test_linked_arena_end_and_exact_guard(self):
        plan, placement = inputs()
        arm = bind_floorplan(plan, placement, scout=False)
        nm = "80440000 00007050 B jpk_store\n80447050 B __bss_end\n"
        self.assertEqual(arm.verify(nm),{"dense.k.0.0":[0x8044003c,0x80447044]})
        with self.assertRaises(ValueError):
            arm.verify(nm+"80446000 00000040 b claimed\n")
        with self.assertRaises(ValueError):
            arm.verify(nm.replace("80447050 B","80447060 B"))

    def test_changed_geometry_and_scratch(self):
        plan, placement = inputs()
        for field, value in (("cold_cart_address",0x12200800),("warm_cart_backing",True),
                             ("guarded_range",[0x8044003c,0x80447040])):
            changed = deepcopy(plan)
            changed["cases"]["example"]["rdram"]["allocations"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                bind_floorplan(changed,placement,scout=False)

    def test_cold_selected_band_cannot_belong_to_prefetch(self):
        plan, placement = inputs()
        arm = bind_floorplan(plan,placement,scout=True)
        group = placement["groups"][0]
        cold = {"groups":[group]}
        chunk = dict(id=group["id"],backend="compound",first=0,count=1,actions=[])
        arm.verify_cold(cold,{"chunks":[chunk]})
        chunk["backend"] = "split"
        with self.assertRaises(ValueError):
            arm.verify_cold(cold,{"chunks":[chunk]})

    def test_only_the_next_issue_may_enter_a_retained_visit(self):
        plan, placement = inputs()
        arm = bind_floorplan(plan,placement,scout=True)
        packets = [dict(lba=16136448+i,source=0x12200800+i*512,bytes=28672)
                   for i in range(384)]
        actions = [[0,op,0,0] for op in ("PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE")]
        waves = {"waves":[dict(role="k",packets=packets,actions=actions)]}
        self.assertEqual(arm.verify_schedule(waves),(1,)+(0,)*383)
        early = early_waves(waves,{packets[0]["lba"]})
        self.assertEqual(early["waves"][0]["actions"][:6],
                         [[0,"PI_ISSUE",0,0],[0,"PI_JOIN_RESTORE",0,0],[1,"PI_ISSUE",0,1],
                          [0,"USE",0,0],[0,"RELEASE",0,0],[1,"PI_JOIN_RESTORE",0,1]])
        self.assertEqual(arm.verify_schedule(early),(1,)+(0,)*383)
        for at,row in ((1,[1,"PI_ISSUE",0,1]),(2,[2,"PI_ISSUE",0,1]),(3,[1,"PI_ISSUE",0,1])):
            changed = actions[:at]+[row]+actions[at:]
            with self.assertRaises(ValueError):
                arm.verify_schedule({"waves":[dict(waves["waves"][0],actions=changed)]})


if __name__ == "__main__":
    unittest.main()
