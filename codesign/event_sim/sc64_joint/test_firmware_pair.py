"""Ordinary SD interference needs a live, different pending page."""
import unittest

from ..v8_native_buffers import Call, simulate
from .firmware_pair import POLL, ages, ticks, vectors
from .firmware_pair_score import adjusted, extra, verify_transfer


class FirmwarePairTest(unittest.TestCase):
    def setUp(self):
        self.clocks={25:[dict(charges={"fast":dict(publish_cache=4,fast_arm=2,pi_issue=1)})]*2}
        self.group=[Call(i,100+25*i,25,32,12,"within",((1,100,17,10),)*2) for i in range(3)]

    def test_one_pair_for_two_edges(self):
        v,=vectors([self.group],self.clocks)
        self.assertEqual(v["args"],[100,25,125,25,ticks(7),ticks(7)])
        self.assertEqual(v["count"],2)
        self.assertEqual(ages(self.group,0,{}),[0,0])

    def test_fresh_already_done_and_partial(self):
        a,b=self.group[:2]
        lut={(25,25,0,0):32}
        self.assertEqual(extra(lut,a,b,0,self.clocks,0,0),(15,"fresh"))
        self.assertEqual(extra(lut,a,b,93,self.clocks,0,0),(0,"done"))
        with self.assertRaisesRegex(ValueError,"missing age"):
            extra(lut,a,b,92,self.clocks,0,0)
        self.assertEqual(extra(lut,a,b,90,self.clocks,0,3),(0,"done"))

    def test_fixed_serial_reference(self):
        ref=simulate(self.group,0,2)
        trial,stats=adjusted(self.group,{(25,25,0,0):32},self.clocks,0,{})
        self.assertEqual(stats["penalty"],30)
        self.assertEqual(trial["elapsed"]-ref["elapsed"],30)
        self.assertEqual(ref["serial"]-trial["elapsed"],ref["saved"]-30)
        self.assertEqual(self.group[1].costs[0][1],100)

    def test_rows_can_hide_an_elongated_read(self):
        group=[Call(i,100+i*25,25,64,2000,"within",((3,300,17,10),)*2) for i in range(3)]
        self.assertGreater(ages(group,0,POLL)[1],0)
        trial,stats=adjusted(group,{(25,25,0,0):32},self.clocks,0,POLL)
        self.assertEqual(stats["penalty"],15)
        self.assertEqual(trial["elapsed"],simulate(group,0,2,**POLL)["elapsed"])

    def test_separate_slots_and_confirmed_return(self):
        j=dict(case=1,offset=0,lba=7,sectors=20,staged=1,error=0,response=2,rx=20,dat=25,
               store=22,ack=23,dma=24,sync=30,end=35,cmds=2,stops=1,polls=2,stores=5120,
               accepts=5120,rx_bytes=10240,pi=0,seen=0,peak=40,stalls=0)
        r=dict(case=1,slot=1,lba=7,sectors=20,old_lba=2,old_sectors=5,delay=-1,
               done=38,started=39,errors=0,peak=40,pause=0,blocked=0,pi_ticks=0)
        args=(1,1,7,20,2,5,-1)
        verify_transfer(j,r,*args)
        with self.assertRaisesRegex(ValueError,"isolated"):
            verify_transfer(j,dict(r,started=34),*args)
        with self.assertRaisesRegex(ValueError,"wrong pair"):
            verify_transfer(j,dict(r,slot=0),*args)
