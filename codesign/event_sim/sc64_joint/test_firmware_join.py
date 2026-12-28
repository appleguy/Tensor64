"""Exercise the delayed one-slot command ledger with invented samples."""
import unittest

from .firmware_join import WIDTHS, make_vectors, verify


class JoinTest(unittest.TestCase):
    def test_widths_and_guest_clock(self):
        rows = [dict(idx=10*i+j,sector=i+79,kind="within",sectors=n,
                     retained=512,issue_slots=30+j) for i,n in enumerate(WIDTHS) for j in (1,0)]
        study = dict(hz=46_875_000,transitions=rows,
                     scenarios={"within":dict(calls=len(rows),sectors=sum(WIDTHS)*2)})
        out = make_vectors(study)
        self.assertEqual([v["ticks"] for v in out[:8]], [32]*8)
        self.assertEqual(out[-1]["ticks"],34)
        self.assertEqual(sum(v["scenario"]>=2 for v in out),8)
        rows[0]["retained"]=0
        with self.assertRaisesRegex(ValueError,"census"):
            make_vectors(study)

    def setUp(self):
        self.v = dict(idx=33,lba=13,sectors=25,ticks=220,scenario=3,fault=0)
        self.j = dict(self.v,case=1,stores=6400,words=0,stop=160,reply=176,poll=220,
                      verify=5,data0=0x02000000)
        self.job = dict(case=1,staged=1,offset=0,stores=6400,accepts=6400,rx_bytes=12800,
                        polls=2,cmds=2,stops=1,response=10,rx=100,store=101,ack=102,dma=103,
                        dat=106,sync=112,end=140,seen=0,pi=0,lba=13,sectors=25,error=0)

    def test_retired_without_a_live_lease(self):
        self.assertEqual(verify(self.v,self.job,self.j,None)["hold"],44)
        with self.assertRaisesRegex(ValueError,"lease"):
            verify(self.v,self.job,dict(self.j,words=6400),None)
        with self.assertRaisesRegex(ValueError,"lease"):
            verify(self.v,self.job,self.j,{"case":1})

    def test_failed_reply_despite_complete_writes(self):
        v = dict(self.v,scenario=0,fault=1)
        job = dict(self.job,error=1)
        j = dict(self.j,scenario=0,fault=1,data0=0x02000015)
        self.assertEqual(verify(v,job,j,None)["words"],0)
        with self.assertRaisesRegex(ValueError,"wrong reply"):
            verify(v,job,dict(j,data0=0x02000000),None)
        with self.assertRaisesRegex(ValueError,"early"):
            verify(v,job,dict(j,poll=170),None)
        with self.assertRaisesRegex(ValueError,"early"):
            verify(v,dict(job,seen=2),j,None)
        with self.assertRaisesRegex(ValueError,"lease"):
            verify(dict(v,fault=0),self.job,dict(j,fault=0,data0=0x02000000),None)
