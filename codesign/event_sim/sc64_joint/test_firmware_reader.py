"""A second SD offer cannot grant an unconfirmed or aliased source."""
import unittest

from .firmware_reader import advance, bind
from .firmware_reader_score import check_sd, difference


A=(0,1,1000,204,0x12000000)
B=(0,2,1204,25,0x12020000)
C=(0,3,1229,38,0x12000000)
CLOCKS={204:[dict(charges=dict(fast=dict(publish_cache=1000,fast_arm=100,pi_issue=100)))]}


def bands():
    return {i:dict(band_id=i,matrix_file_byte=512000,matrix_type=12,first_row=(i-1)*241,
                   rows=241) for i in (1,2,3)}


class ReaderTest(unittest.TestCase):
    def test_advance_no_reordering(self):
        plan=[(op,*req) for req in (A,B) for op in (0,1,2)]
        earlier,moved=advance(plan,bands())
        self.assertEqual(moved,[2])
        self.assertEqual(earlier,[plan[i] for i in (0,1,3,2,4,5)])
        self.assertEqual([x[-1] for x in bind(earlier,{},CLOCKS,0)],[0,0,0,2560,0,0])
        self.assertTrue(all(not x[-1] for x in bind(plan,{},CLOCKS,0)))

    def test_intervening_matrix_or_break(self):
        for k in ("matrix_file_byte","matrix_type","first_row","band_id"):
            book=bands()
            book[2][k]+=1
            self.assertFalse(advance([(2,*A),(0,*B)],book)[1])
        other=(0,2,1205,25,B[-1])
        self.assertFalse(advance([(2,*A),(0,*other)],bands())[1])

    def test_alias_is_not_an_offer(self):
        alias=(*B[:-1],0x12000200)
        plan=[(0,*A),(1,*A),(2,*A),(0,*alias),(1,*alias),(2,*alias)]
        self.assertFalse(advance(plan,bands())[1])
        with self.assertRaisesRegex(ValueError,"overlaps"):
            bind([plan[i] for i in (0,1,3,2,4,5)],{},CLOCKS,0)

    def test_stale_warm_mapping(self):
        memory={}
        bind([(0,*A),(1,*A),(2,*A)],memory,CLOCKS,0)
        bind([(2,*A)],memory,CLOCKS,0)
        bind([(0,*C),(1,*C),(2,*C)],memory,CLOCKS,0)
        with self.assertRaisesRegex(ValueError,"unfilled"):
            bind([(2,*A)],memory,CLOCKS,0)

    def test_live_sd(self):
        with self.assertRaisesRegex(ValueError,"lease"):
            bind([(0,*A),(0,*B)],{},CLOCKS,0)
        with self.assertRaisesRegex(ValueError,"confirmation"):
            bind([(0,*A),(1,*B)],{},CLOCKS,0)

    def test_ordinal_wrap_and_credit(self):
        row=dict(seq=0,run=0,req=2,lba=1204,width=25,addr=B[-1],head=0,prep=2,start=4,
                 first_rx=10,last_write=50,ready=53,poll=58,returned=60,stores=6400,acks=6400,
                 visits=800,under=8)
        check_sd(row,0,(1,*B,0),64,True,58)
        with self.assertRaisesRegex(ValueError,"HEAD"):
            check_sd(row,0,(1,*B,0),64,True,59)
        with self.assertRaisesRegex(ValueError,"traffic"):
            difference({"commands":2},{"commands":1})
