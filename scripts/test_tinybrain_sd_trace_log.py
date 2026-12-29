"""Synthetic wire receipts for both TBTR paths and incomplete handback."""
import unittest

from .tinybrain_sd_trace_log import EVENTS, verify


def receipt():
    yield "TBTR,PLAN,build=tbtr28,memory=8388608,context=128,prompt=23,layers=1,arms=serial/overlap,cap=512,hz=46875000"
    serial = ((1, 2, 4, 5, 6, 8, 9, 10, 20),
              (21, 22, 24, 25, 26, 28, 29, 30, 40),
              (41, 42, 44, 45, 46, 48, 49, 50, 60))
    overlap = ((1, 2, 4, 6, 7, 10, 11, 12, 22),
               (5, 6, 13, 15, 16, 19, 20, 23, 35),
               (24, 25, 28, 30, 31, 33, 34, 36, 46))
    for arm, times in enumerate((serial, overlap)):
        base = 100 * arm
        for i, ticks in enumerate(times):
            cart = 0x12000200 + (i % 2) * 0x20000
            dram = 0x200000 + (i % 2) * 0x20000
            yield (f"TBTR,REQ,arm={arm},id={i},lba={100+10*i},sectors=10,cart=0x{cart:08x},"
                   f"dram=0x{dram:08x},edge={i},sd=0x00000000,pi=1,mask=1023")
            for kind, t in zip(EVENTS, (*ticks, ticks[-1] + (i == 0)), strict=True):
                yield f"TBTR,EVENT,arm={arm},id={i},kind={kind},t={base+t}"
        yield (f"TBTR,CHECK,arm={arm},lo={base},hi={base+70},requests=3,"
               f"lost=0,local=0,matrix={arm},expert={arm},rc=0")
    yield "TBTR,IDLE,checked=1,boot=0x03071240,terminal=0x03071240,guards=1,idle=1,error=0,denied=0"
    yield "TBTR,END,mode=sd,reason=trace,parity=1,release=0,reopen=0,restored=1,ok=1"


class TraceReceipt(unittest.TestCase):
    def test_ordered_observations(self):
        result = verify(receipt())
        self.assertTrue(result["timing_usable"])
        self.assertEqual(result["arms"]["overlap"]["requests"][1]["ticks"]["sd_result"], 113)
        self.assertEqual(result["arms"]["overlap"]["check"]["expert"], 1)

    def test_reject_corruption_and_failed_handback(self):
        raw = "\n".join(receipt())
        for written, changed in (
            ("arm=1,id=1,lba=110", "arm=1,id=1,lba=111"),
            ("id=1,kind=sd_result,t=113", "id=1,kind=sd_result,t=129"),
            ("arm=1,lo=100,hi=170,requests=3,lost=0", "arm=1,lo=100,hi=170,requests=3,lost=1"),
            ("matrix=1,expert=1", "matrix=1,expert=0"),
            ("arm=1,id=2,kind=sd_lo,t=124", "arm=1,id=2,kind=sd_lo,t=103"),
            ("id=0,kind=last_use,t=123", "id=0,kind=last_use,t=134"),
            ("restored=1,ok=1", "restored=0,ok=0"),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                verify(raw.replace(written, changed).splitlines())
        with self.assertRaises(ValueError):
            verify(raw.splitlines()[:-1])

    def test_no_cart_is_untimed(self):
        full = list(receipt())
        rows = [full[0], *(f"TBTR,CHECK,arm={arm},lo=0,hi=0,requests=0,"
                           "lost=0,local=0,matrix=0,expert=0,rc=0" for arm in range(2)),
                full[-2].replace("checked=1", "checked=0"),
                full[-1].replace("mode=sd,reason=trace,parity=1", "mode=unsupported,reason=mount,parity=0")]
        self.assertFalse(verify(rows)["timing_usable"])
