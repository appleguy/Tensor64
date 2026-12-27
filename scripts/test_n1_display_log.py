"""Host-only tests. Read the accepted 2-P USB capture in place when mounted."""
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

if __package__:
    from . import n1_display_log as log
else:
    import n1_display_log as log


ORIGINAL = Path("/Volumes/NVM/T64-build/holdout-sdvi-20261225-r4/narrow_control/"
                "physical-placement-20261225/2-P/guest_usb.log")


def markers(arm):
    eligible = int(arm[1:])
    lines = [f"SLOTS,test=N1_DISPLAY_SLOTS,arm={arm},allocated=62,eligible={eligible},"
             "stride=41312,pi=40/0/15/0,extra_sd=0"]
    for i, borrowed in enumerate((24, 21, 17, 14)):
        lo = 0x8025A490 - borrowed * 41312
        lines.append(f"SLOT_MAP,pos={i*16},active={eligible+borrowed},borrowed={borrowed},"
                     f"first=80250330,lo={lo:08x},hi=8025a490")
    return ("\n".join(lines) + "\n").encode()


def synthetic(arm="P062"):
    # Deliberately made-up IDs, CRCs and times for protocol tests only.
    width = 320 if arm[0] == "P" else 640
    rows = [f"VI,control=12802,width={width},origin=717440,rows=0", "SDL,list=1",
            "KEPT,26,slots=62,bytes=3236352,free=56512", "SD,csize=256,breaks=0,mem=8388608",
            f"PLACE,arm={arm[0]},res=800fa2b0,state=80127240,kv=8013a490,area=8025a4c0,"
            "slot0=8025a4c0,pb=a0125220,kept0=804cba30,keptlast=807d2200",
            markers(arm).decode().rstrip(), "XINIT,mode=1,pool=2048,read_errors=0,list=1"]
    for pos in range(64):
        rows.append(f"T 0 {pos} {pos} {pos:08x} 400.0")
        if pos >= 6:
            rows += [f"P {pos} pi=2.0 sd=1.0 gemv=1.0 idle=1.0 pair=1.0 load=1.0 w8=1.0 "
                     "attn=1.0 choose=1.0 read=1.00MB rest=1.0",
                     f"B {pos} token_ticks=18750000 cart_bytes=1000000 dma_ticks=100 busy_ticks=200 bursts=3"]
    rows += ["S,err=none,steps=58,mean_ms=400.00", "XS,tokens=0,sectors=0,bad=0,fail=0",
             "STATUS,N1_DISPLAY_SLOTS,passed", "SAVE_DMA_COMPLETE,DONE"]
    return ("\n".join(rows) + "\n").encode()


class DisplayLogTest(unittest.TestCase):
    @unittest.skipUnless(ORIGINAL.is_file() and shutil.which("zhash"), "needs mounted 2-P and zhash")
    def test_authoritative_token_oracle(self):
        original = ORIGINAL.read_bytes()
        text = original.replace(b"XINIT,", markers("P062") + b"XINIT,")
        text = text.replace(b"STATUS,heldout_x5_v6,", b"STATUS,N1_DISPLAY_SLOTS,")
        result = log.verify("P062", text)
        self.assertEqual((result["tokens"], result["steps"]), (64, 58))
        self.assertAlmostEqual(result["mean_ms"], 453.8557807816092)
        self.assertEqual(result["samples"][0]["token_ticks"], 20932333)
        self.assertEqual(result["samples"][-1]["pos"], 63)
        json.dumps(result, allow_nan=False)
        for old, new in ((b"T 0 0 78 ", b"T 0 0 79 "), (b"0f59d7c0", b"0f59d7cf")):
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, "oracle"):
                log.verify("P062", text.replace(old, new))
        with self.assertRaisesRegex(ValueError, "SLOTS"):
            log.verify("P062", original)

    @patch.object(log, "_check_oracle")
    def test_arm_geometry_and_aligned_deltas(self, check):
        for arm in ("P062", "W062", "P060", "W060"):
            data = log.verify(arm, synthetic(arm).replace(b"\n", b"\r\n"))
            self.assertEqual(data["vi"]["width"], 320 if arm.startswith("P") else 640)
            self.assertEqual(data["kept"]["slots"], 62)
            self.assertEqual(data["slot_map"][0]["lo"], 0x80168390)
        self.assertEqual(len(check.call_args.args[0]), 64)
        left = log.verify("P062", synthetic())
        text = synthetic("W060").replace(b"18750000", b"18750001", 1)
        right = log.verify("W060", text.replace(b"res=800fa2b0", b"res=800fa2c0"))
        pair = log.compare(left, right)
        self.assertEqual(pair["delta_place"]["res"], 16)
        self.assertEqual(pair["delta_active"], [-2] * 4)
        self.assertEqual(pair["delta_allocated"], 0)
        self.assertAlmostEqual(pair["delta_mean_ms"], 1 / (46875 * 58), places=12)
        self.assertEqual(pair["deltas"][0]["token_ticks"], 1)
        right["samples"].reverse()
        with self.assertRaisesRegex(ValueError, "unaligned"):
            log.compare(left, right)

    @patch.object(log, "_check_oracle")
    def test_corruption_and_order_fail_before_oracle(self, check):
        text = synthetic()
        for old, new in [
            (b"width=320", b"width=640"), (b"PLACE,arm=P", b"PLACE,arm=W"),
            (b"slot0=8025a4c0", b"slot0=8025a4d0"), (b"slots=62", b"slots=60"),
            (b"arm=P062", b"arm=P060"), (b"eligible=62", b"eligible=60"),
            (b"pi=40", b"pi=39"), (b"extra_sd=0", b"extra_sd=1"),
            (b"pos=16", b"pos=32"), (b"active=86", b"active=84"),
            (b"first=80250330", b"first=80250331"), (b"lo=80168390", b"lo=80168380"),
            (b"hi=8025a490", b"hi=8025a48f"), (b"T 0 63 ", b"T 0 62 "),
            (b"P 6 ", b"P 7 "), (b"B 6 ", b"B 7 "), (b"18750000", b"18700000"),
            (b"read=1.00MB", b"read=1.10MB"), (b"mean_ms=400.00", b"mean_ms=399.98"),
            (b"XS,tokens=0", b"XS,tokens=1"), (b"passed", b"failed"),
            (b"SAVE_DMA_COMPLETE,DONE", b""), (b"STATUS,", b"ERR,fault\nSTATUS,"),
            (b"DONE", b"DONE\nSAVE_DMA_COMPLETE,DONE"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                log.verify("P062", text.replace(old, new, 1))
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
