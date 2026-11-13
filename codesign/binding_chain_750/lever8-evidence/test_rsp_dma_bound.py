"""Opt-in SP DMA upper-call-bound assembly, no physical console access."""
from __future__ import annotations
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import rsp_dma_bound as dma
import rsp_command_stamp as cmd


class RspDmaSourceTest(unittest.TestCase):
    def setUp(self):
        self.asm=ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S"
        self.raw=self.asm.read_bytes()
        self.h=(HERE/"rsp_command_stamp.h").read_bytes()

    def test_two_call_brackets_and_null_arm_with_no_existing_source_mutation(self):
        for phase in ("input","output"):
            for null in (False,True):
                with self.subTest(phase=phase,null=null):
                    patched=dma.patch_rsp(self.raw,phase=phase,null_clock=null)
                    # The baseline RSP kernel has only 2 ordinary result DMAOut calls.
                    self.assertEqual(patched.count(b"jal DMAOut"),4)
                    self.assertEqual(patched.count(b"jal DMAIn\n"),2)
                    self.assertEqual(patched.count(b"li t7,KW0"),2)
                    self.assertEqual(patched.count(b"li t0,15"),2)
                    self.assertEqual(patched.count(b"mfc0 fp,COP0_DP_CLOCK"),0 if null else 2)
                    self.assertEqual(patched.count(b"mfc0 k0,COP0_DP_CLOCK"),0 if null else 2)
                    for cmd_name in (b"KeyDot_Run:",b"ValueDot_Run:"):
                        self.assertEqual(patched.count(cmd_name),1)
                    with self.assertRaises(ValueError):dma.patch_rsp(patched,phase=phase)
                    hdr=dma.patch_header(self.h,phase=phase)
                    self.assertEqual(hdr.count(b"T64RSPDMA"),3)
                    self.assertIn(b"scope=call_wall_upper_bound",hdr)
                    self.assertIn(f"phase={phase}".encode(),hdr)
                    with self.assertRaises(ValueError):dma.patch_header(hdr,phase=phase)
        self.assertEqual(self.asm.read_bytes(),self.raw)

    def test_in_call_clock_position_is_not_whole_command(self):
        for phase in ("input","output"):
            s=dma.patch_rsp(self.raw,phase=phase).decode()
            for label in ("KeyDot_Run","ValueDot_Run"):
                part=s.split(label+":\n",1)[1]
                if label=="KeyDot_Run":part=part.split("ValueDot_Run:\n",1)[0]
                begin=part.index("mfc0 fp,COP0_DP_CLOCK")
                end=part.index("mfc0 k0,COP0_DP_CLOCK")
                if phase=="input":
                    dma_call=part.index("jal DMAIn\n")
                    self.assertLess(begin,dma_call)
                    self.assertLess(dma_call,end)
                    self.assertLess(end,part.index("jal DMAInAsync\n"))
                else:
                    self.assertGreater(begin,part.index("jal DMAInAsync\n"))
                    self.assertLess(begin,part.index("jal DMAOut\n"))
                    self.assertLess(part.index("jal DMAOut\n"),end)
                self.assertLess(end,part.index("li t7,KW0"))


if __name__=="__main__":unittest.main()
