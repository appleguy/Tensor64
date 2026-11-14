"""No console: exact assembly anchors, unchanged kernels and bounded scratch."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import rsp_command_stamp as p


class RspStampTest(unittest.TestCase):
    def test_asm_instruments_only_key_value_end_post_output(self):
        src=ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S"
        orig=src.read_bytes()
        stamped=p.patch_rsp(orig)
        nulled=p.patch_rsp(orig,null_clock=True)
        self.assertNotEqual(stamped,orig)
        self.assertGreater(len(stamped),len(nulled))  # mnemonics differ, assembled instruction sizes must match
        self.assertEqual(stamped.count(b"mfc0 fp,COP0_DP_CLOCK"),2)
        self.assertEqual(stamped.count(b"mfc0 k0,COP0_DP_CLOCK"),2)
        self.assertEqual(nulled.count(b"mfc0 fp,COP0_DP_CLOCK"),0)
        self.assertEqual(stamped.count(b"li t0,15"),2)
        self.assertIn(b"li t7,KW0",stamped)
        self.assertIn(b"li t6,0x5436434b",stamped)
        self.assertIn(b"li t6,0x54364356",stamped)
        self.assertEqual(stamped.count(b"jal DMAOut"),4)
        for label in (b"KeyDot_Run:\n",b"ValueDot_Run:\n"):
            self.assertEqual(stamped.count(label),1)
        with self.assertRaises(ValueError):
            p.patch_rsp(stamped)
        self.assertEqual(orig,src.read_bytes())

    def test_pipeline_stays_exact_and_guest_sample_is_sparse(self):
        raw=(ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h").read_bytes()
        s=p.patch_attention(raw)
        self.assertEqual(s.count(b"g3_rc_arg("),2)
        self.assertIn(b'#include "g3_rsp_command_stamp.h"',s)
        with self.assertRaises(ValueError):
            p.patch_attention(s)
        h=(HERE/"rsp_command_stamp.h").read_text()
        for required in ("G3_RC_SAMPLES=16","tok%8u","G3_RC_KINDS=2",
                         "ring_depth=1","ring_record_bytes=16",
                         "kernel_cache_wbi(g3_rc_mailbox","kernel_cache_inv(g3_rc_mailbox",
                         "delta=(end-begin)&0xffffffu"):
            self.assertIn(required,h)
        guest=b"        uint32_t t0=TICKS_READ();\n        uint32_t elapsed=TICKS_READ()-t0;\n    w7_log(\"T64BENCH,G3_SUSTAINED_DONE,"
        staged=p.patch_generated_main(guest)
        self.assertIn(b"g3_rc_begin(pos);",staged)
        self.assertIn(b"g3_rc_end(pos);",staged)
        self.assertIn(b"g3_rc_dump();",staged)
        with self.assertRaises(ValueError):p.patch_generated_main(staged)
        self.assertEqual(raw,(ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h").read_bytes())


if __name__=="__main__":unittest.main()
