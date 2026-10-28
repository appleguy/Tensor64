"""Host checks for Q6's listener window, boot stages, and stack entry."""
from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[3]
PROBE = ROOT / "benchmarks/n64/rsp_multipos_i4_probe"


class Q6BootStagesTests(unittest.TestCase):
    def test_serial_production_path_decodes_grouped_output_after_dma_fence(self):
        source = (PROBE / "main_q6.c").read_text(encoding="utf-8")
        self.assertIn("production_raw[T64MP_MAX_POSITIONS][T64MP_OUTPUT_BYTES]", source)
        verify = source[source.index("static bool verify_oracle_and_serial_production"):
                        source.index("static void decode_candidate")]
        self.assertIn("physical24(production_raw[p])", verify)
        self.assertIn("data_cache_hit_writeback_invalidate(production_raw", verify)
        self.assertIn("rspq_flush();", verify)
        self.assertIn("rspq_wait();", verify)
        self.assertIn("data_cache_hit_invalidate(production_raw", verify)
        self.assertIn("t64mp_unpack_production_output(production_raw[p]", verify)
        self.assertLess(verify.index("rspq_wait();"),
                        verify.index("data_cache_hit_invalidate(production_raw"))
        self.assertLess(verify.index("t64mp_unpack_production_output"),
                        verify.index("production[p][r] != oracle[p][r]"))

    def test_listener_delay_and_boot_stages_precede_success_start(self):
        source = (PROBE / "main_q6.c").read_text(encoding="utf-8")
        main = source[source.index("int main(void)"):]
        ordered = [
            "t64_crash_recovery_install();",
            "debug_init_usblog();",
            "sc64aux_init(NULL);",
            "wait_ms(Q6_BOOT_LISTENER_WAIT_MS);",
            'debugf("T64MPQ,BOOT,stage=pre_mailbox\\n");',
            "if (!t64q6mb_begin_run(&mailbox_summary))",
            'debugf("T64MPQ,BOOT,stage=post_mailbox\\n");',
            "rspq_init();",
            "production_overlay = rspq_overlay_register(&rsp_scaled_i4_prod);",
            "multipos_overlay = rspq_overlay_register(&rsp_multipos_q6);",
            'debugf("T64MPQ,BOOT,stage=post_rspq_overlays\\n");',
            'debugf("T64MPQ,START,',
        ]
        offsets = [main.index(item) for item in ordered]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn("Q6_BOOT_LISTENER_WAIT_MS = 3000u", source)

        stage_records = [item for item in ordered if "stage=" in item]
        for record in stage_records:
            self.assertEqual(main.count(record), 1)
            self.assertLess(len(record), 64)

        mailbox_failure = main.index("if (!t64q6mb_begin_run(&mailbox_summary))")
        post_mailbox = main.index('debugf("T64MPQ,BOOT,stage=post_mailbox\\n");')
        failure_branch = main[mailbox_failure:post_mailbox]
        self.assertIn('debugf("T64MPQ,FAIL,reason=mailbox_start_invalidate\\n");',
                      failure_branch)
        self.assertNotIn("T64MPQ,START", failure_branch)

    def test_linked_elf_uses_expected_stack_entry(self):
        makefile = (PROBE / "Makefile.q6").read_text(encoding="utf-8")
        stack_entry = (ROOT / "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S")
        assembly = stack_entry.read_text(encoding="utf-8")

        self.assertIn("LDFLAGS += -e,t64_stack_entry", makefile)
        self.assertIn("readelf -h", makefile)
        self.assertIn("0x80000400", makefile)
        self.assertIn("t64_stack_entry", makefile)
        self.assertIn(".equ __stack, 0x801F0000", assembly)
        self.assertIn("lui     $sp, %hi(__stack)", assembly)
        self.assertIn("j       _start", assembly)


if __name__ == "__main__":
    unittest.main()
