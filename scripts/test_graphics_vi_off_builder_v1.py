"""Host-only, fast wiring/safety regression for opt-in flag."""
import ast,hashlib,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
class TestFlag(unittest.TestCase):
    def test_default_off_legacy_guest_source_exact(self):
        from scripts.build_heldout_x5_v6 import staged_main_bytes
        historical=pathlib.Path('/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/builds_standin_v2/g3l2/source/benchmarks/n64/e2e_decoder_v1/main.c')
        self.assertEqual(staged_main_bytes(vi_off=False),historical.read_bytes())
        self.assertIn(b'X5V6_VI_OFF',staged_main_bytes(vi_off=True))
        self.assertNotIn(b'X5V6_VI_OFF',staged_main_bytes(vi_off=False))
    def test_builder_flag_defaults_false(self):
        src=(ROOT/'scripts/build_heldout_x5_v6.py').read_text()
        self.assertIn('ap.add_argument("--vi-off", action="store_true"',src)
        self.assertIn('if vi_off and (build != "g5l2" or not real or moe_e or sd_bram)',src)
        self.assertIn('cmd.insert(-1, "X5V6_VI_OFF=1")',src)
    def test_makefile_default_has_no_flag(self):
        src=(ROOT/'benchmarks/n64/heldout_x5_v6/Makefile').read_text()
        self.assertIn('ifeq ($(X5V6_VI_OFF),1)',src)
        self.assertIn('CFLAGS += -DX5V6_VI_OFF=1',src)
    def test_guest_flag_is_preprocessed_and_restored(self):
        s=(ROOT/'benchmarks/n64/heldout_x5_v6/x5v6_main.c').read_text()
        self.assertIn('#define X5V6_VI_OFF 0',s)
        self.assertIn('if (vi_blanked) *x5v6_vi_ctrl = vi_restore;',s)
        self.assertIn('*x5v6_vi_ctrl = vi_restore;',s)
        self.assertEqual(s.count('t64_crash_recovery_install();'),1)
    def test_freeze_existing(self):
        p=ROOT/'codesign/graphics_interleave_v1/predictions_frozen_v1.json'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),
          'a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545')
if __name__=='__main__':unittest.main()
