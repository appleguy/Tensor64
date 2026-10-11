"""Regression tests: Q1 verification must fail closed for stale ROM telemetry."""
import unittest
from verify_q1_arena_run import validate

ID = "t64rom1:0123456789abcdef01234567"
ROM = f"header {ID} footer".encode()
RECORD = ("T64BENCH,RDRAM_ARENA,local_used=376064,local_capacity=393216,"
          "device1_used=2862080,device1_capacity=3932160,"
          "slab0=0x80400000,slab1=0x8055d600,"
          "heap_break=0x800b7000,heap_limit=0x80400000\n")
LOG = (f"META,rom_build_id={ID}\n" + RECORD +
       "T64BENCH,Q1_PI_TRAFFIC,step=0,embedding=2048,matrices=14310400,lm_head=2097152,tokenizer=48\n"
       "T64BENCH,TOKEN,step=0,id=533,ticks=1,tok_s_milli=1,piece= She\n")


class Q1VerificationTests(unittest.TestCase):
    def test_valid_partial(self):
        v = validate(ROM, LOG)
        self.assertEqual(v["generated_tokens_verified"], 1)
        self.assertGreaterEqual(v["remaining_cache_mib"], 4.0)

    def test_stale_capture(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            validate(ROM, LOG.replace(ID, "t64rom1:aaaaaaaaaaaaaaaaaaaaaaaa"))

    def test_old_capture_with_no_id(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            validate(ROM, LOG.replace(f"META,rom_build_id={ID}\n", ""))

    def test_unsafe_heap(self):
        with self.assertRaisesRegex(ValueError, "heap"):
            validate(ROM, LOG.replace("heap_limit=0x80400000", "heap_limit=0x807f0000"))

    def test_incorrect_pi_bytes(self):
        with self.assertRaisesRegex(ValueError, "PI byte"):
            validate(ROM, LOG.replace("matrices=14310400", "matrices=14310401"))

    def test_golden_mismatch(self):
        with self.assertRaisesRegex(ValueError, "token mismatch"):
            validate(ROM, LOG, LOG.replace("id=533", "id=534"))

    def test_emulator_completion(self):
        complete = LOG + "STATUS,t64_q1_decoder,passed\nT64BENCH,SAVE_DMA_COMPLETE,DONE,seq=67\n"
        self.assertTrue(validate(ROM, complete, require_complete=True)["decoder_completed"])

    def test_requires_explicit_completion(self):
        with self.assertRaisesRegex(ValueError, "completion"):
            validate(ROM, LOG, require_complete=True)


if __name__ == "__main__":
    unittest.main()
