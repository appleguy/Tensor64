"""Exercise the real host harness input boundary with a stub decoder; no model is loaded."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "benchmarks/n64/e2e_decoder_v1/host_test.c"
STUB = r'''
#include "e2e_core.h"
const e_backend e_cpu_backend = {0};
bool e_model_load(e_model *m, const uint8_t *p, size_t n) { (void)m; (void)p; (void)n; return true; }
void e_model_set_engram_tables(e_model *m, const uint8_t *p, uint32_t a) { (void)m; (void)p; (void)a; }
void e_state_reset(e_state *s) { (void)s; }
void e_engram_prefetch(const e_model *m, e_state *s, unsigned t, const e_backend *b) { (void)m; (void)s; (void)t; (void)b; }
int e_step(const e_model *m, e_state *s, const e_backend *b, unsigned t, bool l) { (void)m; (void)s; (void)b; (void)t; (void)l; return 1; }
uint32_t e_crc32_be_floats(const float *x, unsigned n) { (void)x; (void)n; return 0; }
'''


class HostPromptBounds(unittest.TestCase):
    def test_extended_context_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stub = tmp / "stub.c"
            stub.write_text(STUB)
            binary = tmp / "harness256"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DE_CTX_CFG=256",
                            "-I", str(SOURCE.parent), str(SOURCE), str(stub), "-o", str(binary)], check=True)
            weights, prompt = tmp / "weights", tmp / "prompt"
            weights.write_bytes(b"x")
            for length, count, expected in [(128, 128, 0), (129, 128, 2), (1, 255, 0), (1, 256, 2)]:
                with self.subTest(length=length, count=count):
                    prompt.write_text("1 " * length)
                    run = subprocess.run([str(binary), str(weights), str(prompt), str(count)], capture_output=True)
                    self.assertEqual(run.returncode, expected, run.stderr)
                    if expected == 0:
                        self.assertEqual(len(run.stdout.splitlines()), count)

    def test_input_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stub = tmp / "stub.c"
            stub.write_text(STUB)
            binary = tmp / "harness"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(SOURCE.parent),
                            str(SOURCE), str(stub), "-o", str(binary)], check=True)
            weights = tmp / "weights"
            weights.write_bytes(b"x")
            prompt = tmp / "prompt"
            cases = [
                ("1 " * 127, "1", 0), ("1 " * 128, "1", 2),
                ("1 " * 129, "1", 2), ("", "1", 2),
                ("8192", "1", 2), ("-1", "1", 2), ("1 junk", "1", 2), ("0" * 128, "1", 2),
                ("1", "0", 2), ("1", "-1", 2), ("1", "128", 2),
                ("1", "1x", 2),
            ]
            for ids, count, expected in cases:
                with self.subTest(ids=ids, count=count):
                    prompt.write_text(ids)
                    run = subprocess.run([str(binary), str(weights), str(prompt), count], capture_output=True)
                    self.assertEqual(run.returncode, expected, run.stderr)
            prompt.unlink()
            run = subprocess.run([str(binary), str(weights), str(prompt), "1"], capture_output=True)
            self.assertEqual(run.returncode, 2)


if __name__ == "__main__":
    unittest.main()
