"""Host contract tests for V31 opt-in fast texture/paint/scatter helpers."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import tempfile
import unittest

PAINT_SRC = r'''
#include "fine_world.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define ASSERT(e) do { if(!(e)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #e); return 1; } } while(0)
static uint8_t tex[512 * 240] __attribute__((aligned(16)));
static uint16_t palette[256];
static uint16_t fb[480 * 512] __attribute__((aligned(32)));
int main(void) {
    uint32_t rng = 0x51f2a9c3u;
    for (int i = 0; i < 512 * 240; i++) { rng = rng * 1664525u + 1013904223u; tex[i] = (uint8_t)(rng >> 24); }
    for (int i = 0; i < 256; i++) { rng = rng * 1664525u + 1013904223u; palette[i] = (uint16_t)(rng >> 12); }
    for (int i = 0; i < 480 * 512; i++) fb[i] = 0x3939u;
    life_fine_paint_band(fb, 512, tex, 512, palette, NULL, 0, 24);
    life_fine_paint_band(fb, 512, tex, 512, palette, NULL, 24, 24);
    life_fine_paint_band(fb, 512, tex, 512, palette, NULL, 216, 24);
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 480 * 512; i++) { h ^= fb[i]; h *= 1099511628211ull; }
    printf("PAINT %016llx\n", (unsigned long long)h);
    return 0;
}
'''

HELPER_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#define CHECK(e) do { if(!(e)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #e); return 1; } } while(0)
int main(void) {
    for (int level = -20000; level <= 20000; level++) {
        int ref = level < 0 ? 0 : (level > 255 ? 255 : level);
        CHECK(life_level_clamp255(level) == ref);
#if LIFE_TEXTURE_V2
        CHECK((int)life_level_clamp255_v2(level) == ref);
#endif
    }
    life_texture_detail_init();
    for (unsigned p = 0; p < 16; p++) for (unsigned e = 0; e < 256; e++) {
        int ref = life_phase_energy_light(p, e) + (int)e / 3;
        CHECK(life_texture_detail(p, e) == ref);
#if LIFE_TEXTURE_V2
        CHECK(life_texture_detail_fast(p, e) == ref);
        CHECK((int)life_texture_detail_lut[(p << 8) | e] == ref);
#endif
        for (int base = 0; base <= 255; base += 51) {
            int trail = (int)((3u * p + e) & 255u);
            int density = (int)((p + e) & 255u);
            int level = base + life_texture_detail(p, e) + trail * 2 + density / 4;
            int expect = level < 0 ? 0 : (level > 255 ? 255 : level);
            CHECK(life_level_clamp255(level) == expect);
        }
    }
    puts("PASS fast clamp and LUT");
    return 0;
}
'''

class V32FastTests(unittest.TestCase):
    def _cc(self):
        cc = shutil.which("clang") or shutil.which("cc")
        if not cc:
            self.skipTest("host C compiler missing")
        return cc

    def test_paint_fast_matches_scalar_big_endian_pack(self):
        cc = self._cc()
        with tempfile.TemporaryDirectory(prefix="v32-paint-") as td:
            src = Path(td) / "paint.c"
            src.write_text(PAINT_SRC)
            hashes = []
            for fast in (0, 1):
                exe = Path(td) / f"paint{fast}"
                args = [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-pedantic", "-DLIFE_FINE_WIDE=1", "-DLIFE_VIDEO_480I=1",
                        "-DLIFE_VIDEO_DOWNSAMPLE=0", "-DLIFE_PAINT_UNBADGED_FAST=1",
                        f"-DLIFE_PAINT_FAST={fast}", "-I",
                        str(Path(__file__).parent), str(src), "-o", str(exe)]
                cp = subprocess.run(args, capture_output=True, text=True, timeout=30)
                self.assertEqual(cp.returncode, 0, cp.stderr)
                run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("PAINT ", run.stdout)
                hashes.append(run.stdout.strip())
            self.assertEqual(hashes[0], hashes[1])
            self.assertNotEqual(hashes[0], "PAINT 0000000000000000")

    def test_fast_clamp_and_lut_exact(self):
        cc = self._cc()
        with tempfile.TemporaryDirectory(prefix="v32-helper-") as td:
            src = Path(td) / "helper.c"
            exe = Path(td) / "helper"
            src.write_text(HELPER_SRC)
            for extra in ([], ["-DLIFE_TEXTURE_V2=1", "-DLIFE_CLAMP_BRANCH=0"],
                          ["-DLIFE_TEXTURE_V2=1", "-DLIFE_CLAMP_BRANCH=1"],
                          ["-DLIFE_TEXTURE_V2=1", "-DLIFE_TEXTURE_LUT_FOLD=1", "-DLIFE_CLAMP_BRANCH=0"],
                          ["-DLIFE_TEXTURE_V2=1", "-DLIFE_TEXTURE_LUT_FOLD=1", "-DLIFE_CLAMP_BRANCH=1"]):
                args = [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-pedantic", "-DLIFE_TEXTURE_LUT=1", "-DLIFE_RIDGE_GLOW=0",
                        *extra,
                        "-include", str(Path(__file__).parent / "life_light_rows.h"),
                        "-I", str(Path(__file__).parent), str(src), "-o", str(exe)]
                cp = subprocess.run(args, capture_output=True, text=True, timeout=30)
                self.assertEqual(cp.returncode, 0, cp.stderr)
                run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("PASS fast clamp and LUT", run.stdout)

if __name__ == "__main__":
    unittest.main()
