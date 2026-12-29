"""TBLK timer boundary, receipt and handback tests."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from live_cold_build import cold_wait
from live_cold_receipt import validate
from test_live_resident_receipt import fixture


def capture(*args):
    return fixture(*args).replace("TBLC,", "TBLK,").replace("tblc28", "tblk28")


class Cold(unittest.TestCase):
    def test_timeout(self):
        kernel = subprocess.check_output(
            ["git", "show", "18b267889:benchmarks/n64/tinybrain_packed_kernels/packed_kernels.c"],
            cwd=Path(__file__).parent, text=True)
        wait = kernel[kernel.index("static bool wait_sp("):kernel.index("static bool transfer(")]
        source = r"""
#include <stdbool.h>
#include <stdint.h>
#include <assert.h>
static unsigned reads, checks, polls, limit, delta, start;
static uint32_t pk_count(void) { return reads++ ? start + delta : start; }
static const unsigned busy_then_done[] = {0,1};
#define SP_STATUS (busy_then_done + polls++)
#define TICKS_FROM_MS(ms) (++checks, limit)
""" + cold_wait(wait) + r"""
int main(void) {
    const unsigned limits[] = {11718750u, 18000000u};
    const unsigned cases[] = {0,11718749,11718750,11718751,17999999,18000000,18000001,UINT32_MAX};
    for (unsigned console=0;console<2;++console)
        for (unsigned wrap=0;wrap<2;++wrap)
            for (unsigned i=0;i<sizeof cases/sizeof *cases;++i) {
                limit=limits[console]; delta=cases[i]; start=wrap?UINT32_MAX-7:0;
                reads=checks=polls=0;
                assert(wait_sp(1,1)==(delta<=limit));
                assert(reads==2 && checks==(delta>11718750u));
                assert(polls==1+(delta<=limit));
            }
    reads=checks=0; polls=1;
    assert(wait_sp(1,1) && reads==1 && !checks);
}
"""
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="cold-test-") as folder:
            binary = str(Path(folder) / "wait")
            subprocess.run(["cc", "-O2", "-x", "c", "-", "-o", binary], check=True,
                           input=source, text=True, env=dict(os.environ, TMPDIR=folder))
            subprocess.run([binary], check=True)

    def test_capture(self):
        for tokens, hits in (((1,), 0), ((3, 7), 12), ((31928, 21661, 25, 7), 13),
                             ((11, 8, 5, 4), 0)):
            raw = capture(tokens, hits)
            result = validate(raw.splitlines())
            self.assertEqual(result["media"]["build"], "tblk28")
            self.assertEqual(result["terminal"], raw.splitlines()[-1])
            self.assertEqual(result["live"]["hits"], hits)
            self.assertEqual(result["ids"]["steps"], len(tokens) - 1)

    def test_reject(self):
        raw = capture()
        for bad in (fixture(), raw.replace("tblk28", "tblc28"), raw.splitlines()[-1],
                    raw.replace("TBLK,LAND", "TBLJ,LAND"), raw.replace("hits=13", "hits=14"),
                    raw.replace("release=1", "release=0"), raw.replace("drain=1", "drain=0"),
                    raw + "\nTBLK,FAIL,code=3", "TBLK,NO_CART,issued=0"):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
