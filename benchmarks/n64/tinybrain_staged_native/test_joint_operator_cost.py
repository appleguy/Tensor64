"""Exercise the Count windows at a wrap and two different SP boundaries."""
import os
from pathlib import Path
import subprocess
import unittest

HERE = Path(__file__).resolve().parent

MOCK = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#define debugf printf
enum { DMA_MASK=12, SP_STATUS_BROKE=2 };
static uint32_t now = UINT32_MAX - 7;
static uint32_t pk_count(void) { return now++; }
static unsigned phase = 1;
unsigned jcost_phase(void) { return phase; }
#include "joint_operator_cost.inc"
int main(void)
{
    /* Outside setup, pre-halt wait, and standalone transfers are uncharged. */
    jcost_wait(DMA_MASK, 0, now-12);
    jcost_begin(5);
    jcost_wait(13, 1, now-2);
    uint32_t dma = pk_count();
    now += 2;
    jcost_wait(DMA_MASK, 0, now-2);
    jcost->dspan += pk_count() - dma;
    jcost->dma++;
    uint32_t start = pk_count();
    now += 2;
    jcost_launch(start);
    now += 4;
    jcost_wait(128, 128, now-3);
    assert(jcost_running);
    JCOST_FOLD(now += 6);
    now += 5;
    jcost_wait(15, 3, now-4);
    assert(!jcost_running);
    JCOST_FOLD(now += 4);
    jcost_end();
    phase = 2;
    jcost_begin(10);
    now += 99;
    jcost_end();
    jcost_report(3);
}
"""


class CountTest(unittest.TestCase):
    def test_windows(self):
        folder = Path(os.environ.get("T64_TEST_DIR", HERE)).resolve()
        exe = folder / f"count-window-{os.getpid()}"
        self.addCleanup(exe.unlink, missing_ok=True)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", str(HERE),
                        "-x", "c", "-", "-o", str(exe)], input=MOCK, text=True, check=True,
                       env=dict(os.environ, TMPDIR=str(folder)))
        rows = subprocess.check_output([str(exe)], text=True).splitlines()
        self.assertEqual(rows.pop(), "TBDS,CLOCK,n=256,ticks=256")
        self.assertEqual(len(rows), 22)
        for index, line in enumerate(rows):
            tag, name, *data = line.split(",")
            self.assertEqual((tag, name), ("TBDS", "COST"))
            row = {k: int(v) for k, v in (f.split("=") for f in data)}
            self.assertEqual(list(row), ("i r calls wall launch span issue poll dma "
                                         "dspan dpoll fold rsp_fold").split())
            self.assertEqual((row.pop("i"), row.pop("r")), (index // 11 + 1, index % 11))
            if index == 5:
                self.assertEqual(row, dict(calls=1, wall=36, launch=1, span=19, issue=3,
                                           poll=7, dma=1, dspan=4, dpoll=2, fold=12, rsp_fold=7))
            elif index == 21:
                self.assertEqual((row.pop("calls"), row.pop("wall")), (1, 100))
                self.assertFalse(any(row.values()))
            else:
                self.assertFalse(any(row.values()))


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
