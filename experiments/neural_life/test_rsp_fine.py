"""Numerically independent native-C RSP tile wire-contract oracle tests.

These compile the exact N64 tile packing/ref/scatter functions on host, and
compare against the existing independent 128x120 whole-field implementation
over 16 full generations. Actual RSP guest execution is separate.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "rsp_fine.h"
#define CHECK(x) do {if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);return 1;}}while(0)

static uint8_t phases[2][LIFE_FINE_CELLS],en_reference[LIFE_FINE_CELLS],
    en_tiles[LIFE_FINE_CELLS],phase_tiles[LIFE_FINE_CELLS],driver[1024];
static life_rsp_input_t packet;
static life_rsp_output_t result;

int main(void){
    uint32_t rng=0xafe4c51bu;
    for(int i=0;i<LIFE_FINE_CELLS;i++){
        rng=rng*1664525u+1013904223u;
        phases[0][i]=(uint8_t)(rng>>28);
        en_reference[i]=en_tiles[i]=(uint8_t)(rng>>17);
    }
    for(int i=0;i<1024;i++)driver[i]=(uint8_t)((i*19+47)&255);
    /* Include empty, high-nucleation and wrap-neighbor regimes. */
    int changed_total=0;
    for(uint32_t gen=0;gen<16;gen++){
        uint8_t *old=phases[gen&1],*next=phases[(gen+1)&1];
        life_fine_step_band(old,next,en_reference,driver,0,LIFE_FINE_H,gen);
        memset(phase_tiles,0xcc,sizeof(phase_tiles));
        for(int ty=0;ty<LIFE_FINE_H;ty+=LIFE_RSP_H)
          for(int tx=0;tx<LIFE_FINE_W;tx+=LIFE_RSP_W){
            life_rsp_pack_tile(&packet,old,en_tiles,driver,gen,tx,ty);
            CHECK(sizeof(packet)==1824 && sizeof(result)==1024);
            /* Halo borders must really wrap both world axes. */
            CHECK(packet.halo[0]==old[((ty+LIFE_FINE_H-1)%LIFE_FINE_H)*
                  LIFE_FINE_W+((tx+LIFE_FINE_W-1)%LIFE_FINE_W)]);
            life_rsp_ref_tile(&packet,&result);
            life_rsp_scatter_tile(&result,phase_tiles,en_tiles,tx,ty);
          }
        for(int i=0;i<LIFE_FINE_CELLS;i++){
            if(phase_tiles[i]!=next[i] || en_tiles[i]!=en_reference[i]){
                fprintf(stderr,"gen=%u cell=%d old=%u phase=%u/%u energy=%u/%u\n",
                    gen,i,old[i],phase_tiles[i],next[i],en_tiles[i],en_reference[i]);
                return 1;
            }
            changed_total+=(old[i]!=next[i]);
        }
    }
    CHECK(changed_total>5000);
    puts("PASS: 16 generations x 30 tiles, 245760 cells, exact phase/energy");
    return 0;
}
'''

class RSPFineWireTests(unittest.TestCase):
    def test_exact_16_generations_versus_existing_whole_world(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("No host C compiler available")
        with tempfile.TemporaryDirectory(prefix="tensor64-rsp-fine-") as td:
            src=Path(td)/"oracle.c";exe=Path(td)/"oracle"
            src.write_text(SOURCE)
            extra=(["-fno-vectorize","-fno-slp-vectorize"]
                   if "clang" in Path(cc).name else [])
            comp=subprocess.run(
                [cc,"-std=c11","-O2",*extra,"-Wall","-Wextra","-Werror","-pedantic",
                 "-fno-strict-aliasing","-g",
                 "-I",str(Path(__file__).parent),str(src),"-o",str(exe)],
                text=True,capture_output=True)
            self.assertEqual(comp.returncode,0,comp.stderr)
            run=subprocess.run([str(exe)],text=True,capture_output=True,timeout=25)
            self.assertEqual(run.returncode,0,run.stdout+"\n"+run.stderr)
            self.assertIn("245760 cells",run.stdout)

if __name__=="__main__":
    unittest.main()
