"""Native exactness test: speculative N+1 fine-band queue versus serial N64 ordering."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "rsp_fine_vec2.h"
#define BANDS 10
#define ROWS (LIFE_FINE_H/BANDS)
#define COLS (LIFE_FINE_W/LF2_W)
#define TILES (COLS*(ROWS/LF2_H))
#define ASSERT(x) do { if(!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);return 1; } }while(0)
static uint8_t serial[2][LIFE_FINE_CELLS],pipelined[2][LIFE_FINE_CELLS];
static uint8_t energy_a[LIFE_FINE_CELLS],energy_b[LIFE_FINE_CELLS];
static uint8_t driver[1024],snap[1024];
static lf2_input_t packets[TILES];
static lf2_output_t results[TILES],one;
static unsigned used,discarded,queued,boundaries;
static int pending,stale,pending_band;
static uint32_t pending_gen;
static int current;
static uint32_t generation;
static void reset_planes(unsigned seed){
    uint32_t r=seed;
    for(int i=0;i<LIFE_FINE_CELLS;i++){
        r=r*1664525u+1013904223u;
        serial[0][i]=(uint8_t)(r>>28);
        serial[1][i]=serial[0][i];
        energy_a[i]=(uint8_t)(r>>18);
    }
    memcpy(pipelined,serial,sizeof serial);
    memcpy(energy_b,energy_a,sizeof energy_a);
    current=0;
    generation=0;
    stale=1;
}
static void stroke(unsigned tick){
    int y=(tick*43u)%LIFE_FINE_H,x=(tick*29u)%LIFE_FINE_W;
    for(int d=0;d<8;d++){
        int i=y*LIFE_FINE_W+((x+d)%LIFE_FINE_W);
        for(int k=0;k<2;k++){
            serial[k][i]=pipelined[k][i]=(uint8_t)((tick+d)&15);
        }
        energy_a[i]=energy_b[i]=(uint8_t)((tick*3u+d)&255);
    }
    stale=1;
}
static void apply_tile(lf2_output_t *o,uint8_t *dest,uint8_t *energy,int first,int t){
    lf2_scatter(o,dest,energy,(t%COLS)*LF2_W,first+(t/COLS)*LF2_H);
}
static void serial_rerun(int first){
    for(int i=0;i<TILES;i++){
        int x=(i%COLS)*LF2_W,y=first+(i/COLS)*LF2_H;
        lf2_pack(&packets[i],pipelined[current],energy_b,snap,generation,x,y);
        lf2_oracle(&packets[i],&one);
        apply_tile(&one,pipelined[current^1],energy_b,first,i);
    }
}
int main(void){
    ASSERT(ROWS%LF2_H==0);
    for(int k=0;k<1024;k++)driver[k]=(uint8_t)((k*61+17)&255);
    reset_planes(0x931a4f12u);
    int active=0;
    for(unsigned frame=1;frame<=110;frame++){
        if(frame==39){reset_planes(0x7138be02u);active=0;}
        if(frame%13==0)stroke(frame); /* edits both phase planes while pending */
        if(frame==22 || frame==23)continue; /* paused, pending retained/staled */
        active++;
        int band=(active-1)%BANDS,first=band*ROWS;
        if(frame%3==0){ /* macro driver changes, but snapshot freezes per generation */
            for(int i=0;i<1024;i++)driver[i]=(uint8_t)(driver[i]+(i&3)+1);
        }
        if(band==0)memcpy(snap,driver,sizeof snap);
        life_fine_step_band(serial[current],serial[current^1],energy_a,
                            snap,first,ROWS,generation);
        int can_use=pending && !stale && pending_band==band && pending_gen==generation;
        if(can_use){
            for(int i=0;i<TILES;i++)
                apply_tile(&results[i],pipelined[current^1],energy_b,first,i);
            used++;
        }else{
            if(pending)discarded++;
            serial_rerun(first);
        }
        pending=0;stale=0;
        /* Apply same post-RSP impulse to this band, AFTER the future input
         * was chosen from the old immutable phase plane. */
        if(frame%17==0){
            int i=(first+ROWS/2)*LIFE_FINE_W+(frame%LIFE_FINE_W);
            serial[current^1][i]++;
            pipelined[current^1][i]++;
            energy_a[i]=energy_b[i]=192;
        }
        if(band!=BANDS-1){
            int next=band+1,next_first=next*ROWS;
            for(int i=0;i<TILES;i++){
                int x=(i%COLS)*LF2_W,y=next_first+(i/COLS)*LF2_H;
                lf2_pack(&packets[i],pipelined[current],energy_b,snap,generation,x,y);
                lf2_oracle(&packets[i],&results[i]);
            }
            pending=1;pending_gen=generation;pending_band=next;queued++;
        }else{
            ASSERT(!pending);
            current^=1;
            generation++;
            boundaries++;
        }
        ASSERT(!memcmp(serial,pipelined,sizeof serial));
        ASSERT(!memcmp(energy_a,energy_b,sizeof energy_a));
    }
    ASSERT(used>50);
    ASSERT(discarded>=4);
    ASSERT(boundaries>=8);
    printf("PASS width=%d frames=110 queued=%u used=%u discarded=%u boundaries=%u; bit-exact planes/energy\n",
           LIFE_FINE_W,queued,used,discarded,boundaries);
    return 0;
}
'''

class FinePrefetchTests(unittest.TestCase):
    def test_wide_and_double(self):
        cc = shutil.which("clang") or shutil.which("cc")
        self.assertTrue(cc)
        with tempfile.TemporaryDirectory(prefix="lf-prefetch-") as td:
            source = Path(td) / "prefetch.c"
            source.write_text(SRC)
            for wide in (0, 1):
                exe = Path(td) / f"prefetch{wide}"
                args = [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        f"-DLIFE_FINE_WIDE={wide}", f"-DLIFE_FINE_DOUBLE={1-wide}",
                        "-DLIFE_DIAG_GATE=1", "-I", str(Path(__file__).parent),
                        str(source), "-o", str(exe)]
                built = subprocess.run(args, capture_output=True, text=True, timeout=30)
                self.assertEqual(built.returncode, 0, built.stderr)
                run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=40)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn(f"PASS width={512 if wide else 256}", run.stdout)
                print(run.stdout.strip())

if __name__ == "__main__":
    unittest.main()
