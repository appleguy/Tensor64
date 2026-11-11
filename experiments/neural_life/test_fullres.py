"""256x240 intrinsic world parity and framebuffer guard test; no N64 needed."""
import shutil
import subprocess
import tempfile
from pathlib import Path
import unittest
SOURCE=r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "fine_world.h"
#include "life_controls.h"
#include "life_cursor.h"
#define CHECK(x) do { if(!(x)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#x); return 1;} } while(0)
static uint8_t old[LIFE_FINE_CELLS],full[LIFE_FINE_CELLS],bands[LIFE_FINE_CELLS];
static uint8_t e1[LIFE_FINE_CELLS],e2[LIFE_FINE_CELLS],driver[1024];
static uint8_t tex[LIFE_FINE_CELLS],badge[LIFE_FINE_CELLS];
static uint16_t palette[256],fb[256*240+32];
int main(void){
    CHECK(LIFE_FINE_W==256 && LIFE_FINE_H==240);
    CHECK(LIFE_CTL_W==256 && LIFE_CTL_H==240);
    uint32_t rng=0x10d1a1cfu;
    for(int i=0;i<LIFE_FINE_CELLS;i++){
        rng=rng*1664525u+1013904223u;
        old[i]=(uint8_t)(rng>>28);
        e1[i]=e2[i]=(uint8_t)(rng>>15);
        tex[i]=(uint8_t)(rng>>23);
    }
    for(int i=0;i<1024;i++)driver[i]=(uint8_t)(i*11);
    for(int i=0;i<256;i++)palette[i]=(uint16_t)((i<<8)|1u);
    life_fine_step_band(old,full,e1,driver,0,240,99);
    for(int y=0;y<240;y+=24)
        life_fine_step_band(old,bands,e2,driver,y,24,99);
    CHECK(!memcmp(full,bands,sizeof(full)));
    CHECK(!memcmp(e1,e2,sizeof(e1)));
    for(int i=0;i<256*240+32;i++)fb[i]=0x39c7u;
    badge[3*256+253]=2;
    for(int y=0;y<240;y+=24)
        life_fine_paint_band(fb,256,tex,256,palette,badge,y,24);
    CHECK(fb[3*256+253]==0xd6ffu);
    CHECK(fb[40*256+100]==palette[tex[40*256+100]]);
    for(int i=256*240;i<256*240+32;i++)CHECK(fb[i]==0x39c7u);
    life_controls_t c;life_controls_init(&c,1);
    CHECK(c.x==128 && c.y==120);
    c.x=255;c.y=239;c.radius=6;c.action=LIFE_CTL_PLANT;
    life_controls_brush(&c,old,bands,e1);
    CHECK(e1[0]==224 || e1[0]>224);
    life_controls_pulse_band(&c,bands,e1,216,24);
    puts("PASS 256x240 intrinsic state, 10 bands, pixel paint, stamp wrap, guards");
    return 0;
}
"""
class FullResolutionTests(unittest.TestCase):
    def test_fullres_native_c(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("C compiler unavailable")
        with tempfile.TemporaryDirectory(prefix="neural-life-256x240-") as td:
            src=Path(td)/"test.c";exe=Path(td)/"test";src.write_text(SOURCE)
            c=subprocess.run([cc,"-std=c11","-O2","-DLIFE_FINE_DOUBLE=1",
                "-Wall","-Wextra","-Werror","-pedantic",
                "-I",str(Path(__file__).parent),str(src),"-o",str(exe)],
                capture_output=True,text=True)
            self.assertEqual(c.returncode,0,c.stderr)
            x=subprocess.run([str(exe)],capture_output=True,text=True,timeout=5)
            self.assertEqual(x.returncode,0,x.stderr)
            self.assertIn("PASS 256x240",x.stdout)
if __name__=="__main__":
    unittest.main()
