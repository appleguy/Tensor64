"""Compiled-C tests for the fixed-color controller reticle and pixel restoration."""
import subprocess
import tempfile
from pathlib import Path
import shutil
import unittest
SOURCE=r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "life_cursor.h"
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#x);return 1;}}while(0)
static uint16_t screen[256*240+16],palette[256];
static uint8_t texture[128*120],badge[128*120];
int main(void){
    for(int i=0;i<256;i++)palette[i]=(uint16_t)(((i*257u)&0xfffeu)|1u);
    for(int i=0;i<128*120;i++)texture[i]=(uint8_t)(i*7);
    for(int i=0;i<256*240+16;i++)screen[i]=0x3975;
    for(int i=0;i<16;i++)screen[256*240+i]=0xa5a5;
    life_controls_t s;life_controls_init(&s,1);
    s.x=0;s.y=0;s.radius=6;
    life_cursor_restore(screen,256,texture,128,palette,badge,s.x,s.y,s.radius);
    life_cursor_draw(screen,256,&s);
    CHECK(screen[0]!=0x3975);
    CHECK(screen[(60*2)*256+64*2]==0x3975);
    for(int i=0;i<16;i++)CHECK(screen[256*240+i]==0xa5a5);
    /* Restore must precisely invert the cursor in the same texel box. */
    life_cursor_restore(screen,256,texture,128,palette,badge,s.x,s.y,s.radius);
    for(int y=0;y<12;y++)for(int x=0;x<12;x++)
        CHECK(screen[y*256+x]==palette[texture[(y>>1)*128+(x>>1)]]);
    /* Permanent version cells must remain permanent through restoration. */
    badge[3*128+126]=2;
    s.x=127;s.y=3;s.radius=6;
    life_cursor_restore(screen,256,texture,128,palette,badge,s.x,s.y,s.radius);
    life_cursor_draw(screen,256,&s);
    life_cursor_restore(screen,256,texture,128,palette,badge,s.x,s.y,s.radius);
    CHECK(screen[(3*2)*256+(126*2)]==0xd6ffu);
    s.paused=true;s.x=64;s.y=60;
    life_cursor_draw(screen,256,&s);
    CHECK(screen[(s.y*2+1)*256+(s.x*2+1)]==0xf83fu);
    for(int i=0;i<16;i++)CHECK(screen[256*240+i]==0xa5a5);
    puts("PASS reticle restore/draw, edge clipping, version cells, pause color, guards");
}
"""
class ReticleTests(unittest.TestCase):
    def test_compiled_c_reticle(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("no compiler")
        with tempfile.TemporaryDirectory(prefix="life-cursor-") as td:
            src=Path(td)/"test.c";exe=Path(td)/"test";src.write_text(SOURCE)
            c=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
                               "-pedantic","-I",str(Path(__file__).parent),
                               str(src),"-o",str(exe)],capture_output=True,text=True)
            self.assertEqual(c.returncode,0,c.stderr)
            p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=3)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("PASS reticle",p.stdout)
if __name__=="__main__":
    unittest.main()
