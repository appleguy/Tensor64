"""Native C bounds, interlaced VI row mapping, badge and cursor tests."""
import shutil, subprocess, tempfile, unittest
from pathlib import Path
SRC=r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "fine_world.h"
#include "life_controls.h"
#include "life_cursor.h"
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#x);return 1;}}while(0)
#define W 512
#define H 480
static uint16_t frame[W*H+32],fast[W*H+32],colors[256];
static uint8_t tex[LIFE_FINE_CELLS],badge[LIFE_FINE_CELLS];
int main(void){
 CHECK(LIFE_FINE_W==512 && LIFE_FINE_H==240);
 CHECK(LIFE_CUR_SCREEN_W==W && LIFE_CUR_SCREEN_H==H);
 CHECK(LIFE_CUR_XS==1 && LIFE_CUR_YS==2);
 for(int i=0;i<LIFE_FINE_CELLS;i++)tex[i]=(uint8_t)(i*17u);
 for(int i=0;i<256;i++)colors[i]=(uint16_t)((i<<8)|1);
 for(int i=0;i<W*H+32;i++)frame[i]=fast[i]=0x33bd;
 badge[3*W+509]=2;
 badge[4*W+508]=1;
 for(int y=0;y<240;y+=24)
    life_fine_paint_band(frame,W,tex,W,colors,badge,y,24);
 /* The V31 label is confined to fine rows 2..15, so later bands use
  * NULL rather than reloading 512 zero badge bytes per row. */
 for(int y=16;y<240;y++)for(int x=0;x<W;x++)CHECK(badge[y*W+x]==0);
 for(int y=0;y<240;y+=24)
    life_fine_paint_band(fast,W,tex,W,colors,(y<16)?badge:NULL,y,24);
 CHECK(memcmp(frame,fast,sizeof(frame))==0);
 CHECK(frame[(3*2)*W+509]==0xd6ff);
 CHECK(frame[(3*2+1)*W+509]==0xd6ff);
 for(int y=0;y<240;y++)for(int x=0;x<W;x++){
    int b=badge[y*W+x];
    uint16_t expected=b?(uint16_t)(b==2?0xd6ff:0x0843):
             colors[tex[y*W+x]];
    CHECK(frame[(2*y)*W+x]==expected);
    CHECK(frame[(2*y+1)*W+x]==expected);
 }
 for(int i=W*H;i<W*H+32;i++)CHECK(frame[i]==0x33bd);
 life_controls_t ctl; life_controls_init(&ctl,1);
 ctl.x=511;ctl.y=239;ctl.radius=6;
 life_cursor_draw(frame,W,&ctl);
 life_cursor_restore(frame,W,tex,W,colors,badge,ctl.x,ctl.y,ctl.radius);
 for(int i=W*H;i<W*H+32;i++)CHECK(frame[i]==0x33bd);
 CHECK(frame[479*W+511]==colors[tex[239*W+511]]);
 puts("PASS 512x480i two fields, cell mapping, label, cursor, canary");
 return 0;
}
"""
class InterlacedTests(unittest.TestCase):
 def test_interlaced_512x480(self):
  cc=shutil.which("clang") or shutil.which("cc")
  if not cc:self.skipTest("No compiler")
  with tempfile.TemporaryDirectory(prefix="n64-life-480i-") as td:
   src=Path(td)/"test.c"; exe=Path(td)/"test";src.write_text(SRC)
   for fast in (0,1):
    proc=subprocess.run([cc,"-std=c11","-O2","-DLIFE_FINE_WIDE=1",
      "-DLIFE_VIDEO_480I=1",f"-DLIFE_PAINT_UNBADGED_FAST={fast}",
      "-Wall","-Wextra","-Werror","-pedantic",
      "-I",str(Path(__file__).parent),str(src),"-o",str(exe)],capture_output=True,text=True)
    self.assertEqual(proc.returncode,0,proc.stderr)
    result=subprocess.run([str(exe)],capture_output=True,text=True,timeout=15)
    self.assertEqual(result.returncode,0,result.stderr)
    self.assertIn("PASS 512x480i",result.stdout)
if __name__=="__main__":unittest.main()
