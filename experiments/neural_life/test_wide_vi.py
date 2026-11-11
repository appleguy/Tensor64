"""Native 512x240 progressive fine-world framebuffer / controller guard tests."""
from pathlib import Path
import shutil,subprocess,tempfile,unittest
C=r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "fine_world.h"
#include "life_controls.h"
#include "life_cursor.h"
#define VERIFY(cond) do{if(!(cond)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#cond);return 1;}}while(0)
static uint8_t old[LIFE_FINE_CELLS],next[LIFE_FINE_CELLS],band[LIFE_FINE_CELLS],
               e0[LIFE_FINE_CELLS],e1[LIFE_FINE_CELLS],tex[LIFE_FINE_CELLS],
               badge[LIFE_FINE_CELLS],macro[1024];
static uint16_t fb[LIFE_FINE_CELLS+16],pal[256];
int main(void){
    VERIFY(LIFE_FINE_W==512 && LIFE_FINE_H==240);
    VERIFY(LIFE_CUR_SCREEN_W==512 && LIFE_CUR_SCREEN_H==240);
    VERIFY(LIFE_CUR_XS==1 && LIFE_CUR_YS==1);
    uint32_t rnd=0xdadb7001u;
    for(int i=0;i<LIFE_FINE_CELLS;i++){
        rnd=rnd*1664525u+1013904223u;
        old[i]=(uint8_t)(rnd>>28);
        e0[i]=e1[i]=(uint8_t)(rnd>>16);
        tex[i]=(uint8_t)(rnd>>24);
    }
    for(int i=0;i<1024;i++)macro[i]=(uint8_t)(i*19+43);
    for(int i=0;i<256;i++)pal[i]=(uint16_t)((i<<8)|1u);
    life_fine_step_band(old,next,e0,macro,0,LIFE_FINE_H,17u);
    for(int y=0;y<LIFE_FINE_H;y+=24)
        life_fine_step_band(old,band,e1,macro,y,24,17u);
    VERIFY(!memcmp(next,band,LIFE_FINE_CELLS));
    VERIFY(!memcmp(e0,e1,LIFE_FINE_CELLS));
    for(int i=0;i<LIFE_FINE_CELLS+16;i++)fb[i]=0x37bdu;
    badge[3*512+509]=2;
    for(int y=0;y<240;y+=24)
        life_fine_paint_band(fb,512,tex,512,pal,badge,y,24);
    VERIFY(fb[3*512+509]==0xd6ffu);
    VERIFY(fb[70*512+300]==pal[tex[70*512+300]]);
    for(int i=LIFE_FINE_CELLS;i<LIFE_FINE_CELLS+16;i++)VERIFY(fb[i]==0x37bdu);
    life_controls_t ctl;
    life_controls_init(&ctl,0);
    VERIFY(ctl.x==256 && ctl.y==120);
    ctl.x=511;ctl.y=239;ctl.radius=6;ctl.action=LIFE_CTL_PLANT;
    life_controls_brush(&ctl,old,band,e0);
    VERIFY(e0[0]>=224);
    life_cursor_restore(fb,512,tex,512,pal,badge,ctl.x,ctl.y,ctl.radius);
    life_cursor_draw(fb,512,&ctl);
    life_cursor_restore(fb,512,tex,512,pal,badge,ctl.x,ctl.y,ctl.radius);
    VERIFY(fb[239*512+511]==pal[tex[239*512+511]]);
    for(int i=LIFE_FINE_CELLS;i<LIFE_FINE_CELLS+16;i++)VERIFY(fb[i]==0x37bdu);
    puts("PASS 512x240 band/full equivalence, full VI paint, cursor, edge-wrap, guards");
}
"""
class WideModeTest(unittest.TestCase):
    def test_native_vi_512x240(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("No C compiler")
        with tempfile.TemporaryDirectory(prefix="n64-life-512x240-") as td:
            p=Path(td)/"wide.c";exe=Path(td)/"wide";p.write_text(C)
            args=[cc,"-std=c11","-O2","-DLIFE_FINE_WIDE=1",
                  "-Wall","-Wextra","-Werror","-pedantic",
                  "-I",str(Path(__file__).parent),str(p),"-o",str(exe)]
            r=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            x=subprocess.run([str(exe)],capture_output=True,text=True,timeout=15)
            self.assertEqual(x.returncode,0,x.stderr)
            self.assertIn("PASS 512x240",x.stdout)
if __name__=="__main__":unittest.main()
