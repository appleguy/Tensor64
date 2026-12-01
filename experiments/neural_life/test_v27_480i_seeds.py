"""Native C combined 512x240 seeded cells, actual 512x480 interlaced painter."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE=r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "fine_world.h"
#include "life_cursor.h"
#include "life_seeding.h"
#define W 512
#define H 240
#define SW 512
#define SH 480
#define FAIL_IF(cond) do{if(cond){fprintf(stderr,"FAIL at %d: %s\n",__LINE__,#cond);return 1;}}while(0)
static uint8_t texture[W*H],badge[W*H],phase[2][W*H],energy[W*H];
static uint16_t fb[SW*SH+64],baseline[SW*SH],palette[256];
int main(void){
 FAIL_IF(LIFE_FINE_W!=W || LIFE_FINE_H!=H);
 FAIL_IF(LIFE_CUR_SCREEN_W!=SW || LIFE_CUR_SCREEN_H!=SH);
 FAIL_IF(LIFE_CUR_XS!=1 || LIFE_CUR_YS!=2);
 for(int k=0;k<256;k++)palette[k]=(uint16_t)((((k*9)&31)<<11)|(((k*7)&31)<<6)|(((k*11)&31)<<1)|1);
 for(int i=0;i<W*H;i++)texture[i]=(uint8_t)((i*73+i/9)&255);
 badge[3*W+509]=2;
 for(int p=0;p<3;p++)for(int biome=0;biome<3;biome++){
    if(p>0)life_seed_colonies(phase[0],phase[1],energy,W,H,biome,p);
    for(int i=0;i<SW*SH+64;i++)fb[i]=0xfefd;
    for(int y=0;y<H;y+=24)life_fine_paint_band(fb,SW,texture,W,palette,badge,y,24);
    for(int y=0;y<H;y++)for(int x=0;x<SW;x++){
        uint16_t expected=badge[y*W+x]?
           (badge[y*W+x]==2?0xd6ff:0x0843):palette[texture[y*W+x]];
        FAIL_IF(fb[(2*y)*SW+x]!=expected);
        FAIL_IF(fb[(2*y+1)*SW+x]!=expected);
    }
    for(int i=SW*SH;i<SW*SH+64;i++)FAIL_IF(fb[i]!=0xfefd);
    memcpy(baseline,fb,sizeof(baseline));
    life_controls_t ctl;
    life_controls_init(&ctl,0);
    ctl.x=511;ctl.y=239;ctl.radius=8;
    life_cursor_draw(fb,SW,&ctl);
    life_cursor_restore(fb,SW,texture,W,palette,badge,ctl.x,ctl.y,ctl.radius);
    FAIL_IF(memcmp(baseline,fb,sizeof(baseline))!=0);
    if(p>0) {
        FAIL_IF(memcmp(phase[0],phase[1],W*H)!=0);
        unsigned occupied=0;
        for(int i=0;i<W*H;i++)occupied+=energy[i]>0;
        FAIL_IF(occupied<1200 || occupied>55000);
    }
 }
 puts("PASS V27 real 512x480i double-field pixel mapping, seeded colonies, cursor, guards");
}
"""

class InterlaceSeeds(unittest.TestCase):
    def test_interlace_and_seed_variants(self):
        compiler = shutil.which("clang") or shutil.which("cc")
        if not compiler:
            self.skipTest("native C compiler missing")
        with tempfile.TemporaryDirectory(prefix="life-v27-480i-") as directory:
            src = Path(directory)/"main.c"
            exe = Path(directory)/"test"
            src.write_text(SOURCE)
            build = subprocess.run([
                compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-DLIFE_FINE_WIDE=1", "-DLIFE_VIDEO_DOWNSAMPLE=0",
                "-DLIFE_VIDEO_480I=1",
                "-I", str(Path(__file__).parent), str(src), "-o", str(exe),
            ], capture_output=True, text=True, timeout=20)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True,
                                 text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("PASS V27", run.stdout)


if __name__ == "__main__":
    unittest.main()
