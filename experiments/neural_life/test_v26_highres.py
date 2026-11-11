"""Native C validation of 512x240 biology, 256x240 output and seeded colonies."""
from pathlib import Path
import shutil,subprocess,tempfile,unittest
SOURCE=r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fine_world.h"
#include "life_cursor.h"
#include "life_seeding.h"
#define W 512
#define H 240
#define SW 256
#define FAIL_IF(cond) do{if(cond){fprintf(stderr,"FAIL at %d: %s\n",__LINE__,#cond);return 1;}}while(0)
static uint8_t texture[W*H],badge[W*H],phase0[W*H],phase1[W*H],energy[W*H];
static uint16_t framebuffer[SW*H+64],control[SW*H],colors[256];
int main(void){
 for(unsigned n=0;n<65536;n++){
   unsigned r=life_seed_isqrt(n);
   FAIL_IF(r*r>n || (r+1)*(r+1)<=n);
 }
 FAIL_IF(LIFE_FINE_W!=W || LIFE_FINE_H!=H || LIFE_CUR_SCREEN_W!=SW);
 FAIL_IF(LIFE_CTL_W!=W || LIFE_CUR_XS!=1 || LIFE_CUR_YS!=1);
 for(int i=0;i<256;i++)
   colors[i]=(uint16_t)((((i*13)&31)<<11)|(((i*9)&31)<<6)|(((i*7)&31)<<1)|1);
 for(int i=0;i<W*H;i++)texture[i]=(uint8_t)((i*37+i/7)&255);
 /* One consistent color from two intrinsic color inputs per displayed pixel. */
 badge[3*W+500]=2;badge[7*W+50]=1;
 for(int i=0;i<SW*H+64;i++)framebuffer[i]=0xfefd;
 for(int band=0;band<10;band++)
   life_fine_paint_band(framebuffer,SW,texture,W,colors,badge,band*24,24);
 for(int y=0;y<H;y++)for(int x=0;x<SW;x++){
   uint16_t expected=life_downsample_pixel(texture+y*W,badge+y*W,
                                            colors,0,x,W);
   if(framebuffer[y*SW+x]!=expected){
    fprintf(stderr,"PIXEL %d %d got=%04x expected=%04x\n",
       x,y,framebuffer[y*SW+x],expected);return 1;
   }
 }
 for(int i=SW*H;i<SW*H+64;i++)FAIL_IF(framebuffer[i]!=0xfefd);
 memcpy(control,framebuffer,sizeof(control));
 life_controls_t ctl;life_controls_init(&ctl,0);
 ctl.x=500;ctl.y=3;ctl.radius=4;
 life_cursor_draw(framebuffer,SW,&ctl);
 life_cursor_restore(framebuffer,SW,texture,W,colors,badge,
                     ctl.x,ctl.y,ctl.radius);
 FAIL_IF(memcmp(control,framebuffer,sizeof(control))!=0);
 for(int i=SW*H;i<SW*H+64;i++)FAIL_IF(framebuffer[i]!=0xfefd);
 for(int mode=0;mode<3;mode++)for(int prof=1;prof<=2;prof++){
   life_seed_colonies(phase0,phase1,energy,W,H,mode,prof);
   FAIL_IF(memcmp(phase0,phase1,sizeof(phase0))!=0);
   unsigned occupied=0,quiet=0;
   for(int i=0;i<W*H;i++){
     if(energy[i]>0)occupied++;
     else quiet++;
     FAIL_IF(phase0[i]>15);
   }
   FAIL_IF(occupied<1200 || occupied>55000 || quiet<50000);
 }
 puts("PASS 512x240 independent cells /256x240 progressive two-tap, cursor exact restore, glyph, guarded fb, 6 morphology seeds");
 return 0;
}
"""
class V26Test(unittest.TestCase):
 def test_v26_native(self):
  cc=shutil.which("clang") or shutil.which("cc")
  if not cc:self.skipTest("C compiler missing")
  with tempfile.TemporaryDirectory(prefix="life-v26-") as td:
   p=Path(td)/"main.c";exe=Path(td)/"test";p.write_text(SOURCE)
   args=[cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
         "-DLIFE_FINE_WIDE=1","-DLIFE_VIDEO_DOWNSAMPLE=1",
         "-DLIFE_VIDEO_480I=0","-I",str(Path(__file__).parent),
         str(p),"-o",str(exe)]
   build=subprocess.run(args,capture_output=True,text=True,timeout=20)
   self.assertEqual(build.returncode,0,build.stderr)
   run=subprocess.run([str(exe)],capture_output=True,text=True,timeout=15)
   self.assertEqual(run.returncode,0,run.stderr)
   self.assertIn("PASS 512x240",run.stdout)
if __name__=="__main__":unittest.main()
