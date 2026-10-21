"""Native-C deterministic contract for the 128x120 incremental Neural Life tissue."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "fine_world.h"
#define ASSERT(e) do { if(!(e)) {fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#e);return 1;} } while(0)
enum { W=LIFE_FINE_W,H=LIFE_FINE_H,C=LIFE_FINE_CELLS };
static uint8_t src[C+2],dst[C+2],halves[C+2],quarters[C+2];
static uint8_t energy_full[C+2],energy_halves[C+2],energy_quarters[C+2];
static uint8_t driver[1024];
static uint16_t fullfb[(W*2+6)*(H*2+2)];
static uint16_t half_fb[(W*2+6)*(H*2+2)];
static uint8_t badge[C],tex[C];
static uint16_t palette[256];
int main(void){
    uint32_t rng=0x834ac01du;
    for(int i=0;i<C;i++){rng=rng*1664525u+1013904223u;src[i+1]=(uint8_t)(rng>>28);}
    for(int i=0;i<1024;i++)driver[i]=(uint8_t)((i*37)&255);
    src[0]=0xa7;src[C+1]=0x9e;
    dst[0]=halves[0]=quarters[0]=0x38;
    dst[C+1]=halves[C+1]=quarters[C+1]=0x7d;
    energy_full[0]=energy_halves[0]=energy_quarters[0]=0x38;
    energy_full[C+1]=energy_halves[C+1]=energy_quarters[C+1]=0x7d;
    for(int i=1;i<=C;i++)energy_full[i]=energy_halves[i]=energy_quarters[i]=(uint8_t)(i*11);
    life_fine_step_band(src+1,dst+1,energy_full+1,driver,0,H,33);
    life_fine_step_band(src+1,halves+1,energy_halves+1,driver,0,H/2,33);
    life_fine_step_band(src+1,halves+1,energy_halves+1,driver,H/2,H/2,33);
    for(int y=0;y<H;y+=H/4)
        life_fine_step_band(src+1,quarters+1,energy_quarters+1,driver,y,H/4,33);
    ASSERT(!memcmp(dst,halves,sizeof(dst)));
    ASSERT(!memcmp(dst,quarters,sizeof(dst)));
    ASSERT(!memcmp(energy_full,energy_halves,sizeof(energy_full)));
    ASSERT(!memcmp(energy_full,energy_quarters,sizeof(energy_full)));
    ASSERT(src[0]==0xa7 && src[C+1]==0x9e && dst[0]==0x38 && dst[C+1]==0x7d);
    ASSERT(energy_full[0]==0x38 && energy_full[C+1]==0x7d);
    int changed=0,high=0;
    for(int i=1;i<=C;i++){changed+=(src[i]!=dst[i]);high+=(energy_full[i]>100);}
    ASSERT(changed>150 && high>300);

    enum { STRIDE=W*2+6,ROWS=H*2+2 };
    for(int i=0;i<C;i++){
        tex[i]=(uint8_t)(i*11);
        palette[i%256]=(uint16_t)((i*241u)|1u);
        badge[i]=0;
    }
    for(int i=0;i<STRIDE*ROWS;i++)fullfb[i]=half_fb[i]=0x3939u;
    badge[5*W+W-4]=1;badge[5*W+W-3]=2;
    life_fine_paint_band(fullfb,STRIDE,tex,W,palette,badge,0,H);
    life_fine_paint_band(half_fb,STRIDE,tex,W,palette,badge,0,H/2);
    /* Only first half modified when first half is painted. */
    for(int y=H;y<ROWS;y++)for(int x=0;x<STRIDE;x++)
        ASSERT(half_fb[y*STRIDE+x]==0x3939u);
    life_fine_paint_band(half_fb,STRIDE,tex,W,palette,badge,H/2,H/2);
    ASSERT(!memcmp(fullfb,half_fb,sizeof(fullfb)));
    ASSERT(fullfb[(5*2)*STRIDE+(W-4)*2]==0x0843u);
    ASSERT(fullfb[(5*2)*STRIDE+(W-3)*2]==0xd6ffu);
    ASSERT(fullfb[(5*2+1)*STRIDE+(W-3)*2+1]==0xd6ffu);
    for(int y=0;y<ROWS;y++)for(int x=W*2;x<STRIDE;x++)
        ASSERT(fullfb[y*STRIDE+x]==0x3939u);
    for(int x=0;x<STRIDE;x++)ASSERT(fullfb[(ROWS-1)*STRIDE+x]==0x3939u);
    printf("PASS: 2/4-band phase+afterglow == full update, changed=%d energetic=%d, paint+badge+guards\n",changed,high);
    return 0;
}
'''

class FineWorldTests(unittest.TestCase):
    def test_compiled_c_band_equivalence_and_guards(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if cc is None: self.skipTest("host C compiler missing")
        with tempfile.TemporaryDirectory(prefix="tensor64-fine-c-") as td:
            src=Path(td)/"check.c";exe=Path(td)/"check"
            src.write_text(SOURCE)
            cp=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror","-pedantic",
                    "-I",str(Path(__file__).parent),str(src),"-o",str(exe)],
                    capture_output=True,text=True)
            self.assertEqual(cp.returncode,0,cp.stderr)
            cp=subprocess.run([str(exe)],capture_output=True,text=True,timeout=6)
            self.assertEqual(cp.returncode,0,cp.stderr)
            self.assertIn("PASS: 2/4-band",cp.stdout)

if __name__=="__main__":
    unittest.main()
