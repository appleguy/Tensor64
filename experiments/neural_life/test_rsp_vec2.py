"""Native C test of V20 8-lane tile packet for 128x120 and 256x240."""
from pathlib import Path
import subprocess, tempfile, shutil, unittest
SRC=r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "rsp_fine_vec2.h"
#define VERIFY(expr) do{if(!(expr)){fprintf(stderr,"ERROR %d: %s\n",__LINE__,#expr);return 1;}}while(0)
static uint8_t old[2][LIFE_FINE_CELLS],dst[2][LIFE_FINE_CELLS],
               ener1[LIFE_FINE_CELLS],ener2[LIFE_FINE_CELLS],driver[1024];
static lf2_input_t slow,fast;
static lf2_output_t calc;
int main(void){
#if LIFE_MIX_NUCLEATION
  int differing=0;
  for(uint32_t x=0;x<512;x++){
    uint32_t a=life_fine_nucleation_hash(x*747796405u+86u*2891336453u);
    uint32_t b=life_fine_nucleation_hash((x+1024u)*747796405u+86u*2891336453u);
    differing+=((a&1023u)<4u)!=((b&1023u)<4u);
  }
  VERIFY(differing>0);
#endif
  uint32_t rng=0x9182374f;
  for(int i=0;i<LIFE_FINE_CELLS;i++){
    rng=rng*1664525u+1013904223u;
    old[0][i]=(uint8_t)(rng>>28);
    ener1[i]=ener2[i]=(uint8_t)(rng>>17);
  }
  for(int i=0;i<1024;i++)driver[i]=(uint8_t)((i*61+23)&255);
  for(int gen=0;gen<4;gen++){
    const uint8_t *prev=old[gen&1];
    uint8_t *next=old[(gen+1)&1];
    memset(dst[(gen+1)&1],0xcd,LIFE_FINE_CELLS);
    for(int ty=0;ty<LIFE_FINE_H;ty+=8)
      for(int tx=0;tx<LIFE_FINE_W;tx+=64){
        lf2_pack(&slow,prev,ener1,driver,(uint32_t)gen,tx,ty);
        lf2_pack_fast(&fast,prev,ener2,driver,(uint32_t)gen,tx,ty);
        VERIFY(!memcmp(&slow,&fast,sizeof(slow)));
        lf2_oracle(&fast,&calc);
        lf2_scatter(&calc,dst[(gen+1)&1],ener2,tx,ty);
      }
    life_fine_step_band(prev,next,ener1,driver,0,LIFE_FINE_H,(uint32_t)gen);
    VERIFY(!memcmp(next,dst[(gen+1)&1],LIFE_FINE_CELLS));
    VERIFY(!memcmp(ener1,ener2,LIFE_FINE_CELLS));
  }
  printf("PASS full-width=%d height=%d, 4 whole generations, exact seed/DMA/meta/phase/energy\n",LIFE_FINE_W,LIFE_FINE_H);
  return 0;
}
"""
class V20NativeTests(unittest.TestCase):
    def test_all_three_world_sizes(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc: self.skipTest("No C compiler")
        with tempfile.TemporaryDirectory(prefix="lf20-") as td:
            for is_full,mix,fast_scatter,pack_v2,scatter_byte in (
                    (0,0,0,0,0),(1,0,0,0,0),(2,0,0,0,0),
                    (0,1,0,0,0),(1,1,0,0,0),(2,1,0,0,0),
                    (0,2,0,0,0),(2,2,0,0,0),
                    (0,0,1,0,0),(1,0,1,0,0),(2,0,1,0,0),
                    (0,1,1,0,0),(1,1,1,0,0),(2,1,1,0,0),
                    (0,2,1,0,0),(2,2,1,0,0),
                    # V32 pack v2 requires diagonal gate on, mix off.
                    (2,2,0,1,0),(2,2,1,1,0),
                    # Byte-store scatter path on all diag-gate sizes.
                    (0,2,0,0,1),(2,2,0,0,1),(2,2,1,0,1),
                    (2,2,1,1,1),(2,2,0,1,1)):  # mix 2 = diag gate on, no mix
                for pack_u4 in ((0,1) if pack_v2 else (0,)):
                    tag=f"{is_full}_{mix}_{int(fast_scatter)}_{pack_v2}_{scatter_byte}_{pack_u4}"
                    source=Path(td)/f"source{tag}.c";binary=Path(td)/f"binary{tag}"
                    source.write_text(SRC)
                    args=[cc,"-std=c11","-O2","-Wall","-Wextra","-Werror","-pedantic",
                          "-DLIFE_FINE_DOUBLE="+str(int(is_full==1)),
                          "-DLIFE_FINE_WIDE="+str(int(is_full==2)),
                          "-DLIFE_MIX_NUCLEATION="+str(mix&1),"-DLIFE_DIAG_GATE="+str(mix>>1),
                          "-DLIFE_VEC2_FAST_SCATTER="+str(fast_scatter),
                          "-DLIFE_VEC2_PACK_V2="+str(pack_v2),
                          "-DLIFE_VEC2_PACK_U4="+str(pack_u4),
                          "-DLIFE_VEC2_SCATTER_BYTE="+str(scatter_byte)]
                    if "clang" in Path(cc).name:args+=["-fno-vectorize","-fno-slp-vectorize"]
                    args+=["-I",str(Path(__file__).parent),str(source),"-o",str(binary)]
                    p=subprocess.run(args,capture_output=True,text=True,timeout=25)
                    self.assertEqual(p.returncode,0,p.stderr)
                    r=subprocess.run([str(binary)],capture_output=True,text=True,timeout=30)
                    self.assertEqual(r.returncode,0,r.stderr)
                    self.assertIn(f"PASS full-width={512 if is_full==2 else (256 if is_full==1 else 128)}",r.stdout)
if __name__=="__main__": unittest.main()
