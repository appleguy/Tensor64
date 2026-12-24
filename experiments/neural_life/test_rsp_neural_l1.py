"""Host check of the V31 HI/MD recombine against the int32 first-layer oracle,
emulating vmudh/vmadh 48-bit accumulation. RSP code itself is Ares-gated."""
import subprocess, tempfile, unittest
from pathlib import Path
SRC=r'''
#include <stdint.h>
#include <stdio.h>
#include "weights.h"
#include "rsp_neural_l1.h"
static ln_output_t out;
int main(void){
    uint32_t r=0x1234567u; long bad=0,n=0; int32_t maxabs=0;
    for(int t=0;t<2000;t++){
        int16_t in[LN_IN];
        for(int j=0;j<LN_IN;j++){r=r*1664525u+1013904223u;
            in[j]=(t&3)==0?(r&1?32767:-32768):(int16_t)(r>>16);}
        for(int h=0;h<LN_H;h++){
            int32_t ref=0; int64_t acc=0;
            for(int j=0;j<LN_IN;j++){ref+=(int32_t)in[j]*life_w1[j][h]; acc+=((int64_t)in[j]*life_w1[j][h])*65536;}
            int16_t hi=(int16_t)(acc>>32), md=(int16_t)(acc>>16);
            out.hm[h]=(int32_t)(((uint32_t)(uint16_t)hi<<16)|(uint16_t)md);
            int32_t got=ln_acc(&out,0,h);
            if(got!=ref)bad++; n++;
            if(ref<0?-ref>maxabs:ref>maxabs)maxabs=ref<0?-ref:ref;
        }
    }
    printf("%ld %ld %d\n",n,bad,maxabs); return bad!=0;
}'''
class T(unittest.TestCase):
    def test_recombine(self):
        d=Path(__file__).parent
        with tempfile.TemporaryDirectory() as t:
            s=Path(t)/"a.c"; s.write_text(SRC)
            subprocess.run(["cc","-O1","-I",str(d),"-o",str(Path(t)/"a"),str(s)],check=True)
            r=subprocess.run([str(Path(t)/"a")],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stdout)
if __name__=="__main__": unittest.main()
