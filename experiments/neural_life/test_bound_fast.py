"""Bit-exact host test for LIFE_BOUND_FAST vs the branchy float bound."""
from pathlib import Path
import shutil, subprocess, tempfile, unittest
SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static inline float bound_ref(float x){return x<0.f?0.f:(x>1.25f?1.25f:x);}
static inline float bound_fast(float x){
    uint32_t b; memcpy(&b,&x,sizeof b);
    uint32_t mag=b&0x7fffffffu;
    uint32_t is_nan=(uint32_t)(mag>0x7f800000u);
    uint32_t is_neg=b>>31;
    uint32_t neg_clamp=is_neg&(uint32_t)(mag!=0u)&(is_nan^1u);
    uint32_t pos_clamp=(is_neg^1u)&(uint32_t)(b>0x3fa00000u)&(is_nan^1u);
    uint32_t negmask=0u-neg_clamp;
    uint32_t posmask=0u-pos_clamp;
    uint32_t out=(b&~(negmask|posmask))|(posmask&0x3fa00000u);
    float r; memcpy(&r,&out,sizeof r); return r;
}
static uint32_t bits(float f){uint32_t b;memcpy(&b,&f,4);return b;}
int main(void){
    uint32_t specials[]={0u,0x80000000u,0x3f800000u,0xbf800000u,0x3fa00000u,
        0x3fa00001u,0xbfa00000u,0x7f800000u,0xff800000u,0x7fc00000u,0xffc00000u,
        0x7f800001u,0xff800001u,0x7fffffffu,0xffffffffu,0x00000001u,0x80000001u,
        0x00800000u,0x80800000u,0x3f9fffffu,0x3fa00000u};
    for(unsigned i=0;i<sizeof specials/sizeof specials[0];i++){
        float x; memcpy(&x,&specials[i],4);
        float a=bound_ref(x),b=bound_fast(x);
        if(bits(a)!=bits(b)){fprintf(stderr,"special mismatch %08x: %08x %08x\n",specials[i],bits(a),bits(b));return 1;}
    }
    uint32_t s=0x12345678u;
    for(uint64_t k=0;k<20000000u;k++){
        s=s*1664525u+1013904223u;
        uint32_t b=s;
        if((k&3)==0u)b=(b&0x807fffffu)|(((b>>3)&0xffu)<<23);
        float x; memcpy(&x,&b,4);
        float a=bound_ref(x),c=bound_fast(x);
        if(bits(a)!=bits(c)){fprintf(stderr,"mismatch %08x: %08x %08x\n",b,bits(a),bits(c));return 1;}
    }
    puts("PASS 20M + special bit-exact");
    return 0;
}
'''
class BoundFastTests(unittest.TestCase):
    def test_exact_bits(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc: self.skipTest("compiler missing")
        with tempfile.TemporaryDirectory() as d:
            c=Path(d)/"t.c"; e=Path(d)/"t"; c.write_text(SRC)
            r=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror","-pedantic",str(c),"-o",str(e)],capture_output=True,text=True,timeout=30)
            self.assertEqual(r.returncode,0,r.stderr)
            p=subprocess.run([str(e)],capture_output=True,text=True,timeout=30)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("PASS 20M",p.stdout)
if __name__=="__main__": unittest.main()
