"""Bit-exact dense-vs-sparse/threshold second-layer Neural Life apply."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define LIFE_APPLY_FAST 1
#include "life_neural_layout.h"
#include "life_apply_sparse2.h"
static uint32_t rng=0xa154c3e9u;
static uint32_t next(void){rng=rng*1664525u+1013904223u;return rng;}
static void dense(const int16_t *hb,float neural[LIFE_C]){
    float a[LIFE_C];
    for(int c=0;c<LIFE_C;c++)a[c]=life_b2[c];
    for(int h=0;h<LIFE_H;h++){
        int hi=(h/8)*16+(h%8),md=hi+8;
        int32_t acc=(int32_t)(((uint32_t)(uint16_t)hb[hi]<<16)|(uint16_t)hb[md]);
        float v=(float)acc*(LIFE_S1/128.f)+life_b1[h];
        if(!(v>0.f))continue;
        for(int c=0;c<LIFE_C;c++)a[c]+=v*life_w2_scaled[h][c];
    }
    for(int c=0;c<LIFE_C;c++)neural[c]=a[c]*.2f;
}
int main(void){
    int16_t hb[80];
    float reference[LIFE_C],candidate[LIFE_C];
    for(int iteration=0;iteration<50000;iteration++){
        for(int j=0;j<80;j++){
            uint16_t value=(uint16_t)(next()>>16);
            if(iteration==0)value=0;
            else if(iteration==1)value=UINT16_MAX;
            else if(iteration==2)value=0x8000u;
            else if(iteration==3)value=(j&1)?UINT16_MAX:0x8000u;
            hb[j]=(int16_t)value;
        }
        dense(hb,reference);
        life_apply_sparse2(hb,candidate);
        if(memcmp(reference,candidate,sizeof(reference))){
            fprintf(stderr,"FLOAT MISMATCH iteration=%d\n",iteration);
            for(int c=0;c<LIFE_C;c++)
                fprintf(stderr,"c=%d dense=%a sparse=%a\n",c,
                    (double)reference[c],(double)candidate[c]);
            return 1;
        }
    }
    puts("PASS 50,000 HI/MD cells; dense and sparse/threshold float bits equal");
    return 0;
}
"""


class ApplySparse2Tests(unittest.TestCase):
    def test_50000_cells_bit_exact(self):
        compiler = shutil.which("clang") or shutil.which("cc")
        if not compiler:
            self.skipTest("C compiler missing")
        with tempfile.TemporaryDirectory(prefix="life-apply-sparse2-") as td:
            src = Path(td) / "oracle.c"
            exe = Path(td) / "oracle"
            src.write_text(SOURCE)
            build = subprocess.run([
                compiler, "-std=c11", "-O2", "-fno-fast-math",
                "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize",
                "-Wall", "-Wextra", "-Werror", "-I", str(Path(__file__).parent),
                str(src), "-o", str(exe),
            ], capture_output=True, text=True, timeout=30)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("PASS 50,000", run.stdout)

FUSED_SOURCE = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#define LIFE_APPLY_FAST 1
#define LIFE_APPLY_FUSED_BLEND 1
#include "life_neural_layout.h"
static float bound(float x){return x<0.f?0.f:(x>1.25f?1.25f:x);}
#include "life_apply_sparse2.h"
static uint32_t rng=0x7b31d5e7u;
static uint32_t next(void){rng=rng*1664525u+1013904223u;return rng;}
static float rnd(void){
    uint32_t r=next();
    return ((float)(r>>8)/16777216.f)*2.5f-0.25f;
}
static void dense(const int16_t *hb,float neural[LIFE_C]){
    float a[LIFE_C];
    for(int c=0;c<LIFE_C;c++)a[c]=life_b2[c];
    for(int h=0;h<LIFE_H;h++){
        int hi=(h/8)*16+(h%8),md=hi+8;
        int32_t acc=(int32_t)(((uint32_t)(uint16_t)hb[hi]<<16)|(uint16_t)hb[md]);
        float v=(float)acc*(LIFE_S1/128.f)+life_b1[h];
        if(!(v>0.f))continue;
        for(int c=0;c<LIFE_C;c++)a[c]+=v*life_w2_scaled[h][c];
    }
    for(int c=0;c<LIFE_C;c++)neural[c]=a[c]*.2f;
}
int main(void){
    int16_t hb[80];
    float neural[LIFE_C];
    float s[LIFE_C],dst_ref[LIFE_C],dst_got[LIFE_C];
    for(int iteration=0;iteration<50000;iteration++){
        for(int j=0;j<80;j++){
            uint16_t value=(uint16_t)(next()>>16);
            if(iteration==0)value=0;
            else if(iteration==1)value=UINT16_MAX;
            else if(iteration==2)value=0x8000u;
            else if(iteration==3)value=(j&1)?UINT16_MAX:0x8000u;
            hb[j]=(int16_t)value;
        }
        for(int c=0;c<LIFE_C;c++){
            if(iteration<4){
                float sp[]={0.f,-0.f,1.25f,-1.f,1e30f,NAN};
                s[c]=sp[(iteration+c)%6];
                dst_ref[c]=sp[(iteration+c+2)%6];
            }else{
                s[c]=rnd();
                dst_ref[c]=rnd();
            }
            dst_got[c]=dst_ref[c];
        }
        float mix=(iteration<4)?0.02f:(((float)(next()>>8)/16777216.f));
        dense(hb,neural);
        float keep=1.f-mix;
        for(int c=0;c<LIFE_C;c++){
            float n_=neural[c];
            float m_=(n_!=0.f)?mix:0.f;
            dst_ref[c]=bound(s[c]+m_*n_+keep*dst_ref[c]);
        }
        life_apply_sparse2_blend(hb,s,dst_got,mix,keep);
        if(memcmp(dst_ref,dst_got,sizeof(dst_ref))){
            fprintf(stderr,"FUSED MISMATCH iteration=%d\n",iteration);
            for(int c=0;c<LIFE_C;c++)
                fprintf(stderr,"c=%d ref=%a got=%a\n",c,
                    (double)dst_ref[c],(double)dst_got[c]);
            return 1;
        }
    }
    puts("PASS 50,000 fused apply+blend cells; float bits equal");
    return 0;
}
"""


class ApplyFusedBlendTests(unittest.TestCase):
    def test_50000_fused_cells_bit_exact(self):
        compiler = shutil.which("clang") or shutil.which("cc")
        if not compiler:
            self.skipTest("C compiler missing")
        with tempfile.TemporaryDirectory(prefix="life-apply-fused-") as td:
            src = Path(td) / "oracle.c"
            exe = Path(td) / "oracle"
            src.write_text(FUSED_SOURCE)
            build = subprocess.run([
                compiler, "-std=c11", "-O2", "-fno-fast-math",
                "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize",
                "-Wall", "-Wextra", "-Werror", "-I", str(Path(__file__).parent),
                str(src), "-o", str(exe),
            ], capture_output=True, text=True, timeout=30)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("PASS 50,000 fused", run.stdout)


if __name__ == "__main__":
    unittest.main()
