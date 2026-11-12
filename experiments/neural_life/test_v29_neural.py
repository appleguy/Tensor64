"""Native float-bit exactness of alternative 18x40x8 Q8/INT8 inference."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE=r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "life_neural_layout.h"
static uint32_t rng=0xf8abe109u;
static uint32_t next(void){
    rng=rng*1664525u+1013904223u;
    return rng;
}
static void original(const int16_t input[LIFE_IN],float neural[LIFE_C]){
    float hidden[LIFE_H];
    for(int h=0;h<LIFE_H;h++){
        int32_t acc=0;
        for(int j=0;j<LIFE_IN;j++)
            acc+=(int32_t)input[j]*life_w1[j][h];
        float v=acc*(LIFE_S1/128.f)+life_b1[h];
        hidden[h]=v>0.f?v:0.f;
    }
    for(int c=0;c<LIFE_C;c++){
        float a=life_b2[c];
        for(int h=0;h<LIFE_H;h++)
            a+=hidden[h]*(float)life_w2[h][c]*LIFE_S2;
        neural[c]=a*.2f;
    }
}
/* Test that skipping hidden ReLU zeros preserves each channel's exact
 * h-ordered floating accumulation for all signed-int16 input extremes. */
static void sparse(const int16_t input[LIFE_IN],float neural[LIFE_C]){
    float a[LIFE_C];
    for(int c=0;c<LIFE_C;c++)a[c]=life_b2[c];
    for(int h=0;h<LIFE_H;h++){
        int32_t acc=0;
        for(int j=0;j<LIFE_IN;j++)acc+=(int32_t)input[j]*life_w1[j][h];
        float v=acc*(LIFE_S1/128.f)+life_b1[h];
        if(!(v>0.f))continue;
        for(int c=0;c<LIFE_C;c++)a[c]+=v*(float)life_w2[h][c]*LIFE_S2;
    }
    for(int c=0;c<LIFE_C;c++)neural[c]=a[c]*.2f;
}
int main(void){
    int16_t input[LIFE_IN];
    float baseline[LIFE_C],major[LIFE_C],group4[LIFE_C],sparse_result[LIFE_C];
    for(int iteration=0;iteration<50000;iteration++){
        for(int j=0;j<LIFE_IN;j++){
            int16_t n=(int16_t)(next()>>16);
            input[j]=iteration==0?0:
                     iteration==1?INT16_MAX:
                     iteration==2?INT16_MIN:n;
        }
        original(input,baseline);
        life_neural_weight_major(input,major);
        life_neural_group4(input,group4);
        sparse(input,sparse_result);
        if(memcmp(baseline,major,sizeof(baseline))!=0 ||
           memcmp(baseline,group4,sizeof(baseline))!=0 ||
           memcmp(baseline,sparse_result,sizeof(baseline))!=0){
            fprintf(stderr,"FLOAT MISMATCH iteration=%d\n",iteration);
            for(int c=0;c<LIFE_C;c++)
                fprintf(stderr,"c=%d b=%a major=%a group=%a sparse=%a\n",
                   c,(double)baseline[c],(double)major[c],(double)group4[c],
                   (double)sparse_result[c]);
            return 1;
        }
    }
    puts("PASS 50,000 Q8 inputs; 400,000 each baseline/weight-major/group4/sparse output bits equal");
    return 0;
}
"""

class NeuralLayoutTests(unittest.TestCase):
    def test_50000_inputs_exact_8_float_outputs(self):
        compiler=shutil.which("clang") or shutil.which("cc")
        if not compiler:self.skipTest("C compiler missing")
        with tempfile.TemporaryDirectory(prefix="life-v29-layout-") as td:
            src=Path(td)/"oracle.c"
            exe=Path(td)/"oracle"
            src.write_text(SOURCE)
            build=subprocess.run([compiler,"-std=c11","-O2","-ffp-contract=off",
                "-fno-vectorize","-fno-slp-vectorize","-Wall",
                "-Wextra","-Werror","-pedantic",
                "-I",str(Path(__file__).parent),str(src),"-o",str(exe)],
                capture_output=True,text=True,timeout=20)
            self.assertEqual(build.returncode,0,build.stderr)
            run=subprocess.run([str(exe)],capture_output=True,text=True,timeout=30)
            self.assertEqual(run.returncode,0,run.stderr)
            self.assertIn("PASS 50,000",run.stdout)
if __name__=="__main__":unittest.main()
