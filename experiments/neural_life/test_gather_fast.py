"""Bit-exact host test for LIFE_GATHER_FAST against the reference gather loop.

The fast path iterates the arithmetic selected-cell sequence directly and
unrolls the 18 feature slots. Both implementations must produce identical
int16 packets for every selected cell, including neighbor wrap-around,
saturation and negative-zero/edge float inputs.
"""
from pathlib import Path
import shutil, subprocess, tempfile, unittest

SOURCE = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#define N 32
#define CELLS (N*N)
#define LIFE_IN 18
#define LN_INP 24
#define LN_CELLS 256
#define LIFE_NEURAL_STRIDE 4

typedef struct { float a[8]; } Cell;
typedef struct { int16_t in[LN_CELLS*LN_INP]; } ln_input_t;

static const float life_scale[18]={
    1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 20,20};

static unsigned index_of(int x,int y){
    return ((unsigned)y&31u)*N+((unsigned)x&31u);
}

static uint32_t rng=0x9e3779b9u;
static uint32_t next(void){rng=rng*1664525u+1013904223u;return rng;}
static float rnd(void){
    uint32_t mode=next()%16u;
    switch(mode){
        case 0: return 0.f;
        case 1: return -0.f;
        case 2: return 1e-30f;
        case 3: return 1.25f;
        case 4: return 1.2499999f;
        case 5: return 0.5f;
        default: return ((float)(next()>>8)/16777216.f)*1.25f;
    }
}

static void gather_ref(const Cell *src,ln_input_t *out,unsigned long life_steps,
                       float feed,float kill){
    int k=0;
    for(int y=0;y<N;y++)for(int x=0;x<N;x++){
        unsigned i=index_of(x,y);
        if(((i+life_steps)%LIFE_NEURAL_STRIDE)!=0)continue;
        const float *s=src[i].a;
        const float *up=src[index_of(x,y-1)].a,*down=src[index_of(x,y+1)].a;
        const float *left=src[index_of(x-1,y)].a,*right=src[index_of(x+1,y)].a;
        for(int j=0;j<LIFE_IN;j++){
            float f;
            if(j<8)f=s[j];
            else if(j<16)f=up[j-8]+down[j-8]+left[j-8]+right[j-8]-4.f*s[j-8];
            else f=(j==16)?feed:kill;
            float v=f*life_scale[j]*128.f;
            if(v>32767.f)v=32767.f;
            if(v< -32768.f)v=-32768.f;
            out->in[k*LN_INP+j]=(int16_t)v;
        }
        k++;
    }
    if(k!=LN_CELLS){fprintf(stderr,"ref selected %d cells\n",k);}
}

static inline int16_t ln_quant(float v){
    if(v>32767.f)v=32767.f;
    if(v< -32768.f)v=-32768.f;
    return (int16_t)v;
}

static void gather_fast(const Cell *src,ln_input_t *out,unsigned long life_steps,
                        float feed,float kill){
    const unsigned stride=(unsigned)LIFE_NEURAL_STRIDE;
    const unsigned first=(stride-(life_steps%stride))%stride;
    const int16_t qfeed=ln_quant(feed*life_scale[16]*128.f);
    const int16_t qkill=ln_quant(kill*life_scale[17]*128.f);
    int k=0;
    for(unsigned i=first;i<(unsigned)CELLS;i+=stride){
        const float *s=src[i].a;
        const unsigned row=i&~(unsigned)(N-1);
        const float *up=src[(i-(unsigned)N)&(unsigned)(CELLS-1)].a;
        const float *down=src[(i+(unsigned)N)&(unsigned)(CELLS-1)].a;
        const float *left=src[row|((i-1u)&(unsigned)(N-1))].a;
        const float *right=src[row|((i+1u)&(unsigned)(N-1))].a;
        int16_t *o=&out->in[k*LN_INP];
#define LN_Q_SELF(j) o[j]=(int16_t)(s[j]*life_scale[j]*128.f)
        LN_Q_SELF(0);LN_Q_SELF(1);LN_Q_SELF(2);LN_Q_SELF(3);
        LN_Q_SELF(4);LN_Q_SELF(5);LN_Q_SELF(6);LN_Q_SELF(7);
#undef LN_Q_SELF
#define LN_Q_LAP(j) do { \
        float f=up[j]+down[j]+left[j]+right[j]-4.f*s[j]; \
        o[8+(j)]=(int16_t)(f*life_scale[8+(j)]*128.f); \
    } while(0)
        LN_Q_LAP(0);LN_Q_LAP(1);LN_Q_LAP(2);LN_Q_LAP(3);
        LN_Q_LAP(4);LN_Q_LAP(5);LN_Q_LAP(6);LN_Q_LAP(7);
#undef LN_Q_LAP
        o[16]=qfeed;
        o[17]=qkill;
        k++;
    }
    if(k!=LN_CELLS){fprintf(stderr,"fast selected %d cells\n",k);}
}

int main(void){
    static Cell src[CELLS];
    static ln_input_t ref,fast;
    for(unsigned long step=0;step<200;step++){
        for(int i=0;i<CELLS;i++)for(int j=0;j<8;j++)src[i].a[j]=rnd();
        float feed=(step%5==0)?1e20f:((step%5==1)?-1e20f:rnd());
        float kill=(step%7==0)?0.f:((step%7==1)?32767.f/128.f:rnd());
        memset(&ref,0xa5,sizeof ref);
        memset(&fast,0xa5,sizeof fast);
        gather_ref(src,&ref,step,feed,kill);
        gather_fast(src,&fast,step,feed,kill);
        if(memcmp(&ref,&fast,sizeof ref)){
            fprintf(stderr,"GATHER MISMATCH step=%lu\n",step);
            for(int k=0;k<LN_CELLS*LN_INP;k++)
                if((uint16_t)ref.in[k]!=(uint16_t)fast.in[k])
                    fprintf(stderr,"in[%d] ref=%d fast=%d\n",k,ref.in[k],fast.in[k]);
            return 1;
        }
    }
    puts("PASS 200 gather frames (256 selected cells x 24 int16) bit-exact");
    return 0;
}
'''


class GatherFastTests(unittest.TestCase):
    def test_200_gather_frames_bit_exact(self):
        compiler = shutil.which("clang") or shutil.which("cc")
        if not compiler:
            self.skipTest("C compiler missing")
        with tempfile.TemporaryDirectory(prefix="life-gather-fast-") as td:
            src = Path(td) / "oracle.c"
            exe = Path(td) / "oracle"
            src.write_text(SOURCE)
            build = subprocess.run([
                compiler, "-std=c11", "-O2", "-fno-fast-math",
                "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize",
                "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe),
            ], capture_output=True, text=True, timeout=30)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("PASS 200 gather frames", run.stdout)


if __name__ == "__main__":
    unittest.main()
