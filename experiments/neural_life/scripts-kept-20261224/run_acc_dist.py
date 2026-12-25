#!/usr/bin/env python3
"""Host macro simulation to measure realistic W1 hidden-accumulator HI/MD distribution."""
from pathlib import Path
import subprocess, tempfile, sys

NL = Path('/Volumes/sNVM/workspaces/Tensor64/repo/experiments/neural_life')
text = (NL / 'main.c').read_text()
start = text.index('static __attribute__((noinline)) void life_teacher_image_v2(')
end = text.index('\n#endif\n#endif\nstatic void sim_step', start)
teacher = text[start:end]

HARNESS = r'''
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#define N 32
#define CELLS (N*N)
#define LIFE_APPLY_FAST 1
#define LIFE_APPLY_SPARSE2 1
#define LIFE_APPLY_FUSED_BLEND 1
#define LIFE_NEURAL_STRIDE 4
#define LN_CELLS 256
#define LN_INP 24
#include "weights.h"
#include "life_neural_layout.h"
static inline float bound(float x){return x<0.f?0.f:(x>1.25f?1.25f:x);}
#include "life_apply_thresh.h"
#include "life_apply_sparse2.h"
typedef struct { float a[8]; } Cell;
static Cell state_storage[2*CELLS+128] __attribute__((aligned(16)));
#define STATE_PLANE(n) (state_storage + (size_t)(n)*(CELLS+128))
static int current;
static uint32_t rng=0x41C6CE57u;
static const float feed[3]={.0545f,.0367f,.024f};
static const float kill[3]={.062f,.0649f,.0545f};
static unsigned index_of(int x,int y){return ((unsigned)y&31u)*N+((unsigned)x&31u);}
static uint32_t next_rand(void){rng=rng*1664525u+1013904223u;return rng;}
static void seed_blob(int cx,int cy,int radius){
    Cell *s=STATE_PLANE(current);
    for(int y=0;y<N;y++) for(int x=0;x<N;x++){
        int dx=x-cx,dy=y-cy;
        if(dx*dx+dy*dy<radius*radius){
            Cell *c=&s[index_of(x,y)];
            c->a[0]=.38f;
            c->a[1]=.25f + ((next_rand()>>24)&31)*.001f;
        }
    }
}
static void reset_world(void){
    /* Match release reset_world RNG consumption order: microdomains (512*240),
       particles (768*2), then seed blobs. */
    for(int i=0;i<512*240;i++) (void)(next_rand()>>28);
    for(int k=0;k<768;k++){ (void)(next_rand()&8191); (void)(next_rand()&8191); }
    for(int i=0;i<CELLS;i++){
        for(int j=0;j<8;j++) STATE_PLANE(0)[i].a[j]=0.f;
        STATE_PLANE(0)[i].a[0]=1.f;
        STATE_PLANE(0)[i].a[4]=1.f;
        STATE_PLANE(0)[i].a[5]=.5f;
    }
    current=0;
    seed_blob(16,16,3); seed_blob(15,21,3); seed_blob(21,17,3);
}
static inline int16_t ln_quant(float v){
    if(v>32767.f)v=32767.f;
    if(v< -32768.f)v=-32768.f;
    return (int16_t)v;
}
TEACHER_PLACEHOLDER
static void run(unsigned long steps, const char *outpath){
    int mode=1;
    float mix=(mode==1)?.12f:.02f;
    float keep=1.f-mix;
    FILE *f=fopen(outpath,"w");
    if(!f){perror("out");exit(1);}
    unsigned long total_h=0,total_active=0,total_boundary=0,total_clear_active=0,total_clear_inactive=0;
    unsigned long pos_boundary=0,neg_boundary=0;
    unsigned long row_active[40]={0},row_boundary[40]={0},row_total[40]={0};
    long abs_sums=0; long long acc_sums=0;
    long max_abs=0;
    for(unsigned long step=0; step<steps; step++){
        const Cell *src=STATE_PLANE(current);
        Cell *dst=STATE_PLANE(!current);
        life_teacher_image_v2(src,dst,(int)step,feed[mode],kill[mode]);
        int16_t hb_all[LN_CELLS*80];
        int k=0;
        const unsigned first=(4u-(step%4u))%4u;
        for(unsigned i=first;i<(unsigned)CELLS;i+=4){
            const float *s=src[i].a;
            const unsigned row=i&~(unsigned)31;
            const float *up=src[(i-32u)&(unsigned)1023].a;
            const float *down=src[(i+32u)&(unsigned)1023].a;
            const float *left=src[row|((i-1u)&31u)].a;
            const float *right=src[row|((i+1u)&31u)].a;
            int16_t q[18];
            for(int j=0;j<8;j++) q[j]=(int16_t)(s[j]*life_scale[j]*128.f);
            for(int j=0;j<8;j++){
                float lap=up[j]+down[j]+left[j]+right[j]-4.f*s[j];
                q[8+j]=(int16_t)(lap*life_scale[8+j]*128.f);
            }
            q[16]=ln_quant(feed[mode]*life_scale[16]*128.f);
            q[17]=ln_quant(kill[mode]*life_scale[17]*128.f);
            int32_t acc[40];
            for(int h=0;h<40;h++){
                int32_t a=0;
                for(int j=0;j<18;j++) a+=(int32_t)q[j]*life_w1[j][h];
                acc[h]=a;
                int T=(int)life_relu_threshold[h];
                int active=(a>=T);
                int hi=(a>>16);
                int boundary=(T>=0)?(hi==0):(hi==-1);
                int clear_dec=(T>=0)?(hi>0?1:(hi<0?0:-1)):(hi>=0?1:(hi<-1?0:-1));
                if(boundary){ total_boundary++; if(T>=0) pos_boundary++; else neg_boundary++; }
                if(clear_dec==1) total_clear_active++;
                else if(clear_dec==0) total_clear_inactive++;
                total_h++; if(active) total_active++;
                row_total[h]++; if(active) row_active[h]++; if(boundary) row_boundary[h]++;
                long aa=a<0?-(long)a:(long)a;
                abs_sums+=aa; acc_sums+=a; if(aa>max_abs)max_abs=aa;
                int hiword=(a>>16)&0xffff, mdword=a&0xffff;
                int hioff=(h/8)*16+(h%8);
                hb_all[k*80+hioff]=(int16_t)hiword;
                hb_all[k*80+hioff+8]=(int16_t)mdword;
            }
            k++;
        }
        for(int kk=0;kk<k;kk++){
            unsigned i=first+(unsigned)kk*4;
            const float *s=src[i].a;
            life_apply_sparse2_blend(&hb_all[kk*80],s,dst[i].a,mix,keep);
        }
        current=!current;
    }
    fprintf(f,"total_h=%lu active=%lu (%.6f) boundary=%lu (%.6f) pos_boundary=%lu neg_boundary=%lu clear_active=%lu clear_inactive=%lu\n",
        total_h,total_active,(double)total_active/total_h,total_boundary,(double)total_boundary/total_h,pos_boundary,neg_boundary,total_clear_active,total_clear_inactive);
    fprintf(f,"mean_abs_acc=%.1f mean_acc=%.1f max_abs=%ld\n",(double)abs_sums/total_h,(double)acc_sums/total_h,max_abs);
    for(int h=0;h<40;h++){
        fprintf(f,"h=%2d T=%6d active=%.5f boundary=%.5f\n",h,(int)life_relu_threshold[h],
            (double)row_active[h]/row_total[h],(double)row_boundary[h]/row_total[h]);
    }
    fclose(f);
}
int main(int argc,char **argv){
    unsigned long steps=argc>1?strtoul(argv[1],0,0):500;
    const char *out=argc>2?argv[2]:"acc_dist.txt";
    reset_world();
    run(steps,out);
    return 0;
}
'''.replace('TEACHER_PLACEHOLDER', teacher).replace('#include <math.h>', '#include <math.h>\n#include <stdlib.h>')

with tempfile.TemporaryDirectory(prefix='accdist-') as td:
    td = Path(td)
    src = td / 'h.c'
    exe = td / 'h'
    src.write_text(HARNESS)
    cc = 'clang'
    cp = subprocess.run([cc,'-std=c11','-O2','-fno-fast-math','-ffp-contract=off','-fno-vectorize','-fno-slp-vectorize',
                         '-I',str(NL),str(src),'-o',str(exe)],capture_output=True,text=True)
    if cp.returncode:
        print(cp.stderr); sys.exit(1)
    out = Path('/private/var/folders/kk/8f91x46n0_76hss0y8pjfv7m0000gn/T/opencode/acc_dist.txt')
    steps = sys.argv[1] if len(sys.argv)>1 else '1000'
    cp = subprocess.run([str(exe),steps,str(out)],capture_output=True,text=True,timeout=600)
    if cp.returncode:
        print(cp.stderr); sys.exit(1)
    print(out.read_text())
