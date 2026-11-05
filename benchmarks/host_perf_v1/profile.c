#include "../n64/kernels/t64_kernels.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    void *handle;
    bool (*norm)(const float *, const float *, unsigned, t64_quant *, float *);
    t64_status (*gemv)(const t64_mat *, const t64_quant *, int32_t *);
    t64_status (*router)(const float *, const float *, unsigned, unsigned, float *);
    t64_status (*softmax)(const float *, unsigned, float *, uint32_t *, float *);
    t64_status (*head)(const t64_mat *, const t64_quant *, float *, unsigned, uint32_t *);
} lib;
static void *sym(void *h, const char *name) { void *p = dlsym(h, name); if (!p) { fprintf(stderr, "missing %s\n", name); exit(1); } return p; }
static lib load(const char *path) {
    lib l; l.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL); if (!l.handle) { fprintf(stderr, "%s\n", dlerror()); exit(1); }
    *(void **)(&l.norm) = sym(l.handle, "t64_norm_quant");
    *(void **)(&l.gemv) = sym(l.handle, "t64_gemv_i4_q6_checked");
    *(void **)(&l.router) = sym(l.handle, "t64_router_logits");
    *(void **)(&l.softmax) = sym(l.handle, "t64_router_softmax");
    *(void **)(&l.head) = sym(l.handle, "t64_head_stage_b"); return l;
}
static uint32_t rng = 0x61901234;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float rf(void) { return ((int)(rnd() % 20001) - 10000) / 4096.0f; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp_double(const void *a, const void *b) { double x=*(const double *)a, y=*(const double *)b; return (x>y)-(x<y); }
static void fail(const char *what, unsigned n, unsigned trial) { fprintf(stderr, "parity failure %s vocab=%u trial=%u\n", what, n, trial); exit(1); }
static void shape(lib *a, lib *b, unsigned n) {
    const unsigned d=512, rank=n==8192 ? 512 : 128, experts=10; size_t bytes=(size_t)n*rank/2;
    uint8_t *codes=malloc(bytes), *scales=malloc((size_t)n/8*(rank/64)*2);
    float x[512], gamma[512], y[2][512], weights[10*512], logits[2][10], probs[2][10], gate[2];
    int16_t act[2][512]; int32_t sums[2][8], *scores[2]; float *hout[2];
    uint32_t selected[2], token[2]; t64_quant q[2], qhead[2];
    if (!codes || !scales) exit(2);
    for (size_t i=0;i<bytes;i++) codes[i]=(uint8_t)rnd();
    for (size_t i=0;i<(size_t)n/8*(rank/64);i++) { unsigned s=rnd()%32768; scales[2*i]=s>>8; scales[2*i+1]=s; }
    for (int k=0;k<2;k++) { scores[k]=malloc(n*sizeof(int32_t)); hout[k]=malloc(n*sizeof(float)); if (!scores[k] || !hout[k]) exit(2); q[k]=(t64_quant){act[k],sums[k],0,0}; }
    t64_mat m={n,rank,codes,scales}; lib *ls[2]={a,b};
    for (unsigned t=0;t<100;t++) {
        for (unsigned i=0;i<d;i++) { x[i]=rf(); gamma[i]=rf(); }
        for (unsigned i=0;i<experts*d;i++) weights[i]=rf();
        codes[rnd()%bytes]=(uint8_t)rnd();
        for (int k=0;k<2;k++) {
            lib *l=ls[k];
            if (!l->norm(x,gamma,d,&q[k],y[k])) fail("norm status",n,t);
            qhead[k]=q[k]; qhead[k].cols=rank;
            if (l->gemv(&m,&qhead[k],scores[k]) != T64_STATUS_OK) fail("gemv status",n,t);
            if (l->router(x,weights,experts,d,logits[k]) != T64_STATUS_OK || l->softmax(logits[k],experts,probs[k],&selected[k],&gate[k]) != T64_STATUS_OK) fail("router status",n,t);
            if (l->head(&m,&qhead[k],hout[k],n,&token[k]) != T64_STATUS_OK) fail("head status",n,t);
        }
        if (memcmp(y[0],y[1],sizeof y[0]) || memcmp(act[0],act[1],sizeof act[0]) || memcmp(sums[0],sums[1],sizeof sums[0]) || memcmp(&q[0].scale,&q[1].scale,sizeof(float)) || q[0].cols!=q[1].cols) fail("norm",n,t);
        if (memcmp(scores[0],scores[1],n*sizeof(int32_t))) fail("gemv",n,t);
        if (memcmp(logits[0],logits[1],sizeof logits[0]) || memcmp(probs[0],probs[1],sizeof probs[0]) || selected[0]!=selected[1] || memcmp(&gate[0],&gate[1],sizeof(float))) fail("router",n,t);
        if (memcmp(hout[0],hout[1],n*sizeof(float)) || token[0]!=token[1]) fail("head",n,t);
    }
    printf("parity vocab=%u cases=100 PASS\n",n);
    for (int op=0;op<4;op++) for (int k=0;k<2;k++) {
        double v[9]; lib *l=ls[k]; unsigned reps=op==0?1000:op==2?100:3;
        for (int trial=0;trial<10;trial++) {
            double start=now();
            for (unsigned j=0;j<reps;j++) {
                if (op==0) { if (!l->norm(x,gamma,d,&q[k],y[k])) exit(3); }
                if (op==1) { if (l->gemv(&m,&qhead[k],scores[k])) exit(3); }
                if (op==2) { if (l->router(x,weights,experts,d,logits[k]) || l->softmax(logits[k],experts,probs[k],&selected[k],&gate[k])) exit(3); }
                if (op==3) { if (l->head(&m,&qhead[k],hout[k],n,&token[k])) exit(3); }
            }
            if (trial) v[trial-1]=(now()-start)/reps;
        }
        qsort(v,9,sizeof(double),cmp_double);
        printf("vocab=%u op=%s build=%s median_us=%.3f min_us=%.3f max_us=%.3f reps=%u samples=9\n",n,(const char*[]){"norm_quant","gemv_i4_q6","router_logits_softmax","head_stage_b_logits"}[op],k?"native":"baseline",v[4],v[0],v[8],reps);
    }
    free(codes); free(scales); for (int k=0;k<2;k++) { free(scores[k]); free(hout[k]); }
}
int main(int argc, char **argv) { if (argc!=3) { fprintf(stderr,"usage: profile BASELINE NATIVE\n"); return 2; } lib a=load(argv[1]), b=load(argv[2]); shape(&a,&b,8192); shape(&a,&b,16384); return 0; }
