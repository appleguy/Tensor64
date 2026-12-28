/* V6 host probe: replace only post-RoPE attention, record all output logits.
 * Run inside the shared tinybrain host harness. No change to the GGUF. */
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "tinybrain.h"
static int cache_attention(int, int, const float *, const float *, const float *, float *);
static float logits[TB_VOCAB];
#define TB_CAPTURE_LOGIT(id, y) (logits[id] = (y))
#define TB_CACHE_ATTENTION cache_attention
#include "tinybrain.c"
#define main unused_host_main
#include "host.c"
#undef main

enum { NATIVE, BYTE, NARROW, WIDE, KEY_ONLY, VALUE_ONLY, HALF32, HALF64, FULL16, GROUP16 };
static int mode;
static const unsigned char *weights;
static int mapped(uint32_t offset, void *dst, size_t n) {
    memcpy(dst, weights + offset, n);
    return 0;
}

/* Common host scratch represents alternatives, not a deployment allocation.
 * For FP16 metadata round each scale to half before reconstructing. */
struct plane { int8_t code[DIM]; float scale[4]; };
struct entry { struct plane k,v; };
static struct entry history[LAYERS][KV_HEADS][TB_CONTEXT];

static int clamp_round(float x, int limit) {
    long n = lrintf(x);
    return n < -limit ? -limit : n > limit ? limit : (int)n;
}

static float factor(const float *src, int n, int limit) {
    float mx = 1e-8f;
    for (int j=0; j<n; ++j) {
        if (!isfinite(src[j])) abort();
        mx = fmaxf(mx, fabsf(src[j]));
    }
    return mx / limit;
}

static void store_plane(struct plane *p, const float *src, int group, int half) {
    for (int i=0; i<DIM; i+=group) {
        float s = factor(src+i,group,127);
        p->scale[i/group] = half ? from_half(to_half(s)) : s;
        float inv = 1.f/s;
        for (int j=i; j<i+group; ++j)
            p->code[j] = (int8_t)clamp_round(src[j]*inv,127);
    }
}

static int cache_attention(int l, int pos, const float *q, const float *k, const float *v, float *out) {
    if (mode == NATIVE) return 0;
    const int group = mode == HALF32 ? 32 : mode == GROUP16 ? 16 : DIM;
    const int half = mode == HALF32 || mode == HALF64 || mode == GROUP16;
    const int q_limit = mode == WIDE ? 8191 : mode == FULL16 ? 32767 : mode == NARROW ? 127 : 0;
    const int w_limit = mode == NARROW ? 255 : 32767;
    for (int g=0; g<KV_HEADS; ++g) {
        struct entry *p = &history[l][g][pos];
        if (mode != VALUE_ONLY) store_plane(&p->k,k+g*DIM,group,half);
        else for (int j=0;j<DIM;++j) keys[l][g][pos][j] = to_half(k[g*DIM+j]);
        if (mode != KEY_ONLY) store_plane(&p->v,v+g*DIM,group,half);
        else for (int j=0;j<DIM;++j) values[l][g][pos][j] = to_half(v[g*DIM+j]);
    }
    for (int h=0; h<HEADS; ++h) {
        int g = h/(HEADS/KV_HEADS);
        const struct entry *s = history[l][g];
        const float *x = q+h*DIM;
        float *dst = out+h*DIM;
        if (q_limit) {
            /* Corresponds to kernels/attn_gqa.c, with V6 geometry and the
             * reference FP32 softmax retained across every intervention. */
            int16_t qc[DIM];
            float qs = factor(x,DIM,q_limit), inv = 1.f/qs;
            for (int j=0;j<DIM;++j) qc[j]=(int16_t)clamp_round(x[j]*inv,q_limit);
            for (int t=0;t<=pos;++t) {
                int32_t sum = 0;
                for (int j=0;j<DIM;++j) sum += qc[j]*s[t].k.code[j];
                scores[t] = (sum * (qs * .125f))*s[t].k.scale[0];
            }
            softmax(scores,pos+1);
            float mx = 0;
            for (int t=0;t<=pos;++t) {
                scores[t] *= s[t].v.scale[0];
                mx = fmaxf(mx,scores[t]);
            }
            float ws=fmaxf(mx/w_limit,1e-12f);
            int32_t sums[DIM]={0};
            inv=1.f/ws;
            for (int t=0;t<=pos;++t) {
                int c=clamp_round(scores[t]*inv,w_limit);
                for (int j=0;j<DIM;++j) sums[j] += c*s[t].v.code[j];
            }
            for (int j=0;j<DIM;++j) dst[j]=sums[j]*ws;
        } else {
            for (int t=0;t<=pos;++t) {
                float a=0.f;
                for (int j=0;j<DIM;++j) {
                    float key = mode==VALUE_ONLY ? from_half(keys[l][g][t][j]) :
                        s[t].k.code[j]*s[t].k.scale[j/group];
                    a += x[j]*key;
                }
                scores[t]=a*.125f;
            }
            softmax(scores,pos+1);
            memset(dst,0,DIM*sizeof(float));
            for (int t=0;t<=pos;++t)
                for (int j=0;j<DIM;++j) {
                    float val = mode==KEY_ONLY ? from_half(values[l][g][t][j]) :
                        s[t].v.code[j]*s[t].v.scale[j/group];
                    dst[j]+=scores[t]*val;
                }
        }
    }
    return 1;
}

static float reference[TB_CONTEXT][TB_VOCAB];
static int gold[TB_CONTEXT];

static double kl(const float *p, const float *q, int top, int next) {
    double a=0,b=0,c=0;
    for(int i=0;i<TB_VOCAB;++i) {
        double u=(double)p[i]-p[top], v=(double)q[i]-q[next], prob=exp(u);
        a+=prob;
        b+=exp(v);
        c+=prob*(u-v);
    }
    double loss=c/a + log(b/a);
    if(!isfinite(loss) || loss < -1e-9) abort();
    return fmax(loss,0.);
}

static void piece(int id) {
    char p[96];
    if(TB_IS_STOP(id)) return;
    int n=tb_piece(id,p,sizeof(p));
    if(n<0) abort();
    for(int j=0;j<n;++j) printf("%02x",(unsigned char)p[j]);
}

/* Free and forced prefixes are identical through the first disagreement.
 * When they disagree, finish the free suffix after the matched replay. */
static void compare(const int *prompt, int n, int stop) {
    int changed=0, first=-1, limit=TB_CONTEXT-n+1;
    double total=0, worst=0;
    int ids[TB_CONTEXT];
    tb_reset();
    int steps=0;
    for (int i=0; i<stop;++i) {
        int top=i ? tb_step(gold[i-1]) : tb_prompt_step(prompt,n);
        if (top<0) abort();
        if (mode==NATIVE) {
            gold[i]=top;
            memcpy(reference[i],logits,sizeof(logits));
        } else {
            double loss=kl(reference[i],logits,gold[i],top);
            total+=loss;
            worst=fmax(worst,loss);
        }
        ++steps;
        if (top!=gold[i]) {
            ++changed;
            if (first==-1) first=i;
        }
        ids[i]=top;
        if (mode==NATIVE && TB_IS_STOP(top)) break;
    }
    printf("%d\t%d\t%d\t%d\t%.12g\t%.12g\t",mode,steps,changed,first,total,worst);
    for(int i=0;i<steps;i++) printf("%s%d",i?",":"",ids[i]);
    if (first>=0) {
        tb_reset();
        for(int i=0;i<limit;++i) {
            int id=i ? tb_step(ids[i-1]) : tb_prompt_step(prompt,n);
            if (id<0 || (i<=first && id!=ids[i])) abort();
            ids[i]=id;
            steps=i+1;
            if(TB_IS_STOP(id)) break;
        }
    }
    putchar('\t');
    for(int i=0;i<steps;++i) printf("%s%d",i?",":"",ids[i]);
    putchar('\t');
    for(int i=0;i<steps;++i) piece(ids[i]);
    putchar('\n');
}

static void tests(void) {
    float x[D]={0},k[KV]={0},v[KV]={0},out[D];
    struct plane p;
    store_plane(&p,x,32,1);
    for(int i=0;i<DIM;++i) assert(p.code[i]==0);
    for(int j=0;j<D;++j) x[j]=(j&1)?1.f:-1.f;
    for(int j=0;j<KV;++j) k[j]=-x[j], v[j]=x[j];
    for(mode=BYTE;mode<=GROUP16;++mode) {
        for(int pos=0;pos<TB_CONTEXT;pos+=1) {
            assert(cache_attention(0,pos,x,k,v,out));
            for(int j=0;j<D;++j) assert(fabsf(out[j]-x[j])<.001f);
        }
    }
    assert(kl(logits,logits,0,0)==0);
}

int main(int argc,char **argv) {
    if(argc==1) {tests();return 0;}
    if(argc<3) return 2;
    int fd=open(argv[1],O_RDONLY);
    struct stat st;
    if(fd<0 || fstat(fd,&st) || st.st_size!=TB_GGUF_BYTES) return 3;
    weights=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    if(weights==MAP_FAILED || tb_init(mapped)) return 4;
    int n, prompt[TB_CONTEXT];
    if(scanf("%d",&n)!=1 || n<1 || n>TB_CONTEXT) return 5;
    for(int i=0;i<n;i++) if(scanf("%d",prompt+i)!=1) return 5;
    int stop=TB_CONTEXT-n+1;
    for(int a=2;a<argc;a++) {
        mode=atoi(argv[a]);
        if (mode<0 || mode>GROUP16 || ((a==2)!=(mode==NATIVE))) return 6;
        compare(prompt,n,stop);
        if(mode==NATIVE) for(int i=0;i<stop;i++) if(TB_IS_STOP(gold[i])) {stop=i+1;break;}
    }
    return 0;
}
/* tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.19 */
