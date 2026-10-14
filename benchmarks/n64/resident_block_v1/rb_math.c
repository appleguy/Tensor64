#include "rb_math.h"
#include <math.h>
#include <string.h>

static uint32_t next_random(uint32_t *s) { *s^=*s<<13; *s^=*s>>17; *s^=*s<<5; return *s; }
size_t rb_code_bytes(unsigned r,unsigned c) { return (size_t)r*c/2; }
size_t rb_scale_bytes(unsigned r,unsigned c) { return (size_t)r*c/256; }

bool rb_model_init(rb_model *m,rb_alloc_fn alloc) {
    static const unsigned rows[]={512,128,128,512,1024,1024,512,128,8192};
    static const unsigned cols[]={512,512,512,512,512,512,1024,512,128};
    uint32_t rng=0x64b10c01;
    memset(m,0,sizeof(*m));
    for(unsigned n=0;n<RB_MATRICES;n++) {
        rb_matrix *a=&m->m[n]; a->rows=rows[n]; a->cols=cols[n];
        a->codes=alloc(rb_code_bytes(a->rows,a->cols));
        a->scales=alloc(rb_scale_bytes(a->rows,a->cols));
        if(!a->codes || !a->scales) return false;
        size_t tiles=(size_t)a->rows*a->cols/512;
        for(size_t t=0;t<tiles;t++) {
            for(unsigned j=0;j<16;j++) for(unsigned lane=0;lane<8;lane++) {
                uint16_t word=0;
                for(unsigned k=0;k<4;k++) word|=(uint16_t)((next_random(&rng)&15u)<<(4*k));
                size_t off=t*256+j*16+lane*2;
                a->codes[off]=(uint8_t)(word>>8); a->codes[off+1]=(uint8_t)word;
            }
            /* Positive normal IEEE FP16 scales, 2^-7 * (1 + frac/1024). */
            uint16_t half=(uint16_t)(0x2000u+((t+n)&3u)*128u);
            a->scales[2*t]=(uint8_t)(half>>8); a->scales[2*t+1]=(uint8_t)half;
        }
    }
    for(unsigned j=0;j<32;j++) {
        float angle=127.0f/powf(10000.0f,(float)(2*j)/64.0f);
        m->rope_cos[j]=cosf(angle); m->rope_sin[j]=sinf(angle);
    }
    return true;
}

int rb_code(const rb_matrix *m,unsigned r,unsigned c) {
    size_t t=(size_t)(c/64)*(m->rows/8)+r/8;
    size_t p=t*256+((c%64)/4)*16+(r%8)*2;
    unsigned word=((unsigned)m->codes[p]<<8)|m->codes[p+1];
    return (int)((word>>(4*(c%4)))&15u)-8;
}
float rb_scale(const rb_matrix *m,unsigned row,unsigned group) {
    size_t t=(size_t)group*(m->rows/8)+row/8;
    unsigned h=((unsigned)m->scales[2*t]<<8)|m->scales[2*t+1];
    unsigned e=(h>>10)&31u,f=h&1023u;
    if((h&0x8000u) || e==31u || (!e&&!f)) return NAN;
    return e ? ldexpf((float)(1024u+f),(int)e-25) : ldexpf((float)f,-24);
}
bool rb_prepare(const float *x,unsigned cols,rb_quant *q) {
    if(!cols || cols>RB_F || cols%64) return false;
    float amax=1e-8f;
    for(unsigned c=0;c<cols;c++) { if(!isfinite(x[c])) return false; float a=fabsf(x[c]); if(a>amax)amax=a; }
    q->act_scale=amax/8191.0f;
    float inv=1.0f/q->act_scale;
    memset(q->sums,0,sizeof(q->sums));
    for(unsigned c=0;c<cols;c++) {
        long a=lrintf(x[c]*inv); if(a>8191)a=8191; if(a< -8191)a= -8191;
        q->act[c]=(int16_t)a; q->sums[c/64]+=(int32_t)a;
    }
    return true;
}

/* Independent signed-code scalar dot. RSP backend uses unsigned codes and
 * subtraction of 8*sum(a). Accumulate FP32 in the same declared group order. */
bool rb_linear_cpu(const rb_matrix *m,const float *x,float *out,void *opaque) {
    rb_quant *q=opaque;
    if(!rb_prepare(x,m->cols,q)) return false;
    for(unsigned r=0;r<m->rows;r++) {
        float acc=0;
        for(unsigned g=0;g<m->cols/64;g++) {
            int32_t dot=0;
            for(unsigned j=0;j<64;j++) dot+=rb_code(m,r,g*64+j)*(int32_t)q->act[g*64+j];
            float sc=rb_scale(m,r,g); if(!isfinite(sc) || sc<=0)return false;
            acc+=(float)dot*sc;
        }
        out[r]=acc*q->act_scale; if(!isfinite(out[r]))return false;
    }
    return true;
}

void rb_state_reset(rb_state *s) {
    memset(s,0,sizeof(*s)); uint32_t rng=0x128c0ffe;
    for(unsigned d=0;d<RB_D;d++)s->x[d]=(float)((int)(next_random(&rng)%255)-127)/127.0f;
    for(unsigned l=0;l<RB_LOOPS;l++)for(unsigned p=0;p<RB_CTX;p++)for(unsigned h=0;h<RB_KV;h++) {
        s->ks[l][p][h]=s->vs[l][p][h]=1.0f/64.0f;
        for(unsigned d=0;d<RB_HD;d++) {
            s->kc[l][p][h][d]=(int8_t)((int)(next_random(&rng)%255)-127);
            s->vc[l][p][h][d]=(int8_t)((int)(next_random(&rng)%255)-127);
        }
    }
}
static void norm(const float *x,float *y) {
    float sum=0; for(unsigned d=0;d<RB_D;d++)sum+=x[d]*x[d];
    float inv=1.0f/sqrtf(sum/512.0f+1e-6f);
    for(unsigned d=0;d<RB_D;d++)y[d]=x[d]*inv; /* synthetic gamma=1 */
}
static void rope(const rb_model *m,float *x,unsigned heads) {
    for(unsigned h=0;h<heads;h++)for(unsigned j=0;j<32;j++) {
        unsigned i=h*64+2*j; float a=x[i],b=x[i+1];
        x[i]=a*m->rope_cos[j]-b*m->rope_sin[j];
        x[i+1]=a*m->rope_sin[j]+b*m->rope_cos[j];
    }
}
static void store_kv(rb_state *s,unsigned l) {
    for(unsigned h=0;h<RB_KV;h++) {
        float km=1e-8f,vm=1e-8f;
        for(unsigned d=0;d<64;d++) {float k=fabsf(s->k[h*64+d]),v=fabsf(s->v[h*64+d]); if(k>km)km=k;if(v>vm)vm=v;}
        float ks=km/127.0f,vs=vm/127.0f; s->ks[l][127][h]=ks;s->vs[l][127][h]=vs;
        for(unsigned d=0;d<64;d++) {
            long k=lrintf(s->k[h*64+d]/ks),v=lrintf(s->v[h*64+d]/vs);
            if(k>127)k=127;
            if(k< -127)k= -127;
            if(v>127)v=127;
            if(v< -127)v= -127;
            s->kc[l][127][h][d]=(int8_t)k;s->vc[l][127][h][d]=(int8_t)v;
        }
    }
}
static void attention(rb_state *s,unsigned l) {
    for(unsigned h=0;h<RB_Q;h++) {
        unsigned kh=h/4; float scores[RB_CTX],max= -INFINITY;
        for(unsigned p=0;p<RB_CTX;p++) {
            float dot=0;for(unsigned d=0;d<64;d++)dot+=s->q[h*64+d]*(float)s->kc[l][p][kh][d];
            scores[p]=(dot*s->ks[l][p][kh])*0.125f;if(scores[p]>max)max=scores[p];
        }
        float sum=0;for(unsigned p=0;p<RB_CTX;p++){scores[p]=expf(scores[p]-max);sum+=scores[p];}
        float inv=1.0f/sum;
        for(unsigned d=0;d<64;d++)s->a[h*64+d]=0;
        for(unsigned p=0;p<RB_CTX;p++) {
            float w=(scores[p]*inv)*s->vs[l][p][kh];
            for(unsigned d=0;d<64;d++)s->a[h*64+d]+=w*(float)s->vc[l][p][kh][d];
        }
    }
}
static uint32_t begin(rb_profile *p){return p?p->clock():0;}
static void finish(rb_profile *p,unsigned l,const char *stage,uint32_t t) {
    if(p && p->count<80) { rb_record *r=&p->records[p->count++];r->loop=l;r->stage=stage;r->start=t;r->end=p->clock();if(p->sample_heap)p->sample_heap(); }
}
#define STAGE(name,call) do{uint32_t t=begin(p);call;finish(p,l,name,t);}while(0)
#define LINEAR(name,n,input,output) do{uint32_t t=begin(p);if(!linear(&m->m[n],input,output,ctx))return false;finish(p,l,name,t);}while(0)
bool rb_block(const rb_model *m,rb_state *s,rb_linear_fn linear,void *ctx,rb_profile *p) {
    for(unsigned l=0;l<RB_LOOPS;l++) {
        STAGE("rms_attn",norm(s->x,s->n));
        LINEAR("q",RB_WQ,s->n,s->q);LINEAR("k",RB_WK,s->n,s->k);LINEAR("v",RB_WV,s->n,s->v);
        STAGE("rope",{rope(m,s->q,RB_Q);rope(m,s->k,RB_KV);});
        STAGE("kv_store",store_kv(s,l));STAGE("attention",attention(s,l));
        LINEAR("o",RB_WO,s->a,s->o);
        STAGE("residual_attn",for(unsigned d=0;d<RB_D;d++)s->x[d]+=s->o[d]);
        STAGE("rms_ffn",norm(s->x,s->n));
        LINEAR("gate",RB_WG,s->n,s->gate);LINEAR("up",RB_WU,s->n,s->up);
        STAGE("swiglu",for(unsigned d=0;d<RB_F;d++)s->ff[d]=(s->gate[d]/(1.0f+expf(-s->gate[d])))*s->up[d]);
        LINEAR("down",RB_WD,s->ff,s->down);
        STAGE("residual_ffn",for(unsigned d=0;d<RB_D;d++)s->x[d]+=s->down[d]);
    }
    return true;
}
bool rb_head(const rb_model *m,rb_state *s,rb_linear_fn linear,void *ctx,rb_profile *p) {
    unsigned l=RB_LOOPS;
    STAGE("rms_head",norm(s->x,s->n));LINEAR("head_rank",RB_H1,s->n,s->head_hidden);
    LINEAR("head_vocab",RB_H2,s->head_hidden,s->logits);return true;
}
bool rb_equal_bits(const float *a,const float *b,unsigned n,unsigned *bad) {
    for(unsigned i=0;i<n;i++){uint32_t x,y;memcpy(&x,a+i,4);memcpy(&y,b+i,4);if(x!=y||!isfinite(a[i])||!isfinite(b[i])){if(bad)*bad=i;return false;}}return true;
}
uint32_t rb_vector_crc(const float *x,unsigned n) {
    /* Stable BE32 float-bit byte order, independent of host endianness. */
    uint32_t crc=0xffffffffu;
    for(unsigned i=0;i<n;i++){uint32_t bits;memcpy(&bits,x+i,4);for(unsigned j=0;j<4;j++){crc^=(bits>>(24-8*j))&255u;for(unsigned k=0;k<8;k++)crc=(crc>>1)^(0xedb88320u&(uint32_t)-(int32_t)(crc&1u));}}
    return ~crc;
}
