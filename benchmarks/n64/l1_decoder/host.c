/* No console libraries. Verify every float, route and row used by a sequence.
 * Run from generated fixture directory. Build without FP contraction. */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <inttypes.h>
static FILE *source,*trace,*lengths,*logits;
static unsigned pos,op;
static uint8_t *arena;
static void l1_fail(unsigned line) {
    fprintf(stderr,"decoder fault at line %u token %u operation %u\n",line,pos,op);
    exit(2);
}
static void read_n(FILE *fp,void *data,size_t n) {
    if (fread(data,1,n,fp)!=n) {perror("short input");exit(3);}
}
static uint8_t *l1_ram(unsigned addr) {
    if (addr>=8388608) l1_fail(__LINE__);
    return arena+addr;
}
static void l1_dma(unsigned bus,unsigned dst,unsigned n);
static void observe(unsigned id,unsigned plane,const float *x,unsigned cols,const float *y,unsigned rows);
#if L1_PIPELINE
static int pending;
static void l1_pi_start(unsigned bus,unsigned dst,unsigned n) {
    if (pending) l1_fail(__LINE__);
    pending=1;
    l1_dma(bus,dst,n);
}
static void l1_pi_finish(void) {
    if (!pending) l1_fail(__LINE__);
    pending=0;
}
#endif
#if defined(L1_TRACE_POS)
#include "fingerprint.h"
#endif
#if defined(L1_TRACE_PI)
#include "fingerprint.h"
static void l1_probe_slice(unsigned i,unsigned src,const uint8_t *p,unsigned groups,unsigned count,
                           unsigned start,const int16_t *act,float factor,float *out,int patch,
                           const float *x,unsigned cols) {
    (void)p; (void)act; (void)factor; (void)patch;
    printf("SLICE,%u,%u,%u,%u,%08" PRIx32 ",%08" PRIx32 "\n",
           pos,i,src,count*groups*1032,l1_hash_vector(x,cols),l1_hash_vector(out+32*start,32*count));
}
#endif
#define L1_OBSERVE observe
#include "decode.h"
#include "story.h"

static void l1_dma(unsigned bus,unsigned dst,unsigned n) {
    REQUIRE(n && dst+n<=8388608 && (dst%8)==0);
    unsigned src=bus<L1_BASE1 ? bus-L1_BASE0 : L1_PIVOT+bus-L1_BASE1;
    REQUIRE(l1_bus(src,n)==bus && fseek(source,(long)src,SEEK_SET)==0);
    read_n(source,l1_ram(dst),n);
}
static void verify(const char *kind,unsigned id,unsigned plane,const float *actual,unsigned n,FILE *fp) {
    float ref[2048];
    REQUIRE(n<=2048);
    read_n(fp,ref,n*4);
    for (unsigned i=0;i<n;i++) {
        /* Masked Engram rows are not loaded. Their zeros can differ
         * only in sign at a projection input. Final logits remain bitwise. */
        if (actual[i]==0 && ref[i]==0 && !strcmp(kind,"input")) continue;
        if (!isfinite(actual[i]) || memcmp(actual+i,ref+i,4)) {
            fprintf(stderr,"token=%u op=%u id=%u plane=%u %s[%u] expected %.9g (%a) got %.9g (%a)\n",
                    pos,op,id,plane,kind,i,ref[i],ref[i],actual[i],actual[i]);
            exit(1);
        }
    }
}
static void observe(unsigned id,unsigned plane,const float *x,unsigned cols,const float *y,unsigned rows) {
#if defined(L1_TRACE_POS)
    if (L1_TRACE_POS==128 || pos==L1_TRACE_POS)
        printf("OP,%u,%u,%u,%08" PRIx32 ",%08" PRIx32 "\n",op,id,plane,l1_hash_vector(x,cols),l1_hash_vector(y,rows));
#endif
    if (pos==0) {
        uint32_t dim[2];
        read_n(lengths,dim,8);
        REQUIRE(dim[0]==cols && dim[1]==rows);
        verify("input",id,plane,x,cols,trace);
        verify("output",id,plane,y,rows,trace);
    }
    op++;
}
static FILE *open_file(const char *path) {
    FILE *f=fopen(path,"rb");
    if (!f) {perror(path);exit(3);}
    return f;
}
int main(int argc,char **argv) {
    if (argc!=3) return 3;
    unsigned n=(unsigned)atoi(argv[2]);
    REQUIRE(n>0 && n<=128);
    arena=malloc(8388608);
    REQUIRE(arena);
    memset(arena,0xa5,8388608);
    source=open_file(argv[1]);
    REQUIRE(!fseek(source,0,SEEK_END) && ftell(source)==L1_CART_BYTES);
    lengths=open_file("lengths.bin");
    trace=open_file("trace.bin");
    logits=open_file("logits.bin");
    l1_boot_cold();
    l1_work *w=l1_reset();
    double start=(double)clock();
    unsigned corrections=0,rows=0;
#ifdef L1_STORY
    FILE *expected=open_file("sampled.bin");
    story_state story=story_begin();
#endif
    for (pos=0;pos<n;pos++) {
        op=0;
#ifdef L1_STORY
        l1_decode(w,story.id);
        unsigned next=story_step(&story,w->logits);
        REQUIRE(fgetc(expected)==(int)(next>>8));
        REQUIRE(fgetc(expected)==(int)(next&255));
#else
        l1_decode(w,tokens[pos]);
#endif
        REQUIRE(op==305 && w->pos==pos+1);
        REQUIRE(memcmp(w->routed,expected_routes+pos*30,30)==0);
        verify("logits",M_EMBEDDING,0,w->logits,2048,logits);
        unsigned index=0;
        uint32_t crc=UINT32_MAX;
        for (unsigned i=0;i<2048;i++) {
            if (w->logits[i]>w->logits[index]) index=i;
            uint32_t v;
            memcpy(&v,w->logits+i,4);
            for (int shift=24;shift>=0;shift-=8) {
                crc^=(v>>shift)&255;
                for (int bit=0;bit<8;bit++) crc=(crc>>1)^(crc&1?0xedb88320U:0);
            }
        }
        REQUIRE(~crc==expect_crc[pos] && index==expect_top[pos]);
        corrections+=w->patches;
        rows+=w->rows_read;
    }
    REQUIRE(fgetc(lengths)==EOF && fgetc(trace)==EOF);
#ifdef L1_STORY
    if (n==128) REQUIRE(fgetc(expected)==EOF);
    fclose(expected);
#endif
    if (n==128) REQUIRE(fgetc(logits)==EOF && rows==1005);
    printf("{\"device\":\"HOST\",\"tokens\":%u,\"routes\":%u,\"exact_logits\":%u,"
           "\"c13\":%u,\"lookups\":%u,\"scratch\":%zu,\"kv\":%u,\"trace_ops\":%u,"
           "\"pi_bytes_per_token\":%u,\"commands_per_token\":%u,\"cpu_seconds\":%.4f}\n",
           n,n*30,n*2048,corrections,rows,sizeof(*w),L1_KV_BYTES,op,w->pi_bytes,w->commands,
           ((double)clock()-start)/CLOCKS_PER_SEC);
    fclose(source);fclose(trace);fclose(lengths);fclose(logits);
    free(arena);
    return 0;
}
