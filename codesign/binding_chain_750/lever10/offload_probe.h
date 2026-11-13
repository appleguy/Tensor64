/* Injected only into a lever10 shadow replay. The real Ares RSP result
 * replaces the CPU integer result before any downstream FP32 operations.
 * No reference code under benchmarks/ is changed.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define L10_EXPERT 1
#define L10_QUANT 2
#ifndef T64_L10_MODE
#define T64_L10_MODE 0
#endif
extern int t64_offload_ares(const unsigned char*,unsigned,const unsigned char*,unsigned,
                           unsigned,unsigned,const unsigned char*,int32_t*,
                           uint32_t*,uint64_t*,uint32_t*,uint32_t*);
static unsigned l10_pos;
static unsigned char l10_imem[4096],l10_dmem[4096];
static unsigned l10_isz,l10_dsz;
static int l10_ready;
static uint64_t l10_cycles[2],l10_instructions[2],l10_bytes[2],l10_dmas[2];
static unsigned l10_count[2],l10_per_token[2][128];
static unsigned l10_errors;
static int l10_read(const char *name,unsigned char *buf,unsigned *size) {
    const char *p=getenv(name);
    if(!p) return 0;
    FILE *f=fopen(p,"rb");
    if(!f) return 0;
    size_t n=fread(buf,1,4096,f);
    int extra=fgetc(f);
    fclose(f);
    if(!n || extra!=EOF) return 0;
    *size=(unsigned)n;
    return 1;
}
static int l10_init(void) {
    if(l10_ready) return l10_ready==1;
    if(!l10_read("T64_L10_IMEM",l10_imem,&l10_isz) ||
       !l10_read("T64_L10_DMEM",l10_dmem,&l10_dsz) ||
       l10_isz!=1072 || l10_dsz!=3104) {l10_ready=-1;return 0;}
    l10_ready=1;
    return 1;
}
static int l10_run(unsigned mode,const unsigned char *raw,int32_t *out) {
    if(!l10_init()) return 0;
    uint32_t ins=0,dmas=0,bytes=0;
    uint64_t cycles=0;
    int rc=t64_offload_ares(l10_imem,l10_isz,l10_dmem,l10_dsz,
         mode?0x3a8:0x288,mode,raw,out,&ins,&cycles,&dmas,&bytes);
    if(rc) {
        fprintf(stderr,"L10_ARES_ERROR mode=%u pos=%u rc=%d instr=%u dmas=%u\n",
                mode,l10_pos,rc,ins,dmas);
        l10_errors++;
        return 0;
    }
    l10_cycles[mode]+=cycles;
    l10_instructions[mode]+=ins;
    l10_dmas[mode]+=dmas;
    l10_bytes[mode]+=bytes;
    l10_count[mode]++;
    if(l10_pos>=127 && l10_pos<255) l10_per_token[mode][l10_pos-127]++;
    return 1;
}
static bool l10_gemv(const t64_mat *m,const t64_quant *q,int32_t *out) {
    if(!t64_gemv_i4_q6(m,q,out)) return false;
    if(!(T64_L10_MODE & L10_EXPERT) || l10_pos<127 || m->rows!=640 || m->cols!=512)
        return true;
    unsigned char raw[2560];
    for(unsigned g=0;g<80;g++) for(unsigned j=0;j<8;j++) {
        uint32_t v=(uint32_t)out[g*8+j];
        unsigned p=g*32+j*2;
        raw[p]=(unsigned char)(v>>8);
        raw[p+1]=(unsigned char)v;
        raw[p+16]=(unsigned char)(v>>24);
        raw[p+17]=(unsigned char)(v>>16);
    }
    int32_t got[640];
    if(!l10_run(0,raw,got)) return false;
    for(unsigned i=0;i<640;i++) if(got[i]!=out[i]) {
        fprintf(stderr,"L10_EXPERT_MISMATCH pos=%u i=%u cpu=%ld rsp=%ld\n",
                l10_pos,i,(long)out[i],(long)got[i]);
        l10_errors++;return false;
    }
    memcpy(out,got,sizeof got);
    return true;
}
static bool l10_norm_quant(const float *x,const float *gamma,unsigned d,
                           t64_quant *q,float *y_out) {
    if(!t64_norm_quant(x,gamma,d,q,y_out)) return false;
    if(!(T64_L10_MODE & L10_QUANT) || d!=512) return true;
    if(l10_pos<127) {
        /* Shadow quant-sums variant deliberately omits the original CPU
         * accumulation. Prefill is not timed: preserve its exact sums. */
        for(unsigned g=0;g<8;g++) {
            int32_t sum=0;
            for(unsigned i=0;i<64;i++) sum+=q->act[g*64+i];
            q->sums[g]=sum;
        }
        return true;
    }
    unsigned char raw[1024];
    int32_t expected[8];
    for(unsigned g=0;g<8;g++) {
        int32_t sum=0;
        for(unsigned i=0;i<64;i++) {
            int16_t v=q->act[g*64+i];
            unsigned p=2*(g*64+i);
            raw[p]=(unsigned char)((uint16_t)v>>8);
            raw[p+1]=(unsigned char)v;
            sum+=(int32_t)v;
        }
        expected[g]=sum;
    }
    int32_t got[8];
    if(!l10_run(1,raw,got)) return false;
    for(unsigned i=0;i<8;i++) if(got[i]!=expected[i]) {
        fprintf(stderr,"L10_QUANT_MISMATCH pos=%u i=%u c=%ld rsp=%ld\n",
                l10_pos,i,(long)expected[i],(long)got[i]);
        l10_errors++;return false;
    }
    memcpy(q->sums,got,sizeof got);
    return true;
}
__attribute__((destructor)) static void l10_receipt(void) {
    if(!T64_L10_MODE) return;
    unsigned exp_ok=1,quant_ok=1;
    for(unsigned i=0;i<128;i++) {
        if(l10_per_token[0][i]!=40 && (T64_L10_MODE & L10_EXPERT)) exp_ok=0;
        if(l10_per_token[1][i]!=41 && (T64_L10_MODE & L10_QUANT)) quant_ok=0;
    }
    fprintf(stderr,"L10_ARES_RECEIPT mode=%u expert=%u quant=%u expert_cycles=%llu quant_cycles=%llu expert_instructions=%llu quant_instructions=%llu expert_dmas=%llu quant_dmas=%llu expert_dma_bytes=%llu quant_dma_bytes=%llu expert_128=%u quant_128=%u errors=%u\n",
        T64_L10_MODE,l10_count[0],l10_count[1],(unsigned long long)l10_cycles[0],
        (unsigned long long)l10_cycles[1],(unsigned long long)l10_instructions[0],
        (unsigned long long)l10_instructions[1],(unsigned long long)l10_dmas[0],
        (unsigned long long)l10_dmas[1],(unsigned long long)l10_bytes[0],
        (unsigned long long)l10_bytes[1],exp_ok,quant_ok,l10_errors);
}
#define t64_gemv_i4_q6 l10_gemv
#define t64_norm_quant l10_norm_quant
