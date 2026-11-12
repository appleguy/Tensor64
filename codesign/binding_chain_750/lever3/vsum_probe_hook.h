/* Real T75 exactness oracle for the *actual linked* ValueDot_Run instruction
 * stream through the headless Ares interpreter and host-emulated SP DMA.
 * Included in a lever3-only shadow copy of host_engram_replay.c after its
 * unchanged e_state, e_backend and read_file helpers are declared.
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int t64_vsum_ares(const unsigned char*,unsigned,const unsigned char*,unsigned,
                         unsigned,const int8_t*,const int16_t*,int32_t*,
                         uint32_t*,uint32_t*);
static unsigned char *g3_vsum_text, *g3_vsum_dmem;
static unsigned g3_vsum_text_len, g3_vsum_dmem_len;
static unsigned long long g3_probe_heads, g3_probe_elements, g3_probe_instructions, g3_probe_dmas;
static unsigned g3_probe_tokens[128];
static uint32_t g3_probe_hash=2166136261u;
static unsigned g3_probe_limit=128; // optional one-T75-token smoke, not pass gate

static int g3_probe_setup(void) {
    const char *x=getenv("T64_VSUM_TEXT"), *y=getenv("T64_VSUM_DMEM");
    if (!x || !y) return 0;
    size_t n=0;
    g3_vsum_text=read_file(x,&n);
    g3_vsum_text_len=(unsigned)n;
    g3_vsum_dmem=read_file(y,&n);
    g3_vsum_dmem_len=(unsigned)n;
    if (!g3_vsum_text || !g3_vsum_dmem ||
        g3_vsum_text_len!=2336 || g3_vsum_dmem_len!=3632) return 0;
    if (getenv("T64_VSUM_SMOKE")) g3_probe_limit=1;
    return 1;
}
static bool g3_probe_val(void *ctx,unsigned layer,const int16_t *wc,int32_t *dots) {
    if(!e_cpu_backend.value_dots(ctx,layer,wc,dots)) return false;
    e_state *s=ctx;
    if (s->pos<127 || s->pos>=127+g3_probe_limit) return true;
    unsigned index=s->pos-127;
    for(unsigned h=0;h<E_NH;h++) {
        const int8_t *v=s->vc[layer][h/4];
        const int16_t *w=wc+h*E_CTX;
        int32_t got[E_HD];
        uint32_t instructions=0,dmas=0;
        int rc=t64_vsum_ares(g3_vsum_text,g3_vsum_text_len,
                            g3_vsum_dmem,g3_vsum_dmem_len,
                            0x6dc,v,w,got,&instructions,&dmas);
        if(rc) {
            fprintf(stderr,"G3_VSUM_FAIL pos=%u layer=%u head=%u ares_rc=%d instr=%u dmas=%u\n",
                    s->pos,layer,h,rc,instructions,dmas);
            return false;
        }
        for(unsigned d=0;d<E_HD;d++) {
            int64_t half0=0,half1=0;
            for(unsigned t=0;t<128;t++) {
                if (w[t]<0 || w[t]>32767 || w[t+128]<0 || w[t+128]>32767) return false;
                half0+=(int32_t)v[t*E_HD+d]*w[t];
                half1+=(int32_t)v[(t+128)*E_HD+d]*w[t+128];
            }
            int64_t exact=half0+half1;
            if(exact<INT32_MIN || exact>INT32_MAX || got[d]!=(int32_t)exact ||
               dots[h*E_HD+d]!=got[d]) {
                fprintf(stderr,"G3_VSUM_FAIL pos=%u layer=%u head=%u dim=%u C=%lld Ares=%ld host=%ld\n",
                        s->pos,layer,h,d,(long long)exact,(long)got[d],(long)dots[h*E_HD+d]);
                return false;
            }
            g3_probe_hash=(g3_probe_hash ^ (uint32_t)got[d])*16777619u;
            g3_probe_elements++;
        }
        g3_probe_heads++;
        g3_probe_tokens[index]++;
        g3_probe_instructions+=instructions;
        g3_probe_dmas+=dmas;
    }
    return true;
}
static int g3_probe_finalize(void) {
    for(unsigned p=0;p<g3_probe_limit;p++) {
        if(g3_probe_tokens[p]!=E_NH*E_LAYERS*X5V6_R) {
            fprintf(stderr,"G3_VSUM_FAIL token=%u expected=%u actual=%u\n",
                    p,E_NH*E_LAYERS*X5V6_R,g3_probe_tokens[p]);
            return 0;
        }
    }
    fprintf(stderr,"G3_VSUM_ARES_PASS tokens=%u heads=%llu elements=%llu instructions=%llu dmas=%llu fnv=%08x\n",
            g3_probe_limit,g3_probe_heads,g3_probe_elements,g3_probe_instructions,g3_probe_dmas,g3_probe_hash);
    return 1;
}
