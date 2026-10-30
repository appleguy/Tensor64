#ifndef T64_STP_CPU_CONTRACT_H
#define T64_STP_CPU_CONTRACT_H
#include <stdint.h>
#include <string.h>
/* Resource-envelope synthetic trace, not a trained or numerically complete LM.
 * 384-wide CPU state, real 256-slot/64-dim int8 K/V, 6 queries, 4-way router.
 * Linear positive integer attention weights replace softmax deliberately. */
enum { STP_D=384, STP_CTX=256, STP_HD=64, STP_ATTN=5, STP_REPS=3 };
typedef struct {
    int16_t query[STP_D]; int32_t recurrent[768];
    int8_t key[STP_ATTN][STP_CTX][STP_HD];
    int8_t value[STP_ATTN][STP_CTX][STP_HD];
    int32_t scores[STP_CTX]; uint32_t digest,seed;
} stp_cpu;
static uint32_t stp_mix(uint32_t h,uint32_t v) {
    for(int s=24;s>=0;s-=8) h=(h^((v>>s)&255u))*16777619u;
    return h;
}
static void stp_init(stp_cpu *s,unsigned rep) {
    s->seed=rep;s->digest=2166136261u;
    for(unsigned j=0;j<384;j++)s->query[j]=(int16_t)((int)((j*7+rep*3)%16)-8);
    for(unsigned j=0;j<768;j++)s->recurrent[j]=(int32_t)((j*13+rep*11)&255u)-128;
    for(unsigned a=0;a<5;a++)for(unsigned p=0;p<256;p++)for(unsigned j=0;j<64;j++) {
        s->key[a][p][j]=(int8_t)((int)((p*3+j*5+a+rep)%16)-8);
        s->value[a][p][j]=(int8_t)((int)((p*7+j*3+2*a+rep)%16)-8);
    }
}
static unsigned stp_route(const stp_cpu *s,unsigned layer) {
    int32_t best=-2147483647;unsigned chosen=0;
    for(unsigned e=0;e<4;e++) {
        int32_t score=0;for(unsigned j=0;j<384;j++)
            score+=s->query[j]*((int)((e*13+j*7+layer)%15)-7);
        if(score>best){best=score;chosen=e;}
    }
    return chosen;
}
static void stp_post(stp_cpu *s,unsigned layer,uint32_t output_digest) {
    s->digest=stp_mix(s->digest,output_digest);
    for(unsigned j=0;j<384;j++)s->query[j]=(int16_t)((int)((output_digest>>(j&15))&15u)-8);
    if((layer&3u)!=3u) {
        for(unsigned j=0;j<768;j++)
            s->recurrent[j]=(int32_t)((3u*(uint32_t)s->recurrent[j]+(uint32_t)s->query[j%384])&1023u)-512;
    } else {
        unsigned a=layer/4,slot=(s->seed*7+layer)&255u;
        for(unsigned h=0;h<6;h++) {
            int32_t denom=0;
            for(unsigned p=0;p<256;p++) {
                int32_t dot=0;for(unsigned j=0;j<64;j++)dot+=s->query[h*64+j]*s->key[a][p][j];
                s->scores[p]=(int32_t)((uint32_t)dot&255u)+1;denom+=s->scores[p];
            }
            for(unsigned j=0;j<64;j++) {
                int32_t val=0;for(unsigned p=0;p<256;p++)val+=s->scores[p]*s->value[a][p][j];
                s->query[h*64+j]=(int16_t)(val/denom);
            }
        }
        for(unsigned j=0;j<64;j++){
            s->key[a][slot][j]=(int8_t)s->query[j];
            s->value[a][slot][j]=(int8_t)s->query[64+j];
        }
    }
}
static uint32_t stp_result(const stp_cpu *s) {
    uint32_t h=s->digest;
    for(unsigned j=0;j<384;j++)h=stp_mix(h,(uint32_t)(int32_t)s->query[j]);
    for(unsigned j=0;j<768;j++)h=stp_mix(h,(uint32_t)s->recurrent[j]);
    for(unsigned a=0;a<5;a++)for(unsigned p=0;p<256;p++)for(unsigned j=0;j<64;j++){
        h=(h^(uint8_t)s->key[a][p][j])*16777619u;
        h=(h^(uint8_t)s->value[a][p][j])*16777619u;
    }
    return h;
}
static unsigned stp_share(unsigned total,unsigned layers,unsigned layer){return total/layers+(layer<total%layers);}
#endif
