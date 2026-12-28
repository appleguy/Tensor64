#include "fixture.h"

static unsigned be(const uint8_t *b){return b[0]*256u+b[1];}
static int32_t signed32(const uint8_t *hi,const uint8_t *lo){
    return (int32_t)((be(hi)<<16)|be(lo));
}

int main(void)
{
    for(unsigned s=0;s<SHAPES;s++){
        const geometry *g=panel+s;
        if(!fixture(g)) return 2;
        unsigned errors=0,words=0,groups=g->groups;
        int64_t peak=0;
        for(unsigned p=0;p<ROWS;p++)for(unsigned r=0;r<32*g->strips;r++){
            int64_t acc=0;
            for(unsigned k=0;k<groups;k++){
                const uint8_t *sum=sums[p]+4*k;
                int64_t dot=-8LL*signed32(sum,sum+2);
                unsigned idx=k*g->strips+r/32;
                for(unsigned i=0;i<64;i++){
                    const uint8_t *q=carrier+1024*idx+256*(r/8%4)+16*(i/4)+2*(r%8);
                    int w=(be(q)>>(4*(i%4)))&15;
                    dot+=w*(int16_t)be(activation[p]+128*k+2*i);
                }
                acc+=(dot*be(carrier+codes(g)+8*idx+2*(r/8%4)))>>9;
                int64_t magnitude=acc<0?-acc:acc;
                if(magnitude>peak)peak=magnitude;
            }
            const uint8_t *lo=answers[p]+32*(r/8)+2*(r%8);
            words++;
            errors+=acc!=signed32(lo+16,lo);
        }
        printf("HAF,HOST,shape=%c,words=%u,bytes=%u,sp_bytes=%u,requests=%u,peak=%lld,bad=%u\n",
               g->tag,words,payload(g),sp_bytes(g),requests(g),(long long)peak,errors);
        if(errors || peak>INT32_MAX)return 1;
    }
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.67 */
