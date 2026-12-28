#include "fixture.h"
static uint16_t rd16(const uint8_t *p){return (uint16_t)(p[0]*256u+p[1]);}
static uint32_t rd32(const uint8_t *p){return (uint32_t)rd16(p)*65536u+rd16(p+2);}

int main(void)
{
    make_fixture();
    unsigned errors=0;
    for(unsigned p=0;p<ROWS;p++)for(unsigned r=0;r<CHANNELS;r++){
        int64_t result=0;
        for(unsigned g=0;g<GROUPS;g++){
            const unsigned q=2*g+r/32;
            const uint8_t *block=carrier+q*1024+(r%32)/8*256+r%8*2;
            int64_t dot=-8LL*(int32_t)rd32(sums[p]+4*g);
            for(unsigned k=0;k<64;k++){
                int v=(int16_t)rd16(activation[p]+128*g+2*k);
                dot+=v*(int)((rd16(block+(k/4)*16)>>(4*(k%4)))&15);
            }
            result+=(dot*rd16(carrier+CODE_BYTES+8*q+2*((r/8)%4)))>>9;
        }
        unsigned i=r/8*32+(r%8)*2;
        errors+=result!=(int32_t)((uint32_t)rd16(answers[p]+i+16)<<16|rd16(answers[p]+i));
    }
    printf("HAC,HOST,outputs=%u,bytes=%u,bad=%u\n",ROWS*CHANNELS,BYTES,errors);
    if(errors) return 1;
    FILE *out=fopen("obj/carrier.bin","wb");
    if(!out || fseek(out,ROM_AT-CARRIER_AT,SEEK_SET) ||
       fwrite(carrier,1,BYTES,out)!=BYTES || fclose(out)) return 2;
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.58 */
