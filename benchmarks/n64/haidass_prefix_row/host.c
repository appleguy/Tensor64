#include "payload.h"
/* The same operand bytes are required at both placements, independent
   of whether PI runs. Validate every alias and guard on the host. */
int main(void)
{
    if(check_wide() || panel[0].base!=CURRENT || payload(panel)!=BYTES) return 1;
    const unsigned base[]={ROW_A,ROW_B};
    for(unsigned k=0;k<2;k++)for(unsigned i=0;i<4;i++){
        unsigned row=base[k]+i*PITCH;
        unsigned out=row+6400,act=out+13312,sum=act+1024;
        if(out-GUARD<row || out+896+GUARD>act-GUARD || sum+32+GUARD>row+PITCH)return 2;
        if((act|sum|out)&15u)return 3;
        if(out-GUARD< NEXT+PI_BYTES+GUARD && sum+32+GUARD>CURRENT-GUARD)return 4;
    }
    FILE *f=fopen("obj/carrier.bin","wb");
    if(!f || fseek(f,ROM_AT-CARRIER_AT,SEEK_SET))return 5;
    for(unsigned i=0;i<PI_BYTES;i++){
        uint8_t b=sample_byte(i);
        if(b==0xa5 || fputc(b,f)==EOF)return 6;
    }
    if(fclose(f))return 7;
    printf("HPR,HOST_MAP,rows=8,alt_act=%u,alt_sums=%u,alt_out=%u,rom=%u,pi_bytes=%u,next=%u\n",
           ALT_ACT,ALT_SUM,ALT_OUT,ROM_AT,PI_BYTES,NEXT);
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.89 */
