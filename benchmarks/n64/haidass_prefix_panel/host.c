#include "panel.h"

int main(void)
{
    if(prepare_host())return 1;
    uint8_t p[PANEL_BYTES],used[PANEL_BYTES]={0};
    /* Direct producer writes a row at a time, without a transpose pass.
       Compare even the sum and ordering of every block to the old row. */
    for(unsigned row=0;row<4;row++)for(unsigned k=0;k<8;k++){
        unsigned start=panel_offset(row,k);
        int sum=0;
        for(unsigned i=0;i<64;i++){
            int input_value=input(row,k*64+i);
            sum+=input_value;
            put16(p+start+i*2,(uint16_t)input_value);
            used[start+i*2]++;used[start+i*2+1]++;
        }
        const uint8_t *s=sums[row]+4*k;
        if(sum!=signed32(s,s+2))return 2;
    }
    for(unsigned i=0;i<PANEL_BYTES;i++)if(used[i]!=1)return 3;
    for(unsigned k=0;k<8;k++)for(unsigned row=0;row<4;row++)
        if(memcmp(p+512*k+128*row,activation[row]+128*k,128))return 4;
    printf("HPN,HOST_PANEL,bytes=%u,requests=%u/%u/%u/%u,bad=0\n",
            PANEL_BYTES,descriptor_count(0),descriptor_count(1),descriptor_count(2),descriptor_count(3));
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.92 */
