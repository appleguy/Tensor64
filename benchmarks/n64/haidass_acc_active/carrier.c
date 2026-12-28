#include "payload.h"

int main(void)
{
    if(check_wide() || panel[0].base!=CURRENT || payload(panel)!=BYTES)
        return 1;
    FILE *stream=fopen("obj/carrier.bin","wb");
    if(!stream || fseek(stream,ROM_AT-CARRIER_AT,SEEK_SET))return 2;
    for(unsigned i=0;i<BYTES;i++){
        uint8_t byte=sample_byte(i);
        if(byte==0xa5 || fputc(byte,stream)==EOF)return 3;
    }
    if(fclose(stream))return 4;
    printf("HAP,PAYLOAD,rom=%u,bytes=%u,next=%u\n",ROM_AT,BYTES,NEXT);
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.75 */
