#include "layout.h"

/* Independent packed decoder for the exact one-row batch and Q6 prefix. */
static int check_packet(void)
{
    for(unsigned r=0;r<WORDS;r++){
        int64_t value=0;
        for(unsigned g=0;g<8;g++){
            int32_t dot=0, sum=0;
            unsigned tile=g*7+r/32, j=(r/8)%4;
            const uint8_t *code=carrier+1024*tile+256*j+2*(r%8);
            for(unsigned c=0;c<64;c++){
                int x=(int16_t)u16(activation[ROW]+128*g+2*c);
                sum+=x;
                dot+=x*((u16(code+16*(c/4))>>(4*(c%4)))&15);
            }
            const uint8_t *s=sums[ROW]+4*g;
            if((uint32_t)sum!=(((uint32_t)u16(s)<<16)|u16(s+2)))return 1;
            int64_t y=(int64_t)(dot-8*sum)*u16(carrier+57344+8*tile+2*j);
            value+=y>=0?y/512:-((-y+511)/512);
            if(value<INT32_MIN || value>INT32_MAX)return 2;
        }
        if((uint32_t)value!=expected(r))return 3;
    }
    return 0;
}

int main(void)
{
    if(!data_ok() || check_packet() || strncmp(arms,"cs",2))return 1;
    for(unsigned i=2;i<GROUP;i+=4)if(strncmp(arms+i,"cssc",4))return 1;
    FILE *f=fopen("obj/carrier.bin","wb");
    if(!f)return 2;
    for(unsigned p=0;p<2;p++){
        if(fseek(f,pieces[p][0].cart-CARRIER-GUARD,SEEK_SET))return 3;
        for(unsigned i=0;i<BYTES+2*GUARD;i++){
            unsigned b=i<GUARD||i>=GUARD+BYTES ? 0xa5 : byte_at(i-GUARD);
            if((i>=GUARD && i<GUARD+BYTES && b==0xa5) || fputc(b,f)==EOF)return 4;
        }
    }
    if(fclose(f))return 5;
    printf("HPI,HOST,words=224,bytes=57792,reader=3,pools=2,errors=0\n");
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203 */
