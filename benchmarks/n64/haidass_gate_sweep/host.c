/* Check both retained panel layouts against signed scalar output and
 * build the ROM carrier directly, with physical page phase on every cut. */
static int compare(const geometry *g,unsigned strip_base)
{
    for(unsigned p=0;p<ROWS;p++)for(unsigned r=0;r<32*g->strips;r++){
        int64_t four=0,eight=0;
        for(unsigned k=0;k<8;k++){
            const uint8_t *s=sums[p]+4*k;
            const uint8_t *bias=paired_reference+8192+32*k+2*p;
            int64_t a=-8*(int64_t)signed32(s,s+2), b=signed32(bias+16,bias);
            if(a!=b)return 1;
            unsigned block=k*g->strips+r/32;
            const uint8_t *base=carrier+1024*block+256*(r/8%4)+2*(r%8);
            for(unsigned i=0;i<64;i++){
                int nibble=(be(base+16*(i/4))>>(4*(i%4)))&15;
                int x=(int16_t)be(activation[p]+k*128+2*i);
                int y=(int16_t)be(paired_reference+1024*k+16*i+2*p);
                if(x!=y)return 2;
                a+=(int64_t)x*nibble;
                b+=(int64_t)y*nibble;
            }
            unsigned scale_word=be(carrier+codes(g)+8*block+2*(r/8%4));
            four+=(a*scale_word)>>9;
            eight+=(b*scale_word)>>9;
            if(four<INT32_MIN || four>INT32_MAX)return 3;
        }
        const uint8_t *out=answers[p]+32*(r/8)+2*(r%8);
        if(four!=signed32(out+16,out) || eight!=four)return 4;
    }
    printf("HGS,ORACLE,first=%u,outputs=%u,carrier=%u,words=%u,sp_bytes=%u,requests=%u\n",
           strip_base,g->strips*32,payload(g),g->strips*32*ROWS,sp_bytes(g),requests(g));
    return 0;
}

int main(void)
{
    if(!valid_sweep() || row_at(7)+PITCH>panel_at(0)-GUARD)return 1;
    FILE *f=fopen("obj/carrier.bin","wb");
    if(!f)return 2;
    make_reference();
    unsigned bytes=0,words=0;
    for(unsigned i=0;i<SLABS;i++){
        geometry g=slab(i);
        first_row=224*i;
        if(!fixture(&g)||compare(&g,first_row))return 3;
        words+=g.strips*32*ROWS;
        for(unsigned j=gate_piece[i];j<gate_piece[i+1];j++){
            const cut *q=pieces+j;
            if(fseek(f,q->rom-CARRIER_AT,SEEK_SET)||
               fwrite(carrier+(q->dest-g.base),1,q->bytes,f)!=q->bytes)return 4;
            bytes+=q->bytes;
        }
    }
    for(unsigned j=gate_piece[SLABS];j<CUTS;j++){
        const cut *q=pieces+j;
        if(fseek(f,q->rom-CARRIER_AT,SEEK_SET))return 5;
        for(unsigned i=0;i<q->bytes;i++)if(fputc(down_byte(j,i),f)==EOF)return 6;
        bytes+=q->bytes;
    }
    printf("HGS,HOST,arms=%s,words=%u,bytes=%u,errors=0\n",sequence,words,bytes);
    return fclose(f)||bytes!=TOTAL||words!=ROWS*OUTPUTS;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.147 */
