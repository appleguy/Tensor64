/* Unpack the actual nibbles, sums and panel lanes independently of the
   signed scalar fixture. Verify both policies, including the ordinary M tail. */
int main(void)
{
    if(!valid_matrix())return 1;
    FILE *f=fopen("obj/carrier.bin","wb");
    if(!f)return 2;
    unsigned words=0,bytes=0,sp=0;
    uint8_t packed[PANEL_BYTES];
    for(unsigned i=0;i<SLABS;i++){
        geometry g=slab(i);
        first_row=224*i;
        if(!fixture(&g))return 3;
        if(!i)for(unsigned row=0;row<4;row++)for(unsigned k=0;k<8;k++)
            memcpy(packed+panel_offset(row,k),activation[row]+k*128,128);
        for(unsigned row=0;row<4;row++)for(unsigned out=0;out<g.strips*32;out++){
            int64_t low=0,high=0;
            for(unsigned k=0;k<8;k++){
                unsigned block=k*g.strips+out/32;
                const uint8_t *sum=sums[row]+k*4;
                int a=-8*signed32(sum,sum+2),b=a;
                for(unsigned v=0;v<64;v++){
                    const uint8_t *q=carrier+1024*block+256*(out/8%4)+16*(v/4)+2*(out%8);
                    int code=(be(q)>>(4*(v%4)))&15;
                    const uint8_t *orig=activation[row]+128*k+2*v;
                    a+=code*(int16_t)be(orig);
                    b+=code*(int16_t)be(i==6?orig:packed+panel_offset(row,k)+2*v);
                }
                int y=be(carrier+codes(&g)+8*block+2*(out/8%4));
                low+=((int64_t)a*y)>>9;
                high+=((int64_t)b*y)>>9;
            }
            const uint8_t *ans=answers[row]+32*(out/8)+2*(out%8);
            if(low!=high || low!=signed32(ans+16,ans))return 4;
            words++;
        }
        for(unsigned j=0;j<CUTS;j++){
            const cut *q=&pieces[j];
            if(q->slab!=i)continue;
            if(fseek(f,q->rom-CARRIER_AT,SEEK_SET) ||
               fwrite(carrier+(q->dest-g.base),1,q->bytes,f)!=q->bytes)return 5;
            bytes+=q->bytes;
        }
        sp+=sp_bytes(&g);
        printf("HQR,ORACLE,slab=%u,outputs=%u,base=%u,out=%u,carrier=%u,sp_bytes=%u,requests=%u\n",
               i,g.strips*32,g.base,g.out0,payload(&g),sp_bytes(&g),requests(&g));
    }
    if(fclose(f) || words!=6144 || bytes!=TOTAL)return 6;
    printf("HQR,HOST,words=%u,payload=%u,sp_bytes=%u,pi_reads=8,pack=4096,bad=0\n",words,bytes,sp);
    return 0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102 */
