/* Check the exclusive bank-to-carrier bounds, the corrected panel and
 * integer projection against both HAF and the returned row-major bytes. */
int main(void)
{
    if(check_wide() || panel->base!=CURRENT || payload(panel)!=BYTES)return 1;
    make_reference();
    unsigned errors=0,words=0;
    for(unsigned p=0;p<ROWS;p++){
        unsigned row=row_at(p);
        if(row<ROW0 || row+SUMS+32+GUARD>panel_at(p/4)-GUARD)return 2;
        for(unsigned r=0;r<224;r++){
            int64_t total=0;
            for(unsigned k=0;k<8;k++){
                const uint8_t *bias=paired_reference+8192+32*k+2*p;
                const uint8_t *block=carrier+1024*(7*k+r/32);
                int64_t x=signed32(bias+16,bias);
                for(unsigned z=0;z<16;z++){
                    unsigned code=be(block+256*(r/8%4)+16*z+2*(r%8));
                    for(unsigned h=0;h<4;h++){
                        int a=(int16_t)be(paired_reference+1024*k+16*(4*z+h)+2*p);
                        x+=a*(int)((code>>(4*h))&15);
                    }
                }
                unsigned s=be(carrier+57344+8*(7*k+r/32)+2*(r/8%4));
                total+=(x*s)>>9;
                if(total<INT32_MIN || total>INT32_MAX)return 3;
            }
            const uint8_t *ref=answers[p]+32*(r/8)+2*(r%8);
            errors+=total!=signed32(ref+16,ref);
            ++words;
        }
        for(unsigned j=0;j<p;j++)
            if(!memcmp(answers[j],answers[p],PER_ROW))return 4;
    }
    printf("HRP,HOST,arms=%s,paired=%u,words=%u,bytes=%u,errors=%u\n",
           sequence,PAIR_BYTES,words,BYTES,errors);
    return errors?5:0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116 */
