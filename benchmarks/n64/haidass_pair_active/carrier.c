/* The host constructs the original ROM asset and validates both global
 * output-row ranges with the signed HAF and transposed HRP references. */
int main(void)
{
    FILE *out=fopen("obj/carrier.bin","wb");
    if(!out)return 1;
    unsigned previous=CARRIER_AT;
    for(unsigned i=0;i<SITES;i++){
        const location *q=sites+i;
        first_row=q->slab*224;
        if(!valid_location(q)||q->cart<previous||verify_pair())return 2;
        if(fseek(out,q->cart-CARRIER_AT,SEEK_SET))return 3;
        for(unsigned j=0;j<q->bytes;j++){
            uint8_t byte=expected_byte(i,j);
            if(byte==0xa5||fputc(byte,out)==EOF)return 4;
        }
        previous=q->cart+q->bytes;
        printf("HRA,HOST,site=%u,slab=%u,first=%u,weight=%u,output=%u,cart=%u,dest=%u,bytes=%u\n",
               i,q->slab,first_row,q->dram,q->out,q->cart,q->dest,q->bytes);
    }
    return fclose(out)?5:0;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.130 */
