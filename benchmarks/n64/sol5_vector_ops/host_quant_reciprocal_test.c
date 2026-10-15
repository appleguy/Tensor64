/* Exhaustive host arithmetic proof; physical RSP parity remains a separate gate. */
#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint64_t checks=0;
    for(uint32_t d=1; d<=32767; d++) {
        uint32_t r=(uint32_t)(UINT64_C(2147483648)/d);
        uint32_t rem=1,constructed=0;
        if(d==1) {rem=0;constructed=1;}
        for(unsigned bit=0; bit<31; bit++) {
            rem<<=1;constructed<<=1;
            if(rem>=d) {rem-=d;constructed|=1;}
        }
        if(r!=constructed) {printf("R FAIL d=%u got=%u ref=%u\n",d,constructed,r);return 1;}
        for(uint32_t n=0; n<=d; n++) {
            /* VMUDL unsigned low; VMADM signed n * unsigned Rhi. */
            uint32_t p=((n*(r&65535))>>16)+n*(r>>16);
            if(p>32767)p=32767;
            uint32_t q=(p*16382)>>16; /* VMUDM, unclamped signed VD. */
            uint32_t numerator=n*8191;
            uint32_t residual=(numerator-((q*d)&65535))&65535;
            uint32_t true_residual=numerator-q*d;
            if(true_residual>=65536||residual!=true_residual) {printf("RESIDUAL FAIL n=%u d=%u got=%u ref=%u\n",n,d,residual,true_residual);return 1;}
            if(residual>=d) {residual-=d;q++;}
            if(residual*2>d||(residual*2==d&&(q&1)))q++;
            uint32_t ref=numerator/d,rr=numerator%d;
            if(rr*2>d||(rr*2==d&&(ref&1)))ref++;
            if(q!=ref) {
                printf("FAIL n=%u d=%u got=%u ref=%u\n",n,d,q,ref);
                return 1;
            }
            checks++;
        }
    }
    printf("HOST-CHECK exact norm reciprocal: %llu pairs passed\n",
           (unsigned long long)checks);
    return 0;
}
