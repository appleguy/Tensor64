/* Exhaustive scalar contract check for rsp_sol5_softmax_recip.S.
 * Host arithmetic is not physical validation of RSP instruction semantics. */
#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint64_t checks=0;
    for (uint32_t d=16384; d<=32767; d++) {
        uint32_t r=(uint32_t)(UINT64_C(2147483648)/d);
        uint32_t rem=1, constructed=0;
        for (unsigned bit=0; bit<31; bit++) {
            rem<<=1; constructed<<=1;
            if (rem>=d) { rem-=d; constructed|=1; }
        }
        if (r!=constructed) return 1;
        for (uint32_t n=0; n<=32767; n++) {
            /* Model VMUDL + VMADN, then the low product/remainder. */
            uint32_t q=((n*(r&65535))>>16)+n*(r>>16);
            uint32_t residual=((n<<15)-((q*d)&65535))&65535;
            if (residual>=d) { residual-=d; q++; }
            if (residual*2>=d) q++;
            uint32_t ref=((n<<15)+(d>>1))/d;
            if (q!=ref) {
                printf("FAIL n=%u d=%u got=%u ref=%u\n",n,d,q,ref);
                return 1;
            }
            checks++;
        }
    }
    printf("HOST-CHECK exact reciprocal ratio: %llu pairs passed\n",
           (unsigned long long)checks);
    return 0;
}
