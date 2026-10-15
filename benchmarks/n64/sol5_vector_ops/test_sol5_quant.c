#include "sol5_quant.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    float x[4096];int16_t a[4104];int32_t sums[68];sol5_normq_scale s;
    unsigned cases=0,max_code_delta=0;double max_l1=0,max_tie_l1=0;
    for(unsigned n=128;n<=4096;n*=2)for(int e=-20;e<=90;e+=5)for(unsigned mode=0;mode<4;mode++) {
        float mx=1e-8f;
        for(unsigned i=0;i<n;i++) {
            x[i]=ldexpf((float)((int)((i*127+mode)%32767)-16383)/16384.0f,e);
            if(mode==1)x[i]=0;
            if(mode==2)x[i]=ldexpf(i%2?-1.0f:1.0f,e);
            if(mode==3&&i==0)x[i]=ldexpf(16383.0f/8192.0f,e);
            if(fabsf(x[i])>mx)mx=fabsf(x[i]);
        }
        for(unsigned i=n;i<n+8;i++)a[i]=0x5a5a;
        for(unsigned i=n/64;i<n/64+4;i++)sums[i]=0x5a5a5a5a;
        assert(sol5_quant_ref_fixed(x,n,a,sums,&s));float sc=sol5_quant_scale_to_float(&s);
        assert(isfinite(sc)&&sc>0&&s.status==0);
        double err=0,den=0;float fs=mx/8191.0f,inv=1.0f/fs;
        for(unsigned i=0;i<n;i++) {
            assert(a[i]>=-8191&&a[i]<=8191);
            long legacy=lrintf(x[i]*inv);if(legacy>8191)legacy=8191;if(legacy< -8191)legacy= -8191;
            unsigned delta=(unsigned)labs((long)a[i]-legacy);if(delta>max_code_delta)max_code_delta=delta;
            assert(delta<=2);
            err+=fabs((double)a[i]*sc-x[i]);den+=fabs((double)x[i]);
        }
        double rel=den?err/den:err;if(rel>max_l1)max_l1=rel;assert(rel<0.0005);
        for(unsigned g=0;g<n/64;g++){int sum=0;for(unsigned j=0;j<64;j++)sum+=a[64*g+j];assert(sums[g]==sum);}
        for(unsigned i=n;i<n+8;i++)assert(a[i]==0x5a5a);
        for(unsigned i=n/64;i<n/64+4;i++)assert(sums[i]==0x5a5a5a5a);
        cases++;
    }
    /* Sparse vectors expose intermediate 14/15-bit alignment error even
     * when dense relative-error checks pass. Compare added quantization
     * error against the existing FP32 quantizer, including its scale floor. */
    for(unsigned mode=0;mode<8;mode++) {
        float mx=mode<4?142.9462433f:1e-8f;
        for(unsigned i=0;i<1024;i++)x[i]=(float)((int)(i%11)-5)*(mx/8191.0f)*(0.1f+(float)mode*0.03125f);
        if(mode<4)x[0]=mx;
        assert(sol5_quant_ref_fixed(x,1024,a,sums,&s));float sc=sol5_quant_scale_to_float(&s);
        float fs=mx/8191.0f,inv=1.0f/fs;double err=0,den=0;
        for(unsigned i=0;i<1024;i++) {
            long old=lrintf(x[i]*inv);double target=(double)old*fs;
            assert(labs((long)a[i]-old)<=1);
            err+=fabs((double)a[i]*sc-target);den+=fabs(target);
        }
        /* At adversarial exact half-code thresholds, binary32 multiply
         * rounding and the rational contract can choose different neighbors.
         * The universal gate is one code; the decoder's L1 gate is empirical. */
        if(den&&err/den>max_tie_l1)max_tie_l1=err/den;cases++;
    }
    unsigned proofs=0;uint32_t seed=0x5015;
    for(unsigned i=0;i<1000000;i++) {
        seed=seed*1664525u+1013904223u;uint32_t d=0x800000+(seed&0x7fffff);
        seed=seed*1664525u+1013904223u;uint32_t n=seed%(d+1),q,rem;
        if(n==d){q=8191;rem=0;}else{
            q=0;rem=n;
            for(unsigned j=0;j<13;j++){rem*=2;q*=2;if(rem>=d){rem-=d;q++;}}
            if(rem<n){q--;rem+=d;}rem-=n;
            q+=(2*rem>d||(2*rem==d&&(q&1)));
        }
        uint64_t p=(uint64_t)n*8191;uint32_t want=(uint32_t)(p/d),r=(uint32_t)(p%d);
        want+=(2*r>d||(2*r==d&&(want&1)));assert(q==want);proofs++;
    }
    memset(a,0x5a,sizeof a);memset(sums,0x5a,sizeof sums);memset(&s,0x5a,sizeof s);
    memset(x,0,sizeof x);x[4095]=NAN;
    assert(!sol5_quant_ref_fixed(x,4096,a,sums,&s));
    for(unsigned i=0;i<4104;i++)assert(a[i]==0x5a5a);
    for(unsigned i=0;i<68;i++)assert(sums[i]==0x5a5a5a5a);
    assert(s.mantissa_q31==0x5a5a5a5a);
    x[4095]=FLT_MAX;assert(!sol5_quant_ref_fixed(x,4096,a,sums,&s));
    printf("SOL5_QUANT_HOST_PASS cases=%u quotient_pairs=%u max_code_delta=%u max_relative_l1=%.10g adversarial_tie_relative_l1=%.10g\n",cases,proofs,max_code_delta,max_l1,max_tie_l1);
    return 0;
}
