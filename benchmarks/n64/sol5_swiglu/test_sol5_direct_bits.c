#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t rne(uint32_t n,unsigned shift){
    uint32_t q=n>>shift,r=n&((1u<<shift)-1),h=1u<<(shift-1);
    return q+(r>h||(r==h&&(q&1)));
}
static uint32_t integer_float_bits(int32_t m,int e){
    if(!m)return 0;
    uint32_t a=m<0?(uint32_t)-m:(uint32_t)m,p=0,t=a;
    while((t>>=1))p++;
    uint32_t sig;
    if(p<=23)sig=a<<(23-p);
    else{sig=rne(a,p-23);if(sig==0x1000000){sig>>=1;p++;}}
    return (m<0?0x80000000:0)|((uint32_t)((int)p+e+127)<<23)|(sig&0x7fffff);
}
static void check(int32_t m,int e){
    float expected=(float)m*ldexpf(1.0f,e);uint32_t bits;memcpy(&bits,&expected,4);
    assert(integer_float_bits(m,e)==bits);
}
int main(void){
    assert(!fesetround(FE_TONEAREST));unsigned cases=0;uint32_t seed=0x5015;
    for(int e=-73;e<=-7;e++)for(unsigned p=0;p<=28;p++)for(int d=-3;d<=3;d++){
        int32_t m=(int32_t)(1u<<p)+d;
        if(m>=0&&m<=1<<28){check(m,e);check(-m,e);cases+=2;}
    }
    for(unsigned i=0;i<1000000;i++){
        seed=seed*1664525u+1013904223u;int32_t m=(int32_t)(seed&0x1fffffff)-(1<<28);
        seed=seed*1664525u+1013904223u;int e=-73+(int)(seed%67);
        check(m,e);cases++;
    }
    printf("SOL5_DIRECT_FLOAT_BITS_PASS cases=%u\n",cases);return 0;
}
