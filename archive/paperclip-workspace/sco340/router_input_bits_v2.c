/* HOST-only experimental exact binary32-to-Q8.24 router preprocessing. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define N 5
#define LIMIT (UINT32_C(16) << 24)
typedef struct { uint64_t w[N]; } big;
static big magnitude(uint32_t b) {
    big v = {{0}}; unsigned e = (b >> 23) & 255, shift = e ? e - 1 : 0;
    uint64_t m = (b & 0x7fffff) | (e ? 0x800000 : 0);
    unsigned i = shift / 64, s = shift % 64;
    v.w[i] |= m << s;
    if (s && i + 1 < N) v.w[i+1] |= m >> (64-s);
    return v;
}
static big add(big a, big b) {
    uint64_t carry=0;
    for (int i=0; i<N; ++i) { uint64_t x=a.w[i]+b.w[i], c=x<a.w[i]; uint64_t y=x+carry; carry=c|(y<x); a.w[i]=y; }
    return a;
}
static big sub(big a, big b) {
    uint64_t borrow=0;
    for (int i=0; i<N; ++i) { uint64_t x=a.w[i]-b.w[i], c=a.w[i]<b.w[i]; uint64_t y=x-borrow; borrow=c|(x<borrow); a.w[i]=y; }
    return a;
}
static int sign(uint32_t b) { return (b >> 31) && (b & 0x7fffffff); }
static int greater(uint32_t a, uint32_t b) {
    int sa=sign(a), sb=sign(b); uint32_t ma=a&0x7fffffff, mb=b&0x7fffffff;
    if (sa!=sb) return sb;
    return sa ? ma<mb : ma>mb;
}
/* Inputs are bit patterns. Outputs remain untouched on error. */
int router_input_bits(const uint32_t *bits, size_t count, size_t *winner, uint32_t *deltas) {
    uint32_t temp[16]; size_t win=0;
    if (!bits || !winner || !deltas || !count || count>16) return -1;
    for (size_t i=0;i<count;++i) { if (((bits[i]>>23)&255)==255) return -1; if (greater(bits[i],bits[win])) win=i; }
    big m=magnitude(bits[win]);
    for (size_t i=0;i<count;++i) {
        big x=magnitude(bits[i]), d;
        if (sign(bits[win]) != sign(bits[i])) d=add(m,x);
        else if (sign(bits[win])) d=sub(x,m);
        else d=sub(m,x);
        /* Magnitudes are in units of 2^-149; Q24 requires shift 125. */
        if (d.w[4] || d.w[3] || d.w[2] >= (UINT64_C(1)<<25)) { temp[i]=LIMIT; continue; }
        uint64_t q=(d.w[1]>>61) | (d.w[2]<<3);
        uint64_t half=UINT64_C(1)<<60, rem=d.w[1] & ((UINT64_C(1)<<61)-1);
        if (rem>half || (rem==half && (d.w[0] || (q&1)))) ++q;
        temp[i]=q>=LIMIT ? LIMIT : (uint32_t)q;
    }
    *winner=win; memcpy(deltas,temp,count*sizeof(*temp)); return 0;
}
