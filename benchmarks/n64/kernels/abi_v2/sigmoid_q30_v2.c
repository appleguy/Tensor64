/* HOST-only sigmoid candidate: router Q0.30 approximation, binary32 input/output bits. */
#include <stdint.h>
#include <stddef.h>
int router_input_bits(const uint32_t *, size_t, size_t *, uint32_t *);
int router_q30_core(const uint32_t *, size_t, size_t, uint32_t *);
static uint32_t to_bits(uint32_t q) {
    if (!q) return 0;
    unsigned p=0; uint32_t n=q;
    while (n >>= 1) ++p;
    if (p<=23) return ((p+97)<<23) | ((q<<(23-p))&0x7fffff);
    unsigned s=p-23; uint32_t sig=q>>s, rem=q&((UINT32_C(1)<<s)-1), half=UINT32_C(1)<<(s-1);
    if (rem>half || (rem==half && (sig&1))) ++sig;
    if (sig==(UINT32_C(1)<<24)) { sig>>=1; ++p; }
    return ((p+97)<<23) | (sig&0x7fffff);
}
int sigmoid_q30_bits(uint32_t z, uint32_t *out) {
    uint32_t input[2]={0,z}, d[2], q; size_t w;
    if (!out || router_input_bits(input,2,&w,d) || router_q30_core(d,2,w,&q)) return -1;
    /* Winner's probability is q; z is the other term when negative. */
    if (w==0) q=(UINT32_C(1)<<30)-q;
    *out=to_bits(q); return 0;
}
