/* HOST experiment: exact Q0.30 to binary32 bits; no hardware claim. */
#include <stdint.h>
#include <stddef.h>
int router_input_bits(const uint32_t *, size_t, size_t *, uint32_t *);
int router_q30_core(const uint32_t *, size_t, size_t, uint32_t *);
static uint32_t q30_to_bits(uint32_t q) {
    unsigned p=0; uint32_t n=q;
    while (n >>= 1) ++p;
    if (p<=23) return ((p + 97) << 23) | ((q << (23-p)) & 0x7fffff);
    unsigned s=p-23; uint32_t sig=q>>s, rem=q&((UINT32_C(1)<<s)-1), half=UINT32_C(1)<<(s-1);
    if (rem>half || (rem==half && (sig&1))) ++sig;
    if (sig==(UINT32_C(1)<<24)) { sig>>=1; ++p; }
    return ((p + 97) << 23) | (sig & 0x7fffff);
}
int router_gate_bits(const uint32_t *input, size_t count, size_t *winner, uint32_t *gate_bits) {
    uint32_t d[16], gate; size_t w;
    if (!winner || !gate_bits || router_input_bits(input,count,&w,d) || router_q30_core(d,count,w,&gate)) return -1;
    /* The core guarantees gate in [2^26, 2^30] for 1..16 terms. */
    *winner=w; *gate_bits=q30_to_bits(gate); return 0;
}
