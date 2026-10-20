/* SOL7 byte-pair INT4 layout, host C / adapter library.
 * A tile remains exactly 256 B for 8 rows x 64 columns.
 * Byte at tile*256 + pair*8 + lane = nibble(c_even) | nibble(c_odd)<<4.
 * Scales stay canonical and are not changed.
 * All output host contract integers remain exact and signed.
 */
#include <stdint.h>
#include <stddef.h>
#include <limits.h>
#include "sol7_layout.h"

static int32_t floor_div_65536(int32_t x) {
    if (x >= 0) return x / 65536;
    return -1 - ((-1 - x) / 65536);
}
static int16_t get_code(const uint8_t *p, unsigned rows, unsigned r, unsigned c) {
    size_t t=((size_t)(c/64))*(rows/8)+r/8;
    size_t off=t*256+((c%64)/4)*16+(r%8)*2;
    unsigned word=((unsigned)p[off]<<8)|p[off+1];
    return (int16_t)((word>>(4*(c%4)))&15);
}
int sol7_repack(uint8_t *dst, const uint8_t *src, unsigned rows, unsigned cols) {
    if (!dst || !src || !rows || !cols || rows%32 || cols%64) return 0;
    for (unsigned g=0;g<cols/64;g++)
        for (unsigned b=0;b<rows/8;b++)
            for (unsigned pair=0;pair<32;pair++)
                for (unsigned lane=0;lane<8;lane++) {
                    unsigned r=b*8+lane, c=g*64+pair*2;
                    uint8_t n0=(uint8_t)get_code(src,rows,r,c);
                    uint8_t n1=(uint8_t)get_code(src,rows,r,c+1);
                    dst[((size_t)g*(rows/8)+b)*256+pair*8+lane]=(uint8_t)(n0|(n1<<4));
                }
    return 1;
}
int sol7_byte_code(const uint8_t *dst, unsigned rows, unsigned r, unsigned c) {
    size_t t=((size_t)(c/64))*(rows/8)+r/8;
    uint8_t p=dst[t*256+((c%64)/2)*8+(r%8)];
    return ((c&1)?((p>>4)&15):(p&15))-8;
}
/* One 64-column group: 32 even activations and 32 split corrections.
 * T = (a_odd - 16*a_even)*128 = hi*65536 + lo.
 * Choose lo signed-centered: -32768 <= lo <= 32767.
 */
int sol7_preprocess_act(const int16_t *act, int16_t even[32],
                        int16_t hi[32], int16_t lo[32]) {
    if (!act || !even || !hi || !lo) return 0;
    for (unsigned i=0;i<32;i++) {
        int32_t a0=act[2*i], a1=act[2*i+1];
        if (a0 < -8191 || a0 > 8191 || a1 < -8191 || a1 > 8191) return 0;
        int32_t t=(a1-16*a0)*128;
        int32_t h=floor_div_65536(t+32768);
        int32_t l=t-h*65536;
        if (h < INT16_MIN || h>INT16_MAX || l<INT16_MIN || l>INT16_MAX) return 0;
        even[i]=(int16_t)a0;hi[i]=(int16_t)h;lo[i]=(int16_t)l;
    }
    return 1;
}
