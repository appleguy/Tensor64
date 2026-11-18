/* Standalone host reference: dense INT3 planes + BE Q0.15 scale per 8x64 tile.
 * Not a deployed kernel. The input is already quantized to signed Q13. */
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

static int dimensions(size_t bytes, unsigned rows, unsigned cols, size_t *ntiles) {
    if (!rows || !cols || rows % 8 || cols % 64 ||
        (size_t)(rows/8) > SIZE_MAX/(cols/64)) return 0;
    *ntiles=(size_t)(rows/8)*(cols/64);
    return *ntiles<=SIZE_MAX/194 && bytes==*ntiles*194;
}

static unsigned scale(const uint8_t *scales, size_t ti) {
    return ((unsigned)scales[2*ti]<<8)|scales[2*ti+1];
}

static int code(const uint8_t *tile, unsigned r, unsigned c) {
    const uint8_t *group=tile+(c/8)*24+r;
    unsigned shift=7-(c%8);
    return (int)(((group[0]>>shift)&1) | (((group[8]>>shift)&1)<<1) |
                 (((group[16]>>shift)&1)<<2))-4;
}

int t64_i3_q15_decode(const uint8_t *blob, size_t bytes, unsigned rows, unsigned cols,
                      int8_t *codes, uint16_t *scales) {
    size_t tiles;
    if (!blob || !codes || !scales || !dimensions(bytes,rows,cols,&tiles)) return 0;
    if (tiles>SIZE_MAX/512) return 0;
    const uint8_t *stored=blob+192*tiles;
    for (size_t i=0;i<tiles;i++) {
        unsigned s=scale(stored,i);
        if (s<1 || s>32767) return 0;
        scales[i]=(uint16_t)s;
        for (unsigned r=0;r<8;r++)
            for (unsigned c=0;c<64;c++) codes[i*512+r*64+c]=(int8_t)code(blob+192*i,r,c);
    }
    return 1;
}

int t64_i3_q15_gemv(const uint8_t *blob, size_t bytes, unsigned rows, unsigned cols,
                    const int16_t *activation, int32_t *out) {
    size_t tiles;
    if (!blob || !activation || !out || !dimensions(bytes,rows,cols,&tiles)) return 0;
    const uint8_t *stored=blob+192*tiles;
    for (unsigned c=0;c<cols;c++) if (activation[c]<-8191 || activation[c]>8191) return 0;
    for (unsigned r=0;r<rows;r++) {
        int64_t sum=0;
        for (unsigned cg=0;cg<cols/64;cg++) {
            const size_t ti=(size_t)cg*(rows/8)+r/8;
            const unsigned s=scale(stored,ti);
            if (s<1 || s>32767) return 0;
            int32_t dot=0;
            for (unsigned c=0;c<64;c++) dot+=activation[64*cg+c]*code(blob+192*ti,r%8,c);
            const int64_t x=(int64_t)dot*s;
            sum+=x/512 - (x<0 && x%512!=0);
        }
        if (sum<INT32_MIN || sum>INT32_MAX) return 0;
        out[r]=(int32_t)sum;
    }
    return 1;
}
