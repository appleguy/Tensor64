/*
 * SOL7-B independent research: two-nibble-per-byte, eight-row SIMD packing and host oracle.
 * This file DOES NOT model actual RSP VSAR / carry/latency behavior.
 * It proves the proposed exact integer decomposition and packing.
 * Compile on Mac: cc -std=c11 -O2 -Wall -Wextra -Werror -o sol7_host host_repack_and_oracle.c
 * The canonical code bytes match rsp_int4_gemv_brief_v1.md.
 */
#include <assert.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = UINT32_C(0x71b71a93);
static uint32_t rnd(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}
static void require(int b, const char *what) {
    if (!b) { fprintf(stderr, "FAILED: %s\n", what); exit(1); }
}
static size_t nbytes(unsigned rows, unsigned cols) {
    require(rows && cols && rows % 32 == 0 && cols % 64 == 0, "shape");
    return (size_t)rows * cols / 2;
}
static size_t canonical_halfword(unsigned rows, unsigned r, unsigned c) {
    size_t t = (size_t)(c / 64) * (rows / 8) + r / 8;
    return t * 256 + ((c % 64) / 4) * 16 + (r % 8) * 2;
}
static int canonical_w(const uint8_t *codes, unsigned rows, unsigned r, unsigned c) {
    size_t p = canonical_halfword(rows, r, c);
    unsigned word = ((unsigned)codes[p] << 8) | codes[p + 1];
    return (int)((word >> (4 * (c % 4))) & 15u) - 8;
}
static void canonical_set_w(uint8_t *codes, unsigned rows, unsigned r,
                            unsigned c, int w) {
    require(w >= -8 && w <= 7, "INT4");
    size_t p = canonical_halfword(rows, r, c);
    unsigned word = ((unsigned)codes[p] << 8) | codes[p + 1];
    unsigned shift = 4 * (c % 4);
    word = (word & ~(15u << shift)) | ((unsigned)(w + 8) << shift);
    codes[p] = (uint8_t)(word >> 8);
    codes[p + 1] = (uint8_t)word;
}
static unsigned scale_get(const uint8_t *s, unsigned rows, unsigned r, unsigned g) {
    size_t t = (size_t)g * (rows / 8) + r / 8;
    return ((unsigned)s[2*t] << 8) | s[2*t + 1];
}
static void scale_set(uint8_t *s, unsigned rows, unsigned r, unsigned g, unsigned v) {
    require(v >= 1 && v <= 32767, "Q15 scale");
    size_t t = (size_t)g * (rows / 8) + r / 8;
    s[2*t] = (uint8_t)(v >> 8);
    s[2*t + 1] = (uint8_t)v;
}
static size_t sol7_addr(unsigned rows, unsigned cols,
                        unsigned r, unsigned g, unsigned pair) {
    /* 1024 bytes = four 8x64 subtiles, 256 bytes each.
     * One 8-byte LPV loads 8 row lanes, each byte containing 2 columns.
     * Medium packing: each even weight signed four-bit twos complement,
     * both even and odd weights biased by +8, unsigned four-bit.
     */
    unsigned groups = cols / 64;
    unsigned chunk = r / 32;
    unsigned sub = (r % 32) / 8;
    unsigned lane = r % 8;
    require(pair < 32 && g < groups, "sol7 address range");
    size_t p = ((size_t)chunk * groups + g) * 1024
               + sub * 256 + pair * 8 + lane;
    require(p < nbytes(rows, cols), "sol7 packed bounds");
    return p;
}
/* Public offline repacker; dst and src are disjoint, exact size rows*cols/2.
 * Scales stay in the original layout; no additional bytes per weight.
 */
void sol7_repack_codes(uint8_t *dst, const uint8_t *src,
                       unsigned rows, unsigned cols) {
    require(dst && src && dst != src, "repack pointers");
    (void)nbytes(rows, cols);
    for (unsigned g=0; g<cols/64; ++g)
      for (unsigned chunk=0; chunk<rows/32; ++chunk)
        for (unsigned sub=0; sub<4; ++sub)
          for (unsigned pair=0; pair<32; ++pair)
            for (unsigned lane=0; lane<8; ++lane) {
                unsigned r = chunk*32 + sub*8 + lane;
                int even = canonical_w(src, rows, r, g*64 + pair*2);
                int odd  = canonical_w(src, rows, r, g*64 + pair*2 + 1);
                /* Both nibbles biased; n = signed_w + 8. */
                uint8_t p = (uint8_t)(((even + 8) << 4) | (odd + 8));
                dst[sol7_addr(rows, cols, r, g, pair)] = p;
            }
}
static int32_t floor512(int64_t x) {
    int64_t q = x >= 0 ? x/512 : -((-x+511)/512);
    require(q >= INT32_MIN && q <= INT32_MAX, "single scaled tile");
    return (int32_t)q;
}
/* The shipped full group sums are sufficient for two biased nibble fields.
 * Adapter does need to permute each 64-int16 activation group into
 * [32 even positions, then 32 odd positions] for four VU registers per pass.
 */
void sol7_permute_activations(int16_t *dst, const int16_t *act, unsigned cols) {
    require(cols && cols % 64 == 0 && dst != act, "permute pointers/cols");
    for (unsigned g=0; g<cols/64; ++g)
        for (unsigned pair=0; pair<32; ++pair) {
            dst[g*64 + pair] = act[g*64 + 2*pair];
            dst[g*64 + 32 + pair] = act[g*64 + 2*pair + 1];
        }
}
void sol7_compute_group_sums(int32_t *sums, const int16_t *act, unsigned cols) {
    require(cols && cols % 64 == 0, "group sums cols");
    for (unsigned g=0; g<cols/64; ++g) {
        int32_t s=0;
        for (unsigned j=0; j<64; ++j) {
            int16_t a=act[g*64+j];
            require(a >= -8191 && a <= 8191, "activation");
            s+=a;
        }
        sums[g]=s;
    }
}
static int32_t reference_row(const uint8_t *canonical, const uint8_t *scale,
                             const int16_t *act, unsigned rows, unsigned cols, unsigned r) {
    int64_t out = 0;
    for (unsigned g=0; g<cols/64; ++g) {
        int32_t D = 0;
        for (unsigned j=0; j<64; ++j) {
            int a = act[g*64+j];
            require(a>=-8191 && a<=8191, "act bounds");
            D += canonical_w(canonical, rows, r, g*64+j) * a;
        }
        out += floor512((int64_t)D * scale_get(scale, rows, r, g));
    }
    require(out >= INT32_MIN && out <= INT32_MAX, "reference output fits");
    return (int32_t)out;
}
static int32_t sol7_row(const uint8_t *packed, const uint8_t *scale,
                         const int16_t *act, const int32_t *group_sums,
                         unsigned rows, unsigned cols, unsigned r,
                         int64_t *largest_acc) {
    int64_t out = 0;
    for (unsigned g=0; g<cols/64; ++g) {
        int64_t hi_acc = 0, lo_acc = 0;
        for (unsigned pair=0; pair<32; ++pair) {
            uint8_t p = packed[sol7_addr(rows, cols, r, g, pair)];
            /* LPV lane holds (uint16_t)p << 8; VAND F000 and 0F00. */
            uint16_t lpv = (uint16_t)p << 8;
            uint16_t masked_hi = lpv & UINT16_C(0xf000);
            uint16_t masked_lo = lpv & UINT16_C(0x0f00);
            /* Two independent unsigned-VS x signed-VT accumulators:
             * VMUDN then VMADN. Destinations may clamp; VSAR is essential.
             * RSP accumulator carry, latency and VSAR mapping are NOT
             * yet emulated by this mathematical host integer model.
             */
            hi_acc += (int64_t)masked_hi * act[g*64+pair*2];
            lo_acc += (int64_t)masked_lo * act[g*64+pair*2+1];
        }
        int64_t abs_hi=hi_acc<0?-hi_acc:hi_acc;
        int64_t abs_lo=lo_acc<0?-lo_acc:lo_acc;
        if (abs_hi>*largest_acc) *largest_acc=abs_hi;
        if (abs_lo>*largest_acc) *largest_acc=abs_lo;
        require(hi_acc % 4096 == 0 && lo_acc % 256 == 0, "exact nibble scaling");
        require(abs_hi < (INT64_C(1)<<47) && abs_lo < (INT64_C(1)<<47),
                "48-bit accumulator capacity");
        int64_t D = hi_acc/4096 + lo_acc/256 - 8*(int64_t)group_sums[g];
        require(D >= -(INT64_C(1)<<22) && D <= (INT64_C(1)<<22), "D bound");
        out += floor512(D * scale_get(scale,rows,r,g));
    }
    require(out >= INT32_MIN && out <= INT32_MAX, "packed output fits");
    return (int32_t)out;
}
static uint32_t scale_boundary[] = {1,2,3,255,256,511,512,513,16383,16384,32767};
static int16_t act_boundary[] = {-8191,-8190,-1,0,1,8190,8191};
static uint64_t passed_rows=0, cases=0;
static int64_t largest_acc=0;
static void run_case(unsigned rows, unsigned cols,
                     uint8_t *src, uint8_t *s, int16_t *act) {
    size_t n=nbytes(rows,cols);
    uint8_t *raw=malloc(n+32);
    require(raw!=NULL, "packed malloc");
    memset(raw,0xa5,n+32);
    uint8_t *packed=raw+16;
    sol7_repack_codes(packed,src,rows,cols);
    int32_t *group_sums=malloc((cols/64)*sizeof(*group_sums));
    int16_t *permuted=malloc(cols*sizeof(*permuted));
    require(group_sums!=NULL && permuted!=NULL, "adapter malloc");
    sol7_compute_group_sums(group_sums,act,cols);
    sol7_permute_activations(permuted,act,cols);
    for(unsigned g=0;g<cols/64;g++)
      for(unsigned pair=0;pair<32;pair++) {
        require(permuted[g*64+pair]==act[g*64+pair*2], "permute even");
        require(permuted[g*64+32+pair]==act[g*64+pair*2+1], "permute odd");
      }
    for (unsigned r=0; r<rows; ++r) {
        int32_t ref=reference_row(src,s,act,rows,cols,r);
        int32_t got=sol7_row(packed,s,act,group_sums,rows,cols,r,&largest_acc);
        if (ref!=got) {
            fprintf(stderr, "MISMATCH rows=%u cols=%u row=%u ref=%"PRId32" got=%"PRId32"\n",
                    rows,cols,r,ref,got);
            exit(2);
        }
        ++passed_rows;
    }
    for(unsigned i=0;i<16;i++) {
        require(raw[i]==0xa5 && raw[16+n+i]==0xa5,"repack redzones");
    }
    ++cases;
    free(group_sums);free(permuted);free(raw);
}
static void exhaust(void) {
    unsigned rows=32,cols=64;
    size_t n=nbytes(rows,cols);
    uint8_t *src=malloc(n);
    uint8_t *s=malloc((size_t)(rows/8)*(cols/64)*2);
    int16_t *act=malloc(cols*sizeof(*act));
    require(src && s && act,"exhaust malloc");
    for(int w=-8;w<=7;w++)
      for(unsigned ai=0;ai<sizeof(act_boundary)/sizeof(act_boundary[0]);ai++)
        for(unsigned si=0;si<sizeof(scale_boundary)/sizeof(scale_boundary[0]);si++) {
            memset(src,0,n);
            for(unsigned r=0;r<rows;r++)for(unsigned c=0;c<cols;c++)
                canonical_set_w(src,rows,r,c,w);
            for(unsigned c=0;c<cols;c++)act[c]=act_boundary[ai];
            for(unsigned r=0;r<rows;r+=8)
                scale_set(s,rows,r,0,scale_boundary[si]);
            run_case(rows,cols,src,s,act);
        }
    free(src);free(s);free(act);
}
static void randomized(void) {
    const unsigned shapes[][2]={{512,512},{128,512},{1024,512},{512,1024},{8192,128}};
    for (unsigned shape=0; shape<5; ++shape) {
        unsigned rows=shapes[shape][0],cols=shapes[shape][1];
        size_t n=nbytes(rows,cols);
        uint8_t *src=malloc(n);
        uint8_t *s=malloc((size_t)(rows/8)*(cols/64)*2);
        int16_t *act=malloc(cols*sizeof(*act));
        require(src && s && act,"random malloc");
        for(unsigned trial=0;trial<3;trial++) {
            memset(src,0,n);
            for(unsigned r=0;r<rows;r++)for(unsigned c=0;c<cols;c++)
                canonical_set_w(src,rows,r,c,(int)(rnd()%16)-8);
            for(unsigned g=0;g<cols/64;g++)
                for(unsigned r=0;r<rows;r+=8)
                    scale_set(s,rows,r,g,1+(rnd()%32767));
            for(unsigned c=0;c<cols;c++)
                act[c]=(int16_t)((int)(rnd()%16383)-8191);
            run_case(rows,cols,src,s,act);
        }
        free(src);free(s);free(act);
    }
}
int main(void) {
    exhaust();
    randomized();
    require(cases==16u*7u*11u+5u*3u,"case count");
    require(passed_rows==70528,"row count");
    printf("HOST PASS: exhaustive=16x7x11; random=5 shapes x3; cases=%"PRIu64
           " rows=%"PRIu64" max_acc=%"PRId64" (48-bit safe)\n",
           cases,passed_rows,largest_acc);
    return 0;
}
