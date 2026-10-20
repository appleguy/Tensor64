/* SOL6 host-only test; compile cc -std=c11 -O2 -Wall -Wextra -Werror ... */
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

/* Canonical codes unchanged. Canonical scales: [group][row8].
 * Repacked scales: [row32][group][subrow8], identical total byte count. */
static size_t tile_index(unsigned rows, unsigned r, unsigned c) {
    return (size_t)(c/64)*(rows/8) + r/8;
}
static int code_at(const uint8_t *codes, unsigned rows, unsigned r, unsigned c) {
    size_t t=tile_index(rows,r,c);
    size_t p=t*256+((c%64)/4)*16+(r%8)*2;
    uint16_t word=((uint16_t)codes[p]<<8)|codes[p+1];
    return ((word>>(4*(c%4))) & 15)-8;
}
static uint16_t be16(const uint8_t *p) { return ((uint16_t)p[0]<<8)|p[1]; }
static void put16(uint8_t *p,uint16_t x) {p[0]=(uint8_t)(x>>8);p[1]=(uint8_t)x;}

size_t sol6_scale_bytes(unsigned rows,unsigned cols) {
    if (!rows || rows%32 || !cols || cols%64) abort();
    return (size_t)(rows/8)*(cols/64)*2;
}
/* Public repacker: pass disjoint buffers of sol6_scale_bytes() size.
 * Scales use exactly the same 16 bits per tile; no metadata is introduced. */
void sol6_repack_scales(uint8_t *dst, const uint8_t *canonical,
                        unsigned rows,unsigned cols) {
    if (!dst || !canonical || dst==canonical) abort();
    unsigned groups=cols/64;
    (void)sol6_scale_bytes(rows,cols);
    for (unsigned b=0;b<rows/32;b++)
      for (unsigned g=0;g<groups;g++)
        for (unsigned sub=0;sub<4;sub++) {
          size_t src=((size_t)g*(rows/8)+b*4+sub)*2;
          size_t out=(((size_t)b*groups+g)*4+sub)*2;
          dst[out]=canonical[src]; dst[out+1]=canonical[src+1];
        }
}
/* INT4 weights are already in the optimal interleaved 8-row nibble format.
 * The legal layout change only affects scales. */
void sol6_repack_codes(uint8_t *dst,const uint8_t *canonical,
                       unsigned rows,unsigned cols) {
    if (!dst || !canonical || dst==canonical || rows%32 || cols%64) abort();
    memcpy(dst,canonical,(size_t)rows*cols/2);
}
static uint16_t sol6_scale(const uint8_t *packed,unsigned rows,unsigned cols,
                            unsigned r,unsigned g) {
    (void)rows;
    return be16(packed+((((size_t)(r/32)*(cols/64)+g)*4+((r%32)/8))*2));
}
static uint16_t canon_scale(const uint8_t *scales,unsigned rows,
                             unsigned r,unsigned g) {
    return be16(scales+2*((size_t)g*(rows/8)+r/8));
}
/* Sign-extended 48-bit RSP accumulator. Arithmetic is carried out in
 * int64_t first then wrapped at 48 bits; no UB on negative left shifts. */
static int64_t wrap48(int64_t n) {
    uint64_t x=((uint64_t)n)&((UINT64_C(1)<<48)-1);
    return (x & (UINT64_C(1)<<47))?(int64_t)x-(INT64_C(1)<<48):(int64_t)x;
}
static int16_t sat16(int32_t n) {
    return n>INT16_MAX?INT16_MAX:(n<INT16_MIN?INT16_MIN:(int16_t)n);
}
/* VMUDH/VMADH update the signed 48-bit accumulator; saturated VD is DEAD.
 * VMUDL initializes ACC to unsigned high16 of 16x16 product, VMADM,
 * VMADN and VMADH add mixed signed products to the full ACC.
 * VADD is signed saturating; VADDC is low16 wrapping and sets VCO.
 * Do not infer an ALU result from a saturated VMADH destination. */
typedef struct { uint16_t lo; int16_t hi; } pair32;
static pair32 from_s32(int32_t n) {
    uint32_t u=(uint32_t)n;
    pair32 p={(uint16_t)u,(int16_t)(u>>16)};
    return p;
}
static int32_t to_s32(pair32 p) {
    uint32_t u=((uint32_t)(uint16_t)p.hi<<16)|p.lo;
    return (int32_t)u;
}
static uint64_t saturations=0;
/* Unsigned 16-bit modular high/low addition (VADDC/VADD carry extraction).
 * The old VADD high-word saturating sequence is not legal when a prefix
 * overflows but the final 32-bit result recovers by cancellation. */
static pair32 add_mod32(pair32 a,pair32 b) {
    uint32_t ls=(uint32_t)a.lo+b.lo;
    uint16_t hi=(uint16_t)((uint32_t)(uint16_t)a.hi+(uint16_t)b.hi+(ls>>16));
    pair32 p={(uint16_t)ls,(int16_t)hi};
    return p;
}
static pair32 add_vaddc_vadd(pair32 a,pair32 b) {
    uint32_t sum=(uint32_t)a.lo+b.lo;
    int32_t hi=(int32_t)a.hi+b.hi+(sum>>16);
    if (hi>INT16_MAX || hi<INT16_MIN) saturations++;
    pair32 p={(uint16_t)sum,sat16(hi)};
    return p;
}
/* Lane-by-lane reconstruction of the Batch body for a single row.
 * The VU operates 8 rows at once, but no instruction here cross-mixes lanes.
 * This routine mirrors the four 16-column accumulator resets and pair adds. */
static int32_t sol6_model_one(const uint8_t *codes,const uint8_t *packed,
             const int16_t *act,const int32_t *sums,unsigned rows,unsigned cols,
             unsigned r) {
    pair32 output={0,0};
    unsigned groups=cols/64;
    for(unsigned g=0;g<groups;g++) {
       pair32 ns={0,0};
       for(unsigned block=0;block<4;block++) {
           int64_t acc=0;
           for(unsigned k=0;k<16;k++) {
               unsigned c=g*64+block*16+k;
               unsigned lane=k%4;
               size_t p=tile_index(rows,r,c)*256+((c%64)/4)*16+(r%8)*2;
               uint16_t word=be16(codes+p);
               unsigned nib;
               if(lane==0) nib=word&15;
               else if(lane==1) nib=((uint32_t)word*4096>>16)&15;
               else if(lane==2) nib=((uint32_t)word*256>>16)&15;
               else nib=((uint32_t)word*16>>16);
               int64_t term=(int64_t)nib*act[c]*65536;
               acc=wrap48((k==0?0:acc)+term);
           }
           pair32 partial={(uint16_t)((uint64_t)acc>>16),
                            (int16_t)((uint64_t)acc>>32)};
           if(block==0) ns=partial;
           else ns=add_vaddc_vadd(ns,partial);
       }
       /* vsubc low then vsub high with borrow, for zero-point 8*sums[g]. */
       pair32 bias=from_s32((int32_t)((int64_t)sums[g]*8));
       uint32_t borrow=ns.lo<bias.lo;
       ns.lo=(uint16_t)(ns.lo-bias.lo);
       ns.hi=sat16((int32_t)ns.hi-bias.hi-(int32_t)borrow);
       int32_t D=to_s32(ns);
       /* Mixed fixed-point instruction sequence, not simplified C D*S:
        * S=512*q+u, R=128*u. The accumulator stores the exact tile result. */
       uint16_t S=sol6_scale(packed,rows,cols,r,g);
       uint16_t q=S>>9, R=(uint16_t)((S&511)<<7);
       uint16_t dlo=(uint16_t)D;
       int16_t dhi=(int16_t)((uint32_t)D>>16);
       int64_t vacc=((uint32_t)dlo*R)>>16;                 /* VMUDL */
       vacc=wrap48(vacc+(int64_t)dhi*R);                 /* VMADM */
       vacc=wrap48(vacc+(int64_t)dlo*q);                 /* VMADN */
       vacc=wrap48(vacc+(int64_t)dhi*q*65536);          /* VMADH */
       pair32 result={(uint16_t)vacc,(int16_t)((uint64_t)vacc>>16)};
       output=add_mod32(output,result);
    }
    return to_s32(output);
}
static int64_t floor512(int64_t v) {
    return v>=0?v/512:-((-v+511)/512);
}
static int64_t reference_one(const uint8_t *codes,const uint8_t *canonical,
                   const int16_t *act,unsigned rows,unsigned cols,unsigned r) {
    int64_t out=0;
    for(unsigned g=0;g<cols/64;g++) {
        int64_t D=0;
        for(unsigned j=0;j<64;j++)
            D+=(int64_t)code_at(codes,rows,r,g*64+j)*act[g*64+j];
        out+=floor512(D*canon_scale(canonical,rows,r,g));
    }
    return out;
}
static uint32_t rng_state=0x5f3759df;
static uint32_t rng32(void) {
    uint32_t x=rng_state; x^=x<<13; x^=x>>17; x^=x<<5;
    return rng_state=x;
}
static void set_weight(uint8_t *codes,unsigned rows,unsigned r,unsigned c,int w) {
    size_t p=tile_index(rows,r,c)*256+((c%64)/4)*16+(r%8)*2;
    uint16_t u=be16(codes+p),mask=(uint16_t)(15u<<(4*(c%4)));
    u=(uint16_t)((u&~mask)|((uint16_t)(w+8)<<(4*(c%4))));
    put16(codes+p,u);
}
static int64_t check_case(unsigned rows,unsigned cols,unsigned trial,int exhaustive,
                          uint64_t *checked) {
    size_t code_bytes=(size_t)rows*cols/2,scale_bytes=sol6_scale_bytes(rows,cols);
    uint8_t *codes=calloc(code_bytes,1),*codes2=malloc(code_bytes);
    uint8_t *scales=malloc(scale_bytes),*repacked=malloc(scale_bytes);
    int16_t *act=malloc((size_t)cols*sizeof(*act));
    int32_t *sums=malloc((size_t)(cols/64)*sizeof(*sums));
    if(!codes||!codes2||!scales||!repacked||!act||!sums) abort();
    static const int extremes[]={-8191,-8190,-1,0,1,8190,8191};
    static const unsigned bound_s[]={1,2,255,511,512,513,1023,16383,16384,32766,32767};
    unsigned wcase=trial/(7*11), acase=(trial/11)%7, scase=trial%11;
    for(unsigned c=0;c<cols;c++) {
        if(exhaustive) act[c]=(c==0)?extremes[acase]:0;
        else act[c]=(int16_t)((int32_t)(rng32()%16383)-8191);
    }
    for(unsigned g=0;g<cols/64;g++) {
       int64_t sum=0;
       for(unsigned j=0;j<64;j++) sum+=act[g*64+j];
       sums[g]=(int32_t)sum;
    }
    for(unsigned g=0;g<cols/64;g++)
      for(unsigned b=0;b<rows/8;b++) {
         unsigned s=exhaustive?bound_s[scase]:
                              bound_s[rng32()%(sizeof(bound_s)/sizeof(*bound_s))];
         put16(scales+2*((size_t)g*(rows/8)+b),(uint16_t)s);
      }
    for(unsigned r=0;r<rows;r++)
      for(unsigned c=0;c<cols;c++) {
         int w=exhaustive?((c==0)?(int)wcase-8:-8):((int)(rng32()&15)-8);
         set_weight(codes,rows,r,c,w);
      }
    sol6_repack_codes(codes2,codes,rows,cols);
    if(memcmp(codes,codes2,code_bytes)) abort();
    sol6_repack_scales(repacked,scales,rows,cols);
    for(unsigned r=0;r<rows;r++)
      for(unsigned g=0;g<cols/64;g++)
        if(sol6_scale(repacked,rows,cols,r,g)!=canon_scale(scales,rows,r,g)) abort();
    uint64_t satstart=saturations;
    for(unsigned r=0;r<rows;r++) {
        int64_t ref=reference_one(codes,scales,act,rows,cols,r);
        if(ref>INT32_MAX||ref<INT32_MIN) continue; /* host's overflow rejection */
        int32_t got=sol6_model_one(codes2,repacked,act,sums,rows,cols,r);
        if(got!=ref) {
            fprintf(stderr,"FAIL %ux%u trial=%u row=%u got=%d ref=%lld\n",
                    rows,cols,trial,r,got,(long long)ref);
            exit(1);
        }
        ++*checked;
    }
    uint64_t new_sat=saturations-satstart;
    free(codes);free(codes2);free(scales);free(repacked);free(act);free(sums);
    return (int64_t)new_sat;
}
static void test_cancellation(void) {
    /* Legal final-only-fitting value whose intermediate prefix goes out of
     * signed32 range. A signed saturated high-word VADD would fail here. */
    enum { ROWS=32, COLS=1024, GROUPS=16 };
    uint8_t codes[ROWS*COLS/2]={0},scales[ROWS*COLS/256],packed[ROWS*COLS/256];
    int16_t act[COLS]; int32_t sums[GROUPS];
    for(int c=0;c<COLS;c++)act[c]=8191;
    for(int g=0;g<GROUPS;g++) sums[g]=64*8191;
    for(int g=0;g<GROUPS;g++)for(int b=0;b<ROWS/8;b++)
      put16(scales+2*(g*(ROWS/8)+b),32767);
    for(int r=0;r<ROWS;r++)for(int c=0;c<COLS;c++)
      set_weight(codes,ROWS,r,c,c/64<9?-8:7);
    sol6_repack_scales(packed,scales,ROWS,COLS);
    int64_t v=reference_one(codes,scales,act,ROWS,COLS,0);
    if(v<INT32_MIN||v>INT32_MAX)abort();
    for(int r=0;r<ROWS;r++) {
       int32_t out=sol6_model_one(codes,packed,act,sums,ROWS,COLS,r);
       if((int64_t)out!=v) {
          fprintf(stderr,"cancellation row %d got %d wanted %lld\n",r,out,(long long)v);
          abort();
       }
    }
    printf("PASS canceling intermediate signed32 overflow, final=%lld\n",(long long)v);
}
int main(void) {
    uint64_t checked=0,sats=0;
    test_cancellation();
    /* Exhaustive 16 x 7 x 11 boundary combinations, with 32 rows x 64 cols.
     * All 8 SIMD lanes tested, and one active column isolates the multiplier. */
    for(unsigned t=0;t<16*7*11;t++)
        sats+=check_case(32,64,t,1,&checked);
    static const unsigned shapes[][2]={
        {512,512},{128,512},{1024,512},{512,1024},{8192,128}
    };
    for(size_t i=0;i<sizeof(shapes)/sizeof(*shapes);i++) {
        for(unsigned t=0;t<3;t++)
            sats+=check_case(shapes[i][0],shapes[i][1],t,0,&checked);
        printf("PASS shape %ux%u x3\n",shapes[i][0],shapes[i][1]);
    }
    printf("PASS exhaustive 16x7x11, %llu matched row results, %llu saturation events\n",
           (unsigned long long)checked,(unsigned long long)sats);
    return 0;
}
