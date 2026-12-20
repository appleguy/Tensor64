#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "n1_select.h"
#include "n1_bands.h"
#include "check_select.c"

/* Independent reference: stable insertion sort by numeric float value, then ID.
   It deliberately does not use n1_worse or the header's unsigned key. */
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static int numeric_equal(float a, float b) {
    if ((bits(a) << 1) == 0 && (bits(b) << 1) == 0) return 1;
    return a == b;
}
static void reference_top32(const float *score, uint8_t *out) {
    unsigned id[256];
    for (unsigned i = 0; i < 256; ++i) id[i] = i;
    /* Stable insertion sort, descending score and ascending original ID. */
    for (unsigned i = 1; i < 256; ++i) {
        unsigned x = id[i], j = i;
        while (j) {
            float a = score[id[j-1]], b = score[x];
            int before = (b > a) || (numeric_equal(a, b) && x < id[j-1]);
            if (!before) break;
            id[j] = id[j-1]; --j;
        }
        id[j] = x;
    }
    for (unsigned i = 0; i < 32; ++i) out[i] = (uint8_t)id[i];
}
static uint32_t rng_state = UINT32_C(0x19a2b3c4);
static uint32_t rng(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}
static int check_row(const float *row, const char *name, int all_splits) {
    uint8_t got[32], want[32]; reference_top32(row, want);
    int splits = all_splits ? 255 : 1;
    for (int k = 0; k < splits; ++k) {
        unsigned split = all_splits ? (unsigned)k + 1 : 128;
        memset(got, 0xaa, sizeof got);
        if (top32(row, split, got) != 0 || memcmp(got, want, 32) != 0) {
            printf("FAIL %s split=%u got=", name, split);
            for (unsigned i=0;i<32;++i) printf("%u,",got[i]);
            printf(" want="); for (unsigned i=0;i<32;++i) printf("%u,",want[i]);
            printf("\n"); return 1;
        }
    }
    return 0;
}
static uint32_t crc_reference(const uint8_t *raw, size_t n) {
    uint32_t c = UINT32_C(0xffffffff);
    for (size_t i=0;i<n;++i) {
        c ^= raw[i];
        for (unsigned b=0;b<8;++b) c = (c >> 1) ^ (UINT32_C(0xedb88320) & (0u-(c&1u)));
    }
    return ~c;
}
static void put_be32(uint8_t *p, uint32_t u) {
    p[0]=(uint8_t)(u>>24); p[1]=(uint8_t)(u>>16); p[2]=(uint8_t)(u>>8); p[3]=(uint8_t)u;
}
static int check_bands(const uint32_t *words, const char *name, int arbitrary) {
    uint8_t raw[8192]; n1_bands s; unsigned token=999; uint32_t crc=0;
    for (unsigned i=0;i<2048;++i) put_be32(raw+4*i,words[i]);
    unsigned best=0;
    for (unsigned i=1;i<2048;++i) {
        float a=from_bits(words[best]), b=from_bits(words[i]);
        if (b>a) best=i; /* signed zero compares equal, so first wins */
    }
    uint32_t want_crc=crc_reference(raw,sizeof raw);
    n1_bands_reset(&s);
    if (arbitrary) {
        unsigned at=0;
        const unsigned chunks[]={1,17,255,3,256,511,2,1024};
        for (unsigned k=0;at<2048;++k) {
            unsigned n=chunks[k%(sizeof chunks/sizeof chunks[0])];
            if (n>2048-at) n=2048-at;
            if (n1_bands_add(&s,at,raw+4*at,4*n)!=0) { printf("FAIL %s add at %u n %u\n",name,at,n); return 1; }
            at+=n;
        }
    } else {
        for (unsigned k=0;k<8;++k)
            if (n1_bands_add(&s,k*256,raw+4*k*256,1024)!=0) { printf("FAIL %s band %u\n",name,k); return 1; }
    }
    if (n1_bands_finish(&s,&token,&crc)!=0 || token!=best || crc!=want_crc) {
        printf("FAIL %s token=%u want=%u crc=%08x want=%08x\n",name,token,best,crc,want_crc); return 1;
    }
    return 0;
}

int main(void) {
    float row[256]; uint32_t words[2048]; int failures=0, rows=0, split_checks=0;
    if (reject_controls()!=0) { printf("FAIL reject_controls\n"); return 1; }
    /* Directed select fixtures, including cutoff ties and both signs of zero. */
    for (unsigned i=0;i<256;++i) row[i]=(float)i;
    failures+=check_row(row,"ascending",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(float)(255-i);
    failures+=check_row(row,"descending",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=0.0f;
    failures+=check_row(row,"all_equal",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(i&1)?-0.0f:0.0f;
    failures+=check_row(row,"signed_zero",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(i<128)?1.0f:-1.0f;
    failures+=check_row(row,"cutoff_tie_first_half",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(i<32 || i>=224)?1.0f:-1.0f;
    failures+=check_row(row,"cutoff_tie_both_ends",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(i&1)?-1.0f:1.0f;
    failures+=check_row(row,"alternating",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(i<128)?from_bits(UINT32_C(1)):-from_bits(UINT32_C(1));
    failures+=check_row(row,"subnormal",1); rows++; split_checks+=255;
    for (unsigned i=0;i<256;++i) row[i]=(i&1)?-from_bits(UINT32_C(0x007fffff)):-from_bits(UINT32_C(0x00000001));
    failures+=check_row(row,"negative_subnormal",1); rows++; split_checks+=255;
    /* Exponent/significand boundaries and exact cutoff ties. */
    for (unsigned mode=0;mode<8;++mode) {
        static const uint32_t edge[8]={UINT32_C(0x00000001),UINT32_C(0x007fffff),UINT32_C(0x00800000),UINT32_C(0x7f7fffff),UINT32_C(0x80000001),UINT32_C(0x807fffff),UINT32_C(0x80800000),UINT32_C(0xff7fffff)};
        for (unsigned i=0;i<256;++i) row[i]=from_bits(edge[(i+mode)&7]);
        failures+=check_row(row,"binary32_edges",1); rows++; split_checks+=255;
    }
    /* Random finite binary32 bit patterns, with frequent exact ties and zeros. */
    for (unsigned r=0;r<300;++r) {
        for (unsigned i=0;i<256;++i) {
            uint32_t u=rng();
            if ((u&UINT32_C(0x7f800000))==UINT32_C(0x7f800000)) u^=UINT32_C(0x00800000);
            if ((r%7)==0) u &= UINT32_C(0x80000007); /* small values/subnormals */
            if ((r%11)==0 && (i&1)) u=0;
            if ((r%13)==0 && (i&3)==0) u=UINT32_C(0x80000000);
            row[i]=from_bits(u);
        }
        failures+=check_row(row,"random_finite",1); rows++; split_checks+=255;
    }
    /* Nonfinite inputs must be rejected, not silently ranked. */
    for (unsigned pos=0;pos<256;++pos) {
        for (unsigned i=0;i<256;++i) row[i]=(float)i;
        row[pos]=from_bits(UINT32_C(0x7fc00000));
        uint8_t out[32]; if (top32(row,128,out)!=-1) { printf("FAIL NaN pos %u\n",pos); ++failures; }
        row[pos]=from_bits(UINT32_C(0x7f800000));
        if (top32(row,128,out)!=-1) { printf("FAIL Inf pos %u\n",pos); ++failures; }
    }
    /* Eight-band and arbitrary-chunk CRC/argmax checks. */
    for (unsigned i=0;i<2048;++i) words[i]=UINT32_C(0x3f800000)+(i&7);
    failures+=check_bands(words,"eight_bands",0);
    failures+=check_bands(words,"arbitrary_chunks",1);
    for (unsigned i=0;i<2048;++i) words[i]=UINT32_C(0x80000000);
    for (unsigned i=0;i<2048;i+=2) words[i]=0;
    failures+=check_bands(words,"signed_zero_bands",0);
    for (unsigned i=0;i<2048;++i) words[i]=UINT32_C(1)+(i&3);
    failures+=check_bands(words,"subnormal_bands",1);
    for (unsigned i=0;i<2048;++i) words[i]=UINT32_C(0xbf800000)-(i&15);
    failures+=check_bands(words,"negative_bands",0);
    words[777]=UINT32_C(0x7fc00000);
    { n1_bands s; uint8_t raw[8192];
      for(unsigned i=0;i<2048;++i) put_be32(raw+4*i,words[i]);
      n1_bands_reset(&s); int rc=n1_bands_add(&s,0,raw,8192);
      if(rc!=-1) { printf("FAIL nonfinite band accepted\n"); ++failures; }
      n1_bands_reset(&s); if(n1_bands_add(&s,0,raw,8191)!=-1) { printf("FAIL short band accepted\n"); ++failures; }
      n1_bands_reset(&s); if(n1_bands_add(&s,1,raw,4)!=-1) { printf("FAIL bad first accepted\n"); ++failures; }
    }
    printf("select_rows=%d split_checks=%d failures=%d bands_directed=5 nonfinite_positions=256\n",rows,split_checks,failures);
    return failures ? 1 : 0;
}
