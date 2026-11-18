/* Host parser for the D640 G5L2 mixed group wire; no legacy reinterpretation. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { MATRICES=7, EXP_BYTES=495360, EXP_COUNT=10, TAIL_BYTES=10240 };
static const unsigned rows[MATRICES]={512,128,128,640,576,576,640};
static const unsigned cols[MATRICES]={640,640,640,512,640,640,576};

typedef struct {
    uint32_t bits, rows, cols, code_off, code_bytes, scale_off, scale_bytes;
} mixed_matrix;
typedef struct {
    mixed_matrix matrix[MATRICES];
    uint32_t tail_off, expert_off;
} mixed_layer;

static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];
}
static uint64_t mixed_align64(uint64_t a) { return (a+63)&~UINT64_C(63); }

int t64_d640_mixed_group(const uint8_t *blob, size_t bytes, mixed_layer *out) {
    if (!blob || !out || bytes<64 || bytes>UINT32_MAX ||
        memcmp(blob,"T64MOE31",8) || be32(blob+8)!=2 ||
        be32(blob+12)!=EXP_COUNT || be32(blob+56) || be32(blob+60)) return 0;
    mixed_layer parsed[2];
    uint64_t next=64;
    for (unsigned l=0;l<2;l++) {
        const uint8_t *h=blob+16+16*l;
        uint64_t shared=be32(h), shared_len=be32(h+4), exp=be32(h+8);
        unsigned mask=be32(blob+48+l*4);
        if (mask>>MATRICES || shared!=next || exp!=shared+shared_len ||
            be32(h+12)!=EXP_BYTES || exp+EXP_BYTES*EXP_COUNT>bytes ||
            ((shared|shared_len|exp)&63)) return 0;
        for (unsigned m=0;m<MATRICES;m++) {
            unsigned bits=(mask&(1u<<m)) ? 3 : 4;
            unsigned cells=rows[m]*cols[m];
            unsigned codes=cells*bits/8, scales=cells/512*2;
            uint64_t scale=mixed_align64(next+codes), end=mixed_align64(scale+scales);
            if (end>exp || (bits==3 && scale!=next+codes)) return 0;
            parsed[l].matrix[m]=(mixed_matrix){bits,rows[m],cols[m],(uint32_t)next,codes,
                                               (uint32_t)scale,scales};
            next=end;
        }
        if (next+TAIL_BYTES!=exp) return 0;
        parsed[l].tail_off=(uint32_t)next;
        parsed[l].expert_off=(uint32_t)exp;
        next=exp+EXP_BYTES*EXP_COUNT;
    }
    if (next!=bytes) return 0;
    memcpy(out,parsed,sizeof parsed);
    return 1;
}
