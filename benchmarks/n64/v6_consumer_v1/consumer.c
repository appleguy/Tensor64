#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { LANES = 8, K = 256, MAX_ROWS = 128, MAX_SLABS = 3,
       MAX_TILES = MAX_ROWS / LANES * MAX_SLABS,
       Q4_DMA = 1152, Q6_DMA = 1664, CONFIG = 0xfc0 };

typedef struct {
    const char *name;
    unsigned rows, slabs, matrices;
    bool q6;
} shape;

static const shape shapes[] = {
    {"gup4",64,3,2,false}, {"dn4",64,2,1,false},
    {"dn6",64,2,1,true}, {"head6",128,3,1,true},
};

typedef union {
    uint8_t bytes[1680];
    uint16_t halves[840];
} tile6;
typedef union {
    uint8_t bytes[1184];
    uint16_t halves[592];
} tile4;

typedef struct {
    int16_t pair[K], sum[8];
} act4;

typedef struct {
    int8_t code[K];
    int16_t correction[16];
} act6;

typedef struct {
    uint16_t before[8], words[32], after[8];
} slot;

_Static_assert(sizeof(act4) == 528 && sizeof(act6) == 288 && sizeof(slot) == 96,
               "SP DMA geometry");
_Static_assert(528 <= 0x640 && 0x640 + Q4_DMA <= 0xe00 && 0xe00 + 64 <= 0xfa0 &&
               288 <= 0x240 && 0x240 + Q6_DMA <= 0xf60 && 0xf60 + 32 <= 0xfa0,
               "SP buffers must be disjoint");

static _Alignas(16) uint8_t native[MAX_ROWS * MAX_SLABS * 210];
static _Alignas(16) union {
    tile4 q4[MAX_TILES];
    tile6 q6[MAX_TILES];
} packed;
static _Alignas(16) act4 acts4[MAX_SLABS];
static _Alignas(16) act6 acts6[MAX_SLABS];
static _Alignas(16) slot returned[MAX_TILES];
static float inputs[MAX_SLABS][K], alpha[MAX_SLABS];
static float actual[MAX_ROWS], expected[MAX_ROWS];
static int32_t oracle[MAX_TILES][2][LANES];

static unsigned tile_rows(shape p) { return p.rows * p.matrices / LANES; }
static unsigned tile_count(shape p) { return p.slabs * tile_rows(p); }
static unsigned block_bytes(shape p) { return p.q6 ? 210 : 144; }

static uint32_t bits(float x)
{
    uint32_t b;
    memcpy(&b,&x,sizeof b);
    return b;
}

static float from_bits(uint32_t b)
{
    float x;
    memcpy(&x,&b,sizeof x);
    return x;
}

/* This fixture generates finite positive normal outer scales. */
static float half(uint16_t x) { return from_bits(0x38000000u + ((uint32_t)x << 13)); }
static unsigned read16(const uint8_t *p) { return p[0] | ((unsigned)p[1] << 8); }
static int signed_byte(unsigned u) { return (int)u - (u >= 128 ? 256 : 0); }

static uint32_t pattern(unsigned row, unsigned slab, unsigned j, unsigned salt)
{
    uint32_t x = (row + 1)*0xbb67ae85u ^ (slab + 3)*0x3c6ef373u ^
                 (j + 7)*0x9e3779b9u ^ salt;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    return x ^ (x >> 13);
}

static unsigned code(shape p, unsigned r, unsigned s, unsigned j)
{
    unsigned limit = p.q6 ? 63 : 15;
    if (r < 2)
        return r ? limit : 0;
    return pattern(r,s,j,11) & limit;
}

static unsigned ws(shape p, unsigned r, unsigned s, unsigned g)
{
    return pattern(r,s,g,17) & (p.q6 ? 255 : 63);
}

static unsigned wm(unsigned r, unsigned s, unsigned g) { return pattern(r,s,g,23)&63; }
static uint16_t outer(unsigned r, unsigned s) { return 0x2400 | (pattern(r,s,0,3)&1023); }
static uint16_t minimum(unsigned r, unsigned s) { return 0x2000 | (pattern(r,s,0,5)&1023); }

static void make_fixture(shape p)
{
    for (unsigned r = 0; r < p.rows*p.matrices; ++r)
        for (unsigned s = 0; s < p.slabs; ++s) {
            uint8_t *b = native + (r*p.slabs + s)*block_bytes(p);
            memset(b,0,block_bytes(p));
            unsigned off = p.q6 ? 208 : 0;
            const uint16_t d = outer(r,s);
            b[off] = d & 255;
            b[off+1] = d >> 8;
            if (p.q6) {
                for (unsigned g = 0; g < 16; ++g)
                    b[192+g] = ws(p,r,s,g);
                for (unsigned j = 0; j < K; ++j) {
                    unsigned q = code(p,r,s,j), h = j/128, lane = j/32%4, t = j%32;
                    b[64*h + 32*(lane%2) + t] |= (q&15) << (4*(lane/2));
                    b[128 + 32*h + t] |= (q>>4) << (2*lane);
                }
            } else {
                const uint16_t m = minimum(r,s);
                b[2] = m & 255;
                b[3] = m >> 8;
                for (unsigned g = 0; g < 8; ++g) {
                    unsigned sc = ws(p,r,s,g), mn = wm(r,s,g);
                    if (g < 4) {
                        b[4+g] = sc;
                        b[8+g] = mn;
                    } else {
                        b[g] |= (sc>>4)<<6;
                        b[4+g] |= (mn>>4)<<6;
                        b[8+g] = (sc&15) | (mn&15)<<4;
                    }
                }
                for (unsigned j = 0; j < K; ++j)
                    b[16 + (j/64)*32 + j%32] |= code(p,r,s,j) << (4*(j/32%2));
            }
        }
    for (unsigned s = 0; s < p.slabs; ++s) {
        for (unsigned j = 0; j < K; ++j)
            inputs[s][j] = ((int)(pattern(0,s,j,0)&2047) - 1024) * 0x1p-10f;
        inputs[s][0] = s == 1 ? -1.0f : 1.0f;
    }
}

static void repack(shape p)
{
    for (unsigned s = 0; s < p.slabs; ++s)
        for (unsigned t = 0; t < tile_rows(p); ++t) {
            unsigned i = s*tile_rows(p)+t;
            uint8_t *out = p.q6 ? packed.q6[i].bytes : packed.q4[i].bytes;
            memset(out,0,p.q6 ? sizeof(tile6) : sizeof(tile4));
            for (unsigned l = 0; l < LANES; ++l) {
                const uint8_t *b = native + ((t*LANES+l)*p.slabs+s)*block_bytes(p);
                if (p.q6) {
                    for (unsigned j = 0; j < K; ++j) {
                        unsigned h = j/128, lane = j/32%4, k = j%32;
                        unsigned lo = b[h*64 + 32*(lane&1) + k] >> (4*(lane/2));
                        unsigned hi = b[128 + h*32 + k] >> (2*lane);
                        uint8_t *q = &out[j/4*24+l];
                        q[8*(j%4/2)] |= (lo&15) << (4*(j%2));
                        q[16] |= (hi&3) << (2*(j%4));
                    }
                    for (unsigned g = 0; g < 16; ++g)
                        out[1536+8*g+l] = b[192+g];
                    packed.q6[i].halves[Q6_DMA/2+l] = read16(b+208);
                } else {
                    for (unsigned j = 0; j < K; j += 2) {
                        unsigned pos = 16 + (j/64)*32 + j%32, shift = 4*(j/32%2);
                        out[4*j+l] = ((b[pos]>>shift)&15) | ((b[pos+1]>>shift)&15)<<4;
                    }
                    for (unsigned g = 0; g < 8; ++g) {
                        out[1024+8*g+l] = g < 4 ? b[4+g]&63 : (b[8+g]&15) | (b[g]>>6)<<4;
                        out[1088+8*g+l] = g < 4 ? b[8+g]&63 : (b[8+g]>>4) | (b[4+g]>>6)<<4;
                    }
                    packed.q4[i].halves[Q4_DMA/2+l] = read16(b);
                    packed.q4[i].halves[Q4_DMA/2+8+l] = read16(b+2);
                }
            }
        }
}

static int nearest(float x)
{
    return (int)(bits(x + 12582912.0f)&0x7fffffu) - 0x400000;
}

static void prepare(shape p)
{
    for (unsigned s = 0; s < p.slabs; ++s) {
        float peak = 0, maxabs = 0;
        for (unsigned j = 0; j < K; ++j) {
            float x = inputs[s][j], ax = x < 0 ? -x : x;
            if (ax > maxabs) {
                maxabs = ax;
                peak = x;
            }
        }
        const float inverse = peak == 0 ? 0 : -127.0f / peak;
        alpha[s] = inverse == 0 ? 0 : 1.0f / inverse;
        int8_t codes[K];
        for (unsigned j = 0; j < K; ++j) {
            int q = nearest(inverse * inputs[s][j]);
            codes[j] = q > 127 ? 127 : q;
        }
        if (p.q6) {
            memcpy(acts6[s].code,codes,sizeof codes);
            memset(acts6[s].correction,0,sizeof acts6[s].correction);
            for (unsigned j = 0; j < K; ++j)
                acts6[s].correction[j/16] -= 4*codes[j];
        } else {
            memset(acts4[s].sum,0,sizeof acts4[s].sum);
            for (unsigned j = 0; j < K; j += 2) {
                int x = codes[j], y = codes[j+1];
                unsigned k = (j/16)*16 + (j/2)%8;
                acts4[s].pair[k] = y;
                acts4[s].pair[k+8] = 16*x-y;
                acts4[s].sum[j/32] += x+y;
            }
        }
    }
}

static void reference(shape p)
{
    memset(oracle,0,sizeof oracle);
    memset(expected,0,sizeof expected);
    for (unsigned s = 0; s < p.slabs; ++s) {
        /* Synthetic rows put their unique signed maximum in position zero. */
        const float inv = s == 1 ? 127.0f : -127.0f;
        for (unsigned r = 0; r < p.rows*p.matrices; ++r) {
            int32_t pos = 0, neg = 0;
            for (unsigned j = 0; j < K; ++j) {
                float a = inv*inputs[s][j];
                int q = (int)a;
                float frac = a - q;
                if (frac > 0.5f || (frac == 0.5f && (q%2)))
                    ++q;
                else if (frac < -0.5f || (frac == -0.5f && (q%2)))
                    --q;
                int w = code(p,r,s,j), scale = ws(p,r,s,j/(p.q6 ? 16 : 32));
                if (p.q6)
                    pos += (w - 32) * q * signed_byte(scale);
                else {
                    pos += w * q * scale;
                    neg += q * (int)wm(r,s,j/32);
                }
            }
            unsigned i = s*tile_rows(p)+r/LANES;
            oracle[i][0][r%LANES] = pos;
            oracle[i][1][r%LANES] = neg;
            const float da = 1.0f / inv, dw = half(outer(r,s));
            if (p.q6)
                expected[r] += (float)pos * (da * dw);
            else
                expected[r] += da * (dw * (float)pos - half(minimum(r,s)) * (float)neg);
        }
    }
}

static int32_t value(const slot *out, unsigned plane, unsigned lane)
{
    return 65536*(int32_t)(int16_t)out->words[plane*16+lane] +
           out->words[plane*16+8+lane];
}

#define LANES8(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7)
#define Q4_ADD(l) dst[l] += a * (half(meta[l])*(float)value(out,0,l) - \
                                 half(meta[8+l])*(float)value(out,1,l));
#define Q6_ADD(l) dst[l] += (float)value(out,0,l) * (a*half(meta[l]));
static void __attribute__((noinline)) reduce4(float *dst, const slot *out, const uint16_t *meta, float a)
{
    LANES8(Q4_ADD)
}
static void __attribute__((noinline)) reduce6(float *dst, const slot *out, const uint16_t *meta, float a)
{
    LANES8(Q6_ADD)
}

static void reduce(shape p, unsigned ix)
{
    float *dst = actual + ix%tile_rows(p)*LANES;
    float a = alpha[ix/tile_rows(p)];
    if (p.q6)
        reduce6(dst,&returned[ix],packed.q6[ix].halves+Q6_DMA/2,a);
    else
        reduce4(dst,&returned[ix],packed.q4[ix].halves+Q4_DMA/2,a);
}

typedef struct { unsigned raw, logits, guards; } checks;

static void poison(void)
{
    memset(returned,0xa5,sizeof returned);
    memset(actual,0,sizeof actual);
}

static checks verify(shape p)
{
    checks result = {0};
    unsigned len = p.q6 ? 16 : 32;
    for (unsigned i = 0; i < MAX_TILES; ++i) {
        unsigned live = i < tile_count(p) ? len : 0;
        for (unsigned l = 0; l < live/2; ++l)
            result.raw += value(&returned[i],l/8,l%8) != oracle[i][l/8][l%8];
        for (unsigned j = 0; j < 8; ++j)
            result.guards += (returned[i].before[j] != 0xa5a5) + (returned[i].after[j] != 0xa5a5);
        for (unsigned j = live; j < 32; ++j)
            result.guards += returned[i].words[j] != 0xa5a5;
    }
    for (unsigned j = 0; j < MAX_ROWS; ++j)
        result.logits += bits(actual[j]) != bits(expected[j]);
    return result;
}

#ifndef N64
static void model_tile(shape p, unsigned i)
{
    const uint8_t *w = p.q6 ? packed.q6[i].bytes : packed.q4[i].bytes;
    unsigned s = i/tile_rows(p);
    for (unsigned l = 0; l < LANES; ++l) {
        int32_t pos = 0, neg = 0;
        if (p.q6) {
            for (unsigned j = 0; j < K; ++j) {
                const uint8_t *src = &w[j/4*24+l];
                int lo = (src[8*(j%4/2)] >> (4*(j%2)))&15;
                int hi = (src[16] >> (2*(j%4)))&3;
                pos += (lo + hi*16 - 32) * acts6[s].code[j] *
                       signed_byte(w[1536+8*(j/16)+l]);
            }
        } else {
            for (unsigned g = 0; g < 8; ++g) {
                int32_t dot = 0;
                for (unsigned j = 0; j < 16; ++j) {
                    unsigned k = 32*g + 16*(j/8) + j%8;
                    unsigned q = w[8*(16*g+j)+l];
                    dot += (int)q*acts4[s].pair[k] + (int)(q&15)*acts4[s].pair[k+8];
                }
                pos += (dot/16)*w[1024+8*g+l];
                neg += acts4[s].sum[g]*w[1088+8*g+l];
            }
        }
        returned[i].words[l] = (uint32_t)pos >> 16;
        returned[i].words[8+l] = (uint16_t)pos;
        if (!p.q6) {
            returned[i].words[16+l] = (uint32_t)neg >> 16;
            returned[i].words[24+l] = (uint16_t)neg;
        }
    }
}

int main(void)
{
    for (unsigned k = 0; k < sizeof shapes/sizeof shapes[0]; ++k) {
        shape p = shapes[k];
        make_fixture(p);
        repack(p);
        prepare(p);
        reference(p);
        poison();
        for (unsigned i = 0; i < tile_count(p); ++i) {
            model_tile(p,i);
            reduce(p,i);
        }
        checks c = verify(p);
        if (c.raw || c.logits || c.guards)
            return 1;
        returned[0].words[0] ^= 1;
        returned[0].before[0] ^= 1;
        c = verify(p);
        if (c.raw != 1 || c.guards != 1)
            return 1;
    }
    puts("V6C,HOST,shapes=4,raw=1536,logits=384,ok=1");
    return 0;
}

#else
#include <libdragon.h>
#include <rsp.h>
#include "sdk/crash_recovery.h"
#include "sdk/common/t64_status.h"
#include "sdk/sc64aux.h"

extern const uint8_t q4_start[],q4_end[],q6_start[],q6_end[];
static _Alignas(16) const uint16_t q4_const[8] = {0x0f00,16,256,1};
static _Alignas(16) const uint16_t q6_const[16] = {
    0x0f00,0xf000,0x0300,0x0c00,0x3000,0xc000,0,0,
    256,1024,4096,16384,16,0x8000,1,0,
};

typedef struct { unsigned in, launch, reduce, wait, out, lo, hi; } trace;
static trace detail[MAX_TILES];
typedef struct { unsigned wall, act, drain; } spans;
static unsigned completed;

static uint32_t count(void)
{
    uint32_t a;
    __asm__ volatile ("mfc0 %0,$9" : "=r"(a) :: "memory");
    return a;
}

static __attribute__((noreturn)) void finish(unsigned errors)
{
    if (errors) {
        *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
        MEMORY_BARRIER();
    }
    t64_status_update(&(t64_status_data){
        .phase="Done", .verification=errors ? "FAIL" : "PASS",
    });
    debugf("V6C,END,cases=%u,errors=%u\n",completed,errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}

static void fail(const char *why)
{
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    debugf("V6C,FAIL,reason=%s\n",why);
    finish(1);
}

static void sp_dma_wait(unsigned mask, unsigned target)
{
    const uint32_t start = count();
    while ((*SP_STATUS & mask) != target)
        if (count()-start > TICKS_FROM_MS(250))
            fail("sp_dma");
}

static void dma(unsigned sp, const void *ram, unsigned bytes, bool output)
{
    const unsigned mask = SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL;
    sp_dma_wait(mask|SP_STATUS_HALTED,SP_STATUS_HALTED);
    *SP_DMA_SPADDR = sp;
    *SP_DMA_RAMADDR = PhysicalAddr(ram);
    if (output)
        *SP_DMA_WRLEN = bytes-1;
    else
        *SP_DMA_RDLEN = bytes-1;
    sp_dma_wait(mask,0);
}

static void load_setup(shape p)
{
    if (p.q6) {
        dma(0x1000,q6_start,(unsigned)(q6_end-q6_start),false);
        dma(0xfa0,q6_const,sizeof q6_const,false);
    } else {
        dma(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
        dma(0xfa0,q4_const,sizeof q4_const,false);
    }
}

static __attribute__((noinline)) spans run(shape p, bool stamped)
{
    spans times = {0};
    uint32_t start = count();
    unsigned in = p.q6 ? Q6_DMA : Q4_DMA, out = p.q6 ? 32 : 64;
    unsigned weight = p.q6 ? 0x240 : 0x640, dest = p.q6 ? 0xf60 : 0xe00;
    unsigned rows = tile_rows(p), n = tile_count(p);
    for (unsigned i = 0; i < n; ++i) {
        if (i%rows == 0) {
            uint32_t a = count();
            if (p.q6)
                dma(0,&acts6[i/rows],sizeof(act6),false);
            else
                dma(0,&acts4[i/rows],sizeof(act4),false);
            times.act += count()-a;
        }
        uint32_t mark = stamped ? count() : 0;
        dma(weight,p.q6 ? packed.q6[i].bytes : packed.q4[i].bytes,in,false);
        trace *t = &detail[i];
        if (stamped) {
            uint32_t now = count();
            t->in = now-mark;
            mark = now;
        }
        SP_DMEM[CONFIG/4] = 0;
        SP_DMEM[CONFIG/4+1] = weight;
        SP_DMEM[CONFIG/4+2] = dest;
        SP_DMEM[CONFIG/4+3] = p.q6 ? 16 : 8;
        *SP_PC = p.q6 ? 0x20 : 0;
        uint32_t before_launch = stamped ? count() : 0;
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
        uint32_t after_launch = stamped ? count() : 0;
        if (i)
            reduce(p,i-1);
        uint32_t join = count();
        const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
        uint32_t busy = 0;
        for (;;) {
            uint32_t observed = count();
            if ((*SP_STATUS & done) == done)
                break;
            busy = observed;
            if (observed-join > TICKS_FROM_MS(250))
                fail("sp_exec");
        }
        if (stamped) {
            uint32_t now = count();
            t->launch = after_launch-mark;
            t->reduce = join-after_launch;
            t->wait = now-join;
            t->lo = busy ? busy-after_launch : 0;
            t->hi = now-before_launch;
            mark = now;
        }
        dma(dest,returned[i].words,out,true);
        data_cache_hit_invalidate(returned[i].words,out);
        if (stamped)
            t->out = count()-mark;
    }
    uint32_t drain = count();
    reduce(p,n-1);
    sp_dma_wait(SP_STATUS_HALTED | SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL,SP_STATUS_HALTED);
    uint32_t end = count();
    times.wall = end-start;
    times.drain = end-drain;
    return times;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_consumer_v1","v6cons27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 consumer"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    debugf("V6C,BOOT,build=v6cons27,memory=%u\n",(unsigned)get_memory_size());
    debugf("V6C,PLAN,shapes=gup4/dn4/dn6/head6,arms=lssl,cases=16,pi=0\n");
    for (unsigned k = 0; k < sizeof shapes/sizeof shapes[0]; ++k) {
        shape p = shapes[k];
        make_fixture(p);
        unsigned n = tile_count(p), bytes = p.q6 ? Q6_DMA : Q4_DMA;
        unsigned out = p.q6 ? 32 : 64, act = p.q6 ? sizeof(act6) : sizeof(act4);
        uint32_t a = count();
        repack(p);
        data_cache_hit_writeback(&packed,n*(p.q6 ? sizeof(tile6) : sizeof(tile4)));
        unsigned repack_time = count()-a;
        a = count();
        prepare(p);
        if (p.q6)
            data_cache_hit_writeback(acts6,p.slabs*sizeof(act6));
        else
            data_cache_hit_writeback(acts4,p.slabs*sizeof(act4));
        unsigned act_time = count()-a;
        a = count();
        load_setup(p);
        unsigned setup = count()-a;
        reference(p);
        debugf("V6C,PREP,shape=%s,rows=%u,cols=%u,matrices=%u,native=%u,packed=%u,repack=%u,act=%u,setup=%u\n",
               p.name,p.rows,p.slabs*K,p.matrices,n*LANES*block_bytes(p),
               n*(p.q6 ? 1680 : 1184),repack_time,act_time,setup);
        for (unsigned j = 0; j < 4; ++j) {
            unsigned id = 4*k+j;
            bool stamped = j == 1 || j == 2;
            poison();
            data_cache_hit_writeback_invalidate(returned,sizeof returned);
            spans t = run(p,stamped);
            checks c = verify(p);
            unsigned errors = c.raw+c.logits+c.guards;
            debugf("V6C,CASE,id=%u,shape=%s,arm=%c,tiles=%u,in=%u,out=%u,wall=%u,act=%u,drain=%u\n",
                   id,p.name,stamped?'s':'l',n,n*bytes+p.slabs*act,n*out,t.wall,t.act,t.drain);
            if (stamped)
                for (unsigned i = 0; i < n; ++i) {
                    trace q = detail[i];
                    debugf("V6C,TILE,id=%u,tile=%u,in=%u,launch=%u,reduce=%u,wait=%u,out=%u,lo=%u,hi=%u\n",
                           id,i,q.in,q.launch,q.reduce,q.wait,q.out,q.lo,q.hi);
                }
            debugf("V6C,CHECK,id=%u,raw=%u,logits=%u,guards=%u,errors=%u,ok=%u\n",
                   id,n*(p.q6 ? 8 : 16),p.rows*p.matrices,c.guards,errors,!errors);
            if (errors) {
                debugf("V6C,FAIL,reason=oracle,raw=%u,logits=%u\n",c.raw,c.logits);
                finish(errors);
            }
            ++completed;
        }
    }
    finish(0);
}
#endif
