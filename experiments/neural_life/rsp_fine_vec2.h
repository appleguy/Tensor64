/* V20 exact vectorized 64x8 excitable tissue ABI. RSPQ overlay own symbol.
 * 72-wide u16 halo, meta u16 (seed<<8|energy), output u16 (phase<<8|energy).
 * Each task processes 512 cells. BSS 1440+1024+1024 = 3488 B; RSPQ
 * overlay data ~552B. Total DMEM footprint <4096B, verified at build.
 */
#ifndef T64_LIFE_RSP_FINE_VEC2_H
#define T64_LIFE_RSP_FINE_VEC2_H
#ifndef LIFE_VEC2_FAST_SCATTER
#define LIFE_VEC2_FAST_SCATTER 0
#endif
#ifndef LIFE_VEC2_PACK_V2
#define LIFE_VEC2_PACK_V2 0
#endif
#ifndef LIFE_VEC2_PACK_U4
#define LIFE_VEC2_PACK_U4 0
#endif
#ifndef LIFE_VEC2_PACK_CDE
#define LIFE_VEC2_PACK_CDE 0
#endif
#ifndef LIFE_VEC2_PACK_DELAY
#define LIFE_VEC2_PACK_DELAY 0
#endif
#ifndef LIFE_VEC2_PACK_EAGER_WB
#define LIFE_VEC2_PACK_EAGER_WB 0
#endif
#ifndef LIFE_VEC2_INVAL_POSTFLUSH
#define LIFE_VEC2_INVAL_POSTFLUSH 0
#endif
#ifndef LIFE_VEC2_RSP_PROBE
#define LIFE_VEC2_RSP_PROBE 0
#endif
#if LIFE_VEC2_PACK_EAGER_WB && !LIFE_VEC2_PACK_V2
#error "LIFE_VEC2_PACK_EAGER_WB requires LIFE_VEC2_PACK_V2"
#endif
#ifndef LIFE_VEC2_SCATTER_BYTE
#define LIFE_VEC2_SCATTER_BYTE 0
#endif
#ifndef LIFE_VEC2_DIRECT_SCATTER
#define LIFE_VEC2_DIRECT_SCATTER 0
#endif
#ifndef LIFE_VEC2_RSP_META
#define LIFE_VEC2_RSP_META 0
#endif
#ifndef LIFE_VEC2_ODD_COPY
#define LIFE_VEC2_ODD_COPY 0
#endif
#ifndef LIFE_PACK_TIMERS
#define LIFE_PACK_TIMERS 0
#endif
#if LIFE_PACK_TIMERS
#include <libdragon.h>
extern uint32_t life_pack_t[4];
#endif
#if LIFE_VEC2_RSP_META && (!LIFE_VEC2_PACK_V2 || !LIFE_VEC2_DIRECT_SCATTER)
#error "LIFE_VEC2_RSP_META requires LIFE_VEC2_PACK_V2 and LIFE_VEC2_DIRECT_SCATTER"
#endif
#if LIFE_VEC2_PACK_V2 && (!LIFE_DIAG_GATE || LIFE_MIX_NUCLEATION)
#error "LIFE_VEC2_PACK_V2 requires LIFE_DIAG_GATE=1 and LIFE_MIX_NUCLEATION=0"
#endif
#include "fine_world.h"
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#define LF2_W 64
#define LF2_H 8
#define LF2_STRIDE 72
#define LF2_CELLS (LF2_W*LF2_H)
#define LF2_HALO_BYTES ((LF2_H+2)*LF2_STRIDE*2)
typedef struct {
    uint16_t halo[(LF2_H+2)*LF2_STRIDE];
    uint16_t meta[LF2_CELLS];
} lf2_input_t;
typedef struct { uint16_t encoded[LF2_CELLS]; } lf2_output_t;
_Static_assert(sizeof(lf2_input_t)==2464,"input ABI");
_Static_assert(sizeof(lf2_output_t)==1024,"output ABI");
_Static_assert(offsetof(lf2_input_t,meta)==1440,"metadata DMA offset");
#ifndef LIFE_VEC2_WAIT_INLINE
#define LIFE_VEC2_WAIT_INLINE 0
#endif
#if LIFE_VEC2_DIRECT_SCATTER
_Static_assert(LIFE_FINE_W==512 && LF2_W==64 && LF2_H==8,
               "direct scatter kernel DMA geometry");
#endif
#if LIFE_VEC2_RSP_META
/* Raw-phase RSP-meta packet staged in the same 2464-byte lf2_input_t buffer:
 * phase rows 0..719 (10x72 raw bytes, [left][64 bytes][right][6 pad]),
 * raw energy 720..1231 (8x64), 32 macro limits 1232..1263, and the 13-bit
 * starting hash 1264..1265 big-endian plus 14 pad bytes. The RSP DMAs these
 * 1280 bytes (80 cache lines) into LF2_HALO, builds LF2_META, then expands
 * the phase bytes to the u16 halo in place. */
#define LF2_RSP_PACKET_BYTES 1280
typedef struct {
    uint8_t phase[LF2_H+2][LF2_STRIDE];
    uint8_t energy[LF2_H*LF2_W];
    uint8_t limits[LF2_H*4];
    uint8_t hash0[2];
    uint8_t hash_pad[14];
} lf2_rsp_packet_t;
_Static_assert(sizeof(lf2_rsp_packet_t)==LF2_RSP_PACKET_BYTES,"rsp meta packet size");
_Static_assert(sizeof(lf2_rsp_packet_t)==80*16,"rsp meta packet cache lines");
_Static_assert(sizeof(lf2_rsp_packet_t)<=sizeof(lf2_input_t),"rsp meta packet fits input ABI");
_Static_assert(offsetof(lf2_rsp_packet_t,energy)==720,"rsp meta energy offset");
_Static_assert(offsetof(lf2_rsp_packet_t,limits)==1232,"rsp meta limits offset");
_Static_assert(offsetof(lf2_rsp_packet_t,hash0)==1264,"rsp meta hash offset");
/* LIFE_TILE_DICE: the dice of a cell are the low 13 bits of i*747796405+..., so
 * they repeat every 1024 cells = two rows of 512, which combs vertical stripes
 * into the colonies. With this flag each 64x8 tile gets its own well-mixed start
 * and the RSP steps rows by 3481 instead of 2560: no stripes, no extra work. */
#ifndef LIFE_TILE_DICE
#define LIFE_TILE_DICE 0
#endif
static inline uint32_t lf2_dice_start(int tx,int ty,uint32_t generation){
#if LIFE_TILE_DICE
    uint32_t t=((uint32_t)((ty>>3)*8+(tx>>6)+1)*0x9e3779b1u)^((generation+1u)*0x85ebca6bu);
    t=(t^(t>>15))*0x2c1b3c6du;
    return (t^(t>>13))&0x1fffu;
#else
    return (((uint32_t)ty*(uint32_t)LIFE_FINE_W+(uint32_t)tx)*747796405u+generation*2891336453u)&0x1fffu;
#endif
}
static inline uint64_t lf2_load_be64(const uint8_t *p){
    uint64_t v;memcpy(&v,p,8);return LIFE_CPU_BE64(v);
}
static inline void lf2_store_be64(uint8_t *p,uint64_t v){
    v=LIFE_CPU_BE64(v);memcpy(p,&v,8);
}
#endif

static inline void lf2_pack(lf2_input_t *dst,
       const uint8_t *phase,const uint8_t *energy,const uint8_t *driver,
       uint32_t generation,int tx,int ty){
    memset(dst,0,sizeof(*dst));
#if LIFE_VEC2_RSP_META
    lf2_rsp_packet_t *pkt=(lf2_rsp_packet_t*)(void*)dst;
    for(int y=0;y<LF2_H+2;y++){
       int gy=(ty+y-1+LIFE_FINE_H)%LIFE_FINE_H;
       for(int x=0;x<LF2_W+2;x++){
          int gx=(tx+x-1+LIFE_FINE_W)%LIFE_FINE_W;
          pkt->phase[y][x]=(uint8_t)(phase[gy*LIFE_FINE_W+gx]&15u);
       }
    }
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        memcpy(pkt->energy+(size_t)y*LF2_W,
               energy+(size_t)(ty+y)*LIFE_FINE_W+tx,LF2_W);
        int gy=ty+y;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        uint8_t *lrow=pkt->limits+(size_t)y*4;
        for(unsigned mg=0;mg<4u;mg++){
            unsigned drv=macrorow[((unsigned)tx+mg*16u)/cell_w];
            lrow[mg]=(uint8_t)((drv>56u)?(drv>>5):0u);
        }
    }
    uint32_t h0=lf2_dice_start(tx,ty,generation);
    pkt->hash0[0]=(uint8_t)(h0>>8);
    pkt->hash0[1]=(uint8_t)h0;
#else
    for(int y=0;y<LF2_H+2;y++){
       int gy=(ty+y-1+LIFE_FINE_H)%LIFE_FINE_H;
       for(int x=0;x<LF2_W+2;x++){
          int gx=(tx+x-1+LIFE_FINE_W)%LIFE_FINE_W;
          dst->halo[y*LF2_STRIDE+x]=(uint16_t)(phase[gy*LIFE_FINE_W+gx]&15u);
       }
    }
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        int gx=tx+x,gy=ty+y,i=gy*LIFE_FINE_W+gx;
        unsigned drv=driver[(gy*32/LIFE_FINE_H)*32+(gx*32/LIFE_FINE_W)];
        uint32_t hash=life_fine_nucleation_hash((uint32_t)i*747796405u +
                       generation*2891336453u);
        unsigned seed=(drv>56 && (hash&1023u)<(drv>>5));
        dst->meta[y*LF2_W+x]=(uint16_t)((life_fine_diag_gate(hash)<<9)|(seed<<8)|energy[i]);
    }
#endif
}
/* Efficient CPU packet producer: 66 live halo words per 72-word row,
 * only six padding words cleared. Per-row hash and macro coordinate base
 * are computed once; hash increments by the exact 32-bit cell multiplier.
 * Must be byte-exact with lf2_pack including deterministic zero padding. */
static inline uint32_t lf2_meta_cell(uint32_t hash,unsigned active,unsigned thr,unsigned energy){
    uint32_t nh=life_fine_nucleation_hash(hash);
    unsigned gate=life_fine_diag_gate(nh);
    unsigned seed=active&&((nh&0x3ffu)<thr);
    return energy|(seed<<8)|(gate<<9);
}
#if LIFE_VEC2_PACK_V2
#if LIFE_VEC2_PACK_CDE
/* The 2464-byte input packet is fully overwritten every tile. Allocate each
 * 16-byte destination line dirty-exclusive (CACHE 0x0D) immediately before
 * its stores so a direct-mapped store miss does not pay an RDRAM line fill.
 * Host builds (no CACHE instruction) are unchanged. */
static inline void lf2_cde_line(const void *p){
#if defined(__mips__)
    __asm__ __volatile__("cache 0x0d,0(%0)" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
static inline void lf2_cde_halo_row(void *row){
#if defined(__mips__)
    const char *p=(const char*)row;
    __asm__ __volatile__(
        "cache 0x0d,0(%0)\n\t"
        "cache 0x0d,16(%0)\n\t"
        "cache 0x0d,32(%0)\n\t"
        "cache 0x0d,48(%0)\n\t"
        "cache 0x0d,64(%0)\n\t"
        "cache 0x0d,80(%0)\n\t"
        "cache 0x0d,96(%0)\n\t"
        "cache 0x0d,112(%0)\n\t"
        "cache 0x0d,128(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)row;
#endif
}
static inline void lf2_cde_meta_group(void *p){
#if defined(__mips__)
    __asm__ __volatile__(
        "cache 0x0d,0(%0)\n\t"
        "cache 0x0d,16(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
static inline void lf2_cde_lines4(void *p){
#if defined(__mips__)
    __asm__ __volatile__(
        "cache 0x0d,0(%0)\n\t"
        "cache 0x0d,16(%0)\n\t"
        "cache 0x0d,32(%0)\n\t"
        "cache 0x0d,48(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
static inline void lf2_cde_lines3(void *p){
#if defined(__mips__)
    __asm__ __volatile__(
        "cache 0x0d,0(%0)\n\t"
        "cache 0x0d,16(%0)\n\t"
        "cache 0x0d,32(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
/* Raw phase rows are 72 bytes: even rows start on a line boundary and open
 * five lines (the fifth is half-written); odd rows start half a line in and
 * open four new lines after completing the previous row's partial line. */
static inline void lf2_cde_phase_even(void *row){
#if defined(__mips__)
    const char *p=(const char*)row;
    __asm__ __volatile__(
        "cache 0x0d,0(%0)\n\t"
        "cache 0x0d,16(%0)\n\t"
        "cache 0x0d,32(%0)\n\t"
        "cache 0x0d,48(%0)\n\t"
        "cache 0x0d,64(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)row;
#endif
}
static inline void lf2_cde_phase_odd(void *row){
#if defined(__mips__)
    const char *p=(const char*)row;
    __asm__ __volatile__(
        "cache 0x0d,0(%0)\n\t"
        "cache 0x0d,16(%0)\n\t"
        "cache 0x0d,32(%0)\n\t"
        "cache 0x0d,48(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)row;
#endif
}
#endif
#if LIFE_VEC2_PACK_EAGER_WB
/* Writeback-invalidate each completed 16-byte line during pack instead of
 * leaving 154 dirty lines resident for lf2_submit_direct_slot. Overlaps the
 * RDRAM writeback with subsequent packing and frees cache lines immediately. */
static inline void lf2_wb_halo_row(void *row){
#if defined(__mips__)
    const char *p=(const char*)row;
    __asm__ __volatile__(
        "cache 0x15,0(%0)\n\t"
        "cache 0x15,16(%0)\n\t"
        "cache 0x15,32(%0)\n\t"
        "cache 0x15,48(%0)\n\t"
        "cache 0x15,64(%0)\n\t"
        "cache 0x15,80(%0)\n\t"
        "cache 0x15,96(%0)\n\t"
        "cache 0x15,112(%0)\n\t"
        "cache 0x15,128(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)row;
#endif
}
static inline void lf2_wb_meta_group(void *p){
#if defined(__mips__)
    __asm__ __volatile__(
        "cache 0x15,0(%0)\n\t"
        "cache 0x15,16(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
static inline void lf2_wb_lines4(void *p){
#if defined(__mips__)
    __asm__ __volatile__(
        "cache 0x15,0(%0)\n\t"
        "cache 0x15,16(%0)\n\t"
        "cache 0x15,32(%0)\n\t"
        "cache 0x15,48(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
static inline void lf2_wb_lines3(void *p){
#if defined(__mips__)
    __asm__ __volatile__(
        "cache 0x15,0(%0)\n\t"
        "cache 0x15,16(%0)\n\t"
        "cache 0x15,32(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)p;
#endif
}
/* Complete phase cache lines: even rows finish four full lines (the fifth
 * waits for the next odd row); odd rows finish the carried partial line and
 * four new full lines. */
static inline void lf2_wb_phase_even(void *row){
#if defined(__mips__)
    const char *p=(const char*)row;
    __asm__ __volatile__(
        "cache 0x15,0(%0)\n\t"
        "cache 0x15,16(%0)\n\t"
        "cache 0x15,32(%0)\n\t"
        "cache 0x15,48(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)row;
#endif
}
static inline void lf2_wb_phase_odd(void *row){
#if defined(__mips__)
    const char *p=(const char*)row-8;
    __asm__ __volatile__(
        "cache 0x15,0(%0)\n\t"
        "cache 0x15,16(%0)\n\t"
        "cache 0x15,32(%0)\n\t"
        "cache 0x15,48(%0)\n\t"
        "cache 0x15,64(%0)\n\t" :: "r"(p) : "memory");
#else
    (void)row;
#endif
}
#endif
/* V32 meta producer for LIFE_DIAG_GATE=1, LIFE_MIX_NUCLEATION=0:
 * - drv/active/limit are hoisted to one macro cell (16 fine cells);
 * - limit folds active into the threshold (inactive => limit 0), removing
 *   the per-cell active AND;
 * - 16 cells are unrolled per macro cell, storing four direct u16 halfwords
 *   per group instead of packing pairs into 64-bit words.
 * The low 13 hash bits fully determine gate and seed, so values are exact. */
static inline uint32_t lf2_meta_cell_v2(uint32_t h,unsigned limit,unsigned energy){
    uint32_t x=h^0xa70c0a1du;
    unsigned gate=(unsigned)((x&0x1c00u)==0u);
    unsigned seed=(unsigned)((x&0x3ffu)<limit);
    return energy|(seed<<8)|(gate<<9);
}
static inline void lf2_pack_fast(lf2_input_t *dst,
       const uint8_t *phase,const uint8_t *energy,const uint8_t *driver,
       uint32_t generation,int tx,int ty){
    const unsigned mask=(unsigned)(LIFE_FINE_W-1);
#if LIFE_PACK_TIMERS
    uint32_t _pt0=TICKS_READ();
#endif
#if LIFE_VEC2_RSP_META
    lf2_rsp_packet_t *pkt=(lf2_rsp_packet_t*)(void*)dst;
    for(int y=0;y<LF2_H+2;y++){
        int gy=ty+y-1;
        if(gy<0)gy+=LIFE_FINE_H;
        else if(gy>=LIFE_FINE_H)gy-=LIFE_FINE_H;
        uint8_t *row=pkt->phase[y];
        const uint8_t *prow=phase+(size_t)gy*LIFE_FINE_W;
        const uint8_t *p=prow+tx;
#if LIFE_VEC2_PACK_CDE
        if(!(y&1))lf2_cde_phase_even(row);
        else lf2_cde_phase_odd(row+8);
#endif
        uint64_t s0=lf2_load_be64(p+0),s1=lf2_load_be64(p+8);
        uint64_t s2=lf2_load_be64(p+16),s3=lf2_load_be64(p+24);
        uint64_t s4=lf2_load_be64(p+32),s5=lf2_load_be64(p+40);
        uint64_t s6=lf2_load_be64(p+48),s7=lf2_load_be64(p+56);
        uint64_t left=(uint64_t)prow[(unsigned)(tx+LIFE_FINE_W-1)&mask];
        uint64_t right=(uint64_t)prow[(unsigned)(tx+LF2_W)&mask];
        lf2_store_be64(row+0,(left<<56)|(s0>>8));
        lf2_store_be64(row+8,(s0<<56)|(s1>>8));
        lf2_store_be64(row+16,(s1<<56)|(s2>>8));
        lf2_store_be64(row+24,(s2<<56)|(s3>>8));
        lf2_store_be64(row+32,(s3<<56)|(s4>>8));
        lf2_store_be64(row+40,(s4<<56)|(s5>>8));
        lf2_store_be64(row+48,(s5<<56)|(s6>>8));
        lf2_store_be64(row+56,(s6<<56)|(s7>>8));
        lf2_store_be64(row+64,(s7<<56)|(right<<48));
#if LIFE_VEC2_PACK_EAGER_WB
        if(!(y&1))lf2_wb_phase_even(row);
        else lf2_wb_phase_odd(row);
#endif
    }
#if LIFE_PACK_TIMERS
    uint32_t _pt1=TICKS_READ(); life_pack_t[0]+=(uint32_t)(_pt1-_pt0); _pt0=_pt1;
#endif
    for(int y=0;y<LF2_H;y++){
        uint8_t *drow=pkt->energy+(size_t)y*LF2_W;
        const uint8_t *srow=energy+(size_t)(ty+y)*LIFE_FINE_W+tx;
#if LIFE_VEC2_PACK_CDE
        lf2_cde_lines4(drow);
#endif
        for(int i=0;i<LF2_W;i+=8){
            uint64_t v;memcpy(&v,srow+i,8);memcpy(drow+i,&v,8);
        }
#if LIFE_VEC2_PACK_EAGER_WB
        lf2_wb_lines4(drow);
#endif
    }
#if LIFE_PACK_TIMERS
    _pt1=TICKS_READ(); life_pack_t[1]+=(uint32_t)(_pt1-_pt0); _pt0=_pt1;
#endif
#if LIFE_VEC2_PACK_CDE
    lf2_cde_lines3(pkt->limits);
#endif
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    const unsigned gbase=(unsigned)tx/cell_w;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        uint32_t w;memcpy(&w,macrorow+gbase,4);w=LIFE_CPU_BE32(w);
        unsigned d0=w>>24,d1=(w>>16)&255u,d2=(w>>8)&255u,d3=w&255u;
        uint32_t out=((d0>56u?(d0>>5):0u)<<24)|
                     ((d1>56u?(d1>>5):0u)<<16)|
                     ((d2>56u?(d2>>5):0u)<<8)|
                      (d3>56u?(d3>>5):0u);
        out=LIFE_CPU_BE32(out);
        memcpy(pkt->limits+(size_t)y*4,&out,4);
    }
#if LIFE_PACK_TIMERS
    _pt1=TICKS_READ(); life_pack_t[2]+=(uint32_t)(_pt1-_pt0); _pt0=_pt1;
#endif
    uint32_t h0=lf2_dice_start(tx,ty,generation);
    uint64_t hv=((uint64_t)((h0>>8)&255u)<<56)|
                ((uint64_t)(h0&255u)<<48);
    lf2_store_be64((uint8_t*)pkt->hash0,hv);
    lf2_store_be64((uint8_t*)pkt->hash0+8,0);
#if LIFE_VEC2_PACK_EAGER_WB
    lf2_wb_lines3(pkt->limits);
#endif
#if LIFE_PACK_TIMERS
    _pt1=TICKS_READ(); life_pack_t[3]+=(uint32_t)(_pt1-_pt0);
#endif
#else
    for(int y=0;y<LF2_H+2;y++){
        int gy=ty+y-1;
        if(gy<0)gy+=LIFE_FINE_H;
        else if(gy>=LIFE_FINE_H)gy-=LIFE_FINE_H;
        uint16_t *row=dst->halo+(size_t)y*LF2_STRIDE;
        const uint8_t *prow=phase+(size_t)gy*LIFE_FINE_W;
        const uint8_t *p=prow+tx;
#if LIFE_VEC2_PACK_CDE
        lf2_cde_halo_row(row);
#endif
        /* Phase values are 0..15 for every writer; no mask needed. */
        row[0]=(uint16_t)prow[(unsigned)(tx+LIFE_FINE_W-1)&mask];
        for(int x=0;x<LF2_W;x+=4){
            uint32_t w;memcpy(&w,p+x,4);w=LIFE_CPU_BE32(w);
            row[x+1]=(uint16_t)(w>>24);
            row[x+2]=(uint16_t)((w>>16)&255u);
            row[x+3]=(uint16_t)((w>>8)&255u);
            row[x+4]=(uint16_t)(w&255u);
        }
        row[LF2_W+1]=(uint16_t)prow[(unsigned)(tx+LF2_W)&mask];
        memset(row+LF2_W+2,0,(LF2_STRIDE-(LF2_W+2))*sizeof(*row));
#if LIFE_VEC2_PACK_EAGER_WB
        lf2_wb_halo_row(row);
#endif
    }
#if LIFE_PACK_TIMERS
    uint32_t _pt1=TICKS_READ(); life_pack_t[0]+=(uint32_t)(_pt1-_pt0);
#endif
    const uint32_t genbase=generation*2891336453u;
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        const uint8_t *erow=energy+(size_t)base;
        uint32_t h=(uint32_t)base*747796405u+genbase;
        uint16_t *mrow=dst->meta+(size_t)y*LF2_W;
        for(unsigned mx=0;mx<(unsigned)LF2_W;mx+=16u){
            unsigned drv=macrorow[(unsigned)(tx+mx)/cell_w];
            unsigned limit=(drv>56u)?(drv>>5):0u;
#if LIFE_VEC2_PACK_CDE
            lf2_cde_meta_group(mrow+mx);
#endif
            /* Rolled 16-cell inner loop: 15 instructions per cell with the
             * macro threshold hoisted; avoids GCC unrolling and spilling
             * constants into a 232-byte stack frame. */
#if LIFE_VEC2_PACK_U4
            /* Four cells per iteration removes three branch/pointer updates
             * and lets stores use fixed offsets. Keep the outer loop rolled so
             * GCC does not blow the 80-byte stack frame. */
            for(unsigned k=0;k<16u;k+=4u){
                unsigned e0=erow[mx+k],e1=erow[mx+k+1];
                unsigned e2=erow[mx+k+2],e3=erow[mx+k+3];
                uint32_t h1=h+747796405u;
                uint32_t h2=h1+747796405u;
                uint32_t h3=h2+747796405u;
                mrow[mx+k]=(uint16_t)lf2_meta_cell_v2(h,limit,e0);
                mrow[mx+k+1]=(uint16_t)lf2_meta_cell_v2(h1,limit,e1);
                mrow[mx+k+2]=(uint16_t)lf2_meta_cell_v2(h2,limit,e2);
                mrow[mx+k+3]=(uint16_t)lf2_meta_cell_v2(h3,limit,e3);
                h=h3+747796405u;
            }
#else
            for(unsigned k=0;k<16u;k++){
                mrow[mx+k]=(uint16_t)lf2_meta_cell_v2(h,limit,erow[mx+k]);
                h+=747796405u;
            }
#endif
#if LIFE_VEC2_PACK_EAGER_WB
            lf2_wb_meta_group(mrow+mx);
#endif
        }
    }
#endif /* LIFE_VEC2_RSP_META */
}
#else
static inline void lf2_pack_fast(lf2_input_t *dst,
       const uint8_t *phase,const uint8_t *energy,const uint8_t *driver,
       uint32_t generation,int tx,int ty){
    const unsigned mask=(unsigned)(LIFE_FINE_W-1);
    for(int y=0;y<LF2_H+2;y++){
        int gy=ty+y-1;
        if(gy<0)gy+=LIFE_FINE_H;
        else if(gy>=LIFE_FINE_H)gy-=LIFE_FINE_H;
        uint16_t *row=dst->halo+(size_t)y*LF2_STRIDE;
        const uint8_t *prow=phase+(size_t)gy*LIFE_FINE_W;
        const uint8_t *p=prow+tx;
        row[0]=(uint16_t)(prow[(unsigned)(tx+LIFE_FINE_W-1)&mask]&15u);
        /* Four aligned phase bytes per load, nibble-expanded to u16 lane words. */
        for(int x=0;x<LF2_W;x+=4){
            uint32_t w;memcpy(&w,p+x,4);w=LIFE_CPU_BE32(w);
            row[x+1]=(uint16_t)((w>>24)&15u);
            row[x+2]=(uint16_t)((w>>16)&15u);
            row[x+3]=(uint16_t)((w>>8)&15u);
            row[x+4]=(uint16_t)(w&15u);
        }
        row[LF2_W+1]=(uint16_t)(prow[(unsigned)(tx+LF2_W)&mask]&15u);
        memset(row+LF2_W+2,0,(LF2_STRIDE-(LF2_W+2))*sizeof(*row));
    }
    const uint32_t genbase=generation*2891336453u;
    const unsigned cell_w=(unsigned)LIFE_FINE_W/32u;
    for(int y=0;y<LF2_H;y++){
        int gy=ty+y,base=gy*LIFE_FINE_W+tx;
        const uint8_t *macrorow=driver+((unsigned)gy*32u/LIFE_FINE_H)*32u;
        const uint8_t *erow=energy+(size_t)base;
        uint32_t h=(uint32_t)base*747796405u+genbase;
        uint16_t *mrow=dst->meta+(size_t)y*LF2_W;
        for(unsigned mx=0;mx<(unsigned)LF2_W;mx+=4u){
            unsigned drv=macrorow[(unsigned)(tx+mx)/cell_w];
            unsigned active=(unsigned)(drv>56u),thr=drv>>5;
            uint32_t ew;memcpy(&ew,erow+mx,4);ew=LIFE_CPU_BE32(ew);
            uint32_t m0=lf2_meta_cell(h,active,thr,(ew>>24)&255u);
            uint32_t m1=lf2_meta_cell(h+747796405u,active,thr,(ew>>16)&255u);
            uint32_t m2=lf2_meta_cell(h+2u*747796405u,active,thr,(ew>>8)&255u);
            uint32_t m3=lf2_meta_cell(h+3u*747796405u,active,thr,ew&255u);
            h+=4u*747796405u;
            uint32_t w01=LIFE_CPU_U16PAIR32((m0<<16)|m1);
            uint32_t w23=LIFE_CPU_U16PAIR32((m2<<16)|m3);
            memcpy(mrow+mx,&w01,4);
            memcpy(mrow+mx+2,&w23,4);
        }
    }
}
#endif
#if LIFE_VEC2_RSP_META
static inline unsigned lf2_rsp_packet_meta(const lf2_input_t *src,int y,int x){
    const lf2_rsp_packet_t *pkt=(const lf2_rsp_packet_t*)(const void*)src;
    uint32_t h0=((uint32_t)pkt->hash0[0]<<8)|(uint32_t)pkt->hash0[1];
    uint32_t h=(h0+(uint32_t)(y*LIFE_FINE_W+x)*747796405u)&0x1fffu;
    uint32_t xb=h^0x0a1du;
    unsigned gate=((xb&0x1c00u)==0u);
    unsigned limit=(unsigned)pkt->limits[y*4+(x>>4)];
    unsigned seed=((xb&0x3ffu)<limit);
    return (unsigned)pkt->energy[y*LF2_W+x]|(seed<<8)|(gate<<9);
}
#endif
static inline void lf2_oracle(const lf2_input_t *src,lf2_output_t *dst){
#if LIFE_VEC2_RSP_META
    const lf2_rsp_packet_t *pkt=(const lf2_rsp_packet_t*)(const void*)src;
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        unsigned phase=pkt->phase[y+1][x+1]&15u,ahead=(phase+1u)&15u;
        unsigned count=0;
        int i=y*LF2_W+x;
        unsigned meta=lf2_rsp_packet_meta(src,y,x);
        const unsigned gate=(meta&512u)!=0u;
        for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)
            if((dy||dx)&&((dy&&dx)?gate:1u))
                count+=(pkt->phase[y+1+dy][x+1+dx]==ahead);
        int seed=(meta&256u)!=0u;
        unsigned kick=count?(45+count*20):0u;
        if(seed&&kick<140)kick=140;
        unsigned after=((meta&255u)*13u+kick*3u+8u)>>4;
        unsigned newer=(count||seed)?ahead:phase;
        dst->encoded[i]=(uint16_t)((newer<<8)|after);
    }
#else
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        int base=(y+1)*LF2_STRIDE+x+1;
        unsigned phase=src->halo[base]&15u,ahead=(phase+1u)&15u;
        unsigned count=0;
        int i=y*LF2_W+x;
        unsigned meta=src->meta[i];
        const unsigned gate=(meta&512u)!=0u;
        for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)
            if((dy||dx)&&((dy&&dx)?gate:1u))count+=(src->halo[base+dy*LF2_STRIDE+dx]==ahead);
        int seed=(meta&256u)!=0u;
        unsigned kick=count?(45+count*20):0u;
        if(seed&&kick<140)kick=140;
        unsigned after=((meta&255u)*13u+kick*3u+8u)>>4;
        unsigned newer=(count||seed)?ahead:phase;
        dst->encoded[i]=(uint16_t)((newer<<8)|after);
    }
#endif
}
static inline void lf2_scatter(const lf2_output_t *src,
                               uint8_t *phase,uint8_t *energy,int tx,int ty){
#if LIFE_VEC2_SCATTER_BYTE
    if((LF2_W&3)==0 && (LIFE_FINE_W&3)==0 && (tx&3)==0 &&
       ((((uintptr_t)src->encoded)|((uintptr_t)phase)|((uintptr_t)energy))&3u)==0){
        /* Fast path: each loaded word holds two cells [p0 e0 p1 e1] in
         * canonical big-endian order (identity on N64); scatter individual
         * bytes with shifts and eight byte stores instead of word-mask
         * packing. */
        for(int y=0;y<LF2_H;y++){
            const uint32_t *in=(const uint32_t*)(const void*)(src->encoded+(size_t)y*LF2_W);
            uint8_t *po=phase+(size_t)(ty+y)*LIFE_FINE_W+tx;
            uint8_t *eo=energy+(size_t)(ty+y)*LIFE_FINE_W+tx;
            for(int x=0;x<LF2_W;x+=4){
                uint32_t wa=*in++,wb=*in++;
                uint32_t ra=LIFE_CPU_U16PAIR32(wa),rb=LIFE_CPU_U16PAIR32(wb);
                po[x]=(uint8_t)(ra>>24);po[x+1]=(uint8_t)(ra>>8);
                eo[x]=(uint8_t)(ra>>16);eo[x+1]=(uint8_t)ra;
                po[x+2]=(uint8_t)(rb>>24);po[x+3]=(uint8_t)(rb>>8);
                eo[x+2]=(uint8_t)(rb>>16);eo[x+3]=(uint8_t)rb;
            }
        }
        return;
    }
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        unsigned i=(unsigned)y*LF2_W+x,j=(unsigned)(ty+y)*LIFE_FINE_W+tx+x;
        phase[j]=(uint8_t)(src->encoded[i]>>8);
        energy[j]=(uint8_t)src->encoded[i];
    }
    return;
#endif
#if LIFE_VEC2_FAST_SCATTER
    if((LF2_W&3)==0 && (LIFE_FINE_W&3)==0 && (tx&3)==0 &&
       ((((uintptr_t)src->encoded)|((uintptr_t)phase)|((uintptr_t)energy))&3u)==0){
        for(int y=0;y<LF2_H;y++){
            const uint32_t *in=(const uint32_t*)(const void*)(src->encoded+(size_t)y*LF2_W);
            uint32_t *po=(uint32_t*)(void*)(phase+(size_t)(ty+y)*LIFE_FINE_W+tx);
            uint32_t *eo=(uint32_t*)(void*)(energy+(size_t)(ty+y)*LIFE_FINE_W+tx);
            for(int x=0;x<LF2_W;x+=4){
                uint32_t ra=*in++;
                uint32_t rb=*in++;
                uint32_t a=LIFE_CPU_U16PAIR32(ra);
                uint32_t b=LIFE_CPU_U16PAIR32(rb);
                uint32_t ph=(a&0xff000000u)|((a&0x0000ff00u)<<8)|
                            ((b&0xff000000u)>>16)|((b&0x0000ff00u)>>8);
                uint32_t en=((a&0x00ff0000u)<<8)|((a&0xffu)<<16)|
                            ((b&0x00ff0000u)>>8)|(b&0xffu);
                *po++=LIFE_CPU_BE32(ph);
                *eo++=LIFE_CPU_BE32(en);
            }
        }
        return;
    }
#endif
    for(int y=0;y<LF2_H;y++)for(int x=0;x<LF2_W;x++){
        unsigned i=(unsigned)y*LF2_W+x,j=(unsigned)(ty+y)*LIFE_FINE_W+tx+x;
        phase[j]=(uint8_t)(src->encoded[i]>>8);
        energy[j]=(uint8_t)src->encoded[i];
    }
}
#ifdef __mips__
void lf2_init(void);
bool lf2_submit(const lf2_input_t *in,lf2_output_t *out);
bool lf2_wait(lf2_output_t *out);
#if LIFE_VEC2_PIPE2
bool lf2_submit_slot(const lf2_input_t *in,lf2_output_t *out,unsigned slot);
bool lf2_wait_slot(lf2_output_t *out,unsigned slot);
#endif
#if LIFE_VEC2_DIRECT_SCATTER
#if PLANET_PIPE
void lf2_queue_direct(const lf2_input_t *in, uint8_t *phase, uint8_t *energy);
void lf2_fence_direct(void);
#endif
bool lf2_submit_direct_slot(const lf2_input_t *in,uint8_t *phase,
                            uint8_t *energy,unsigned slot);
bool lf2_wait_direct_slot(unsigned slot);
#endif
#if LIFE_VEC2_ODD_COPY
bool lf2_submit_odd_copy(const void *even,unsigned row_bytes,
                         unsigned pair_stride_bytes,unsigned rows);
bool lf2_finish_odd_copy(void);
bool lf2_wait_odd_copy(void);
#endif
#if LIFE_FINE_PREFETCH
/* Submit a whole band to one RSPQ fence; packets remain immutable until wait. */
bool lf2_submit_batch(const lf2_input_t *in,lf2_output_t *out,unsigned count);
bool lf2_wait_batch(lf2_output_t *out,unsigned count);
#endif /* LIFE_FINE_PREFETCH */
void lf2_close(void);
#endif
#endif
