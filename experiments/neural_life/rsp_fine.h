/* RSP-ready 64x8 excitable-tissue update: byte-exact tile ABI.
 * Pure-C oracle/pack/scatter work on host or N64. RSP overlay in rsp_fine.S.
 * DMEM single input DMA: 800 phase-halo + 512 seed + 512 energy = 1824 B.
 * DMEM single output DMA: 512 phase + 512 updated energy = 1024 B.
 * The CPU must not update source phase or current energy while a tile
 * is in flight. RSP is not active in any promoted Neural Life ROM.
 */
#ifndef T64_LIFE_RSP_FINE_H
#define T64_LIFE_RSP_FINE_H
#include "fine_world.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define LIFE_RSP_W 64
#define LIFE_RSP_H 8
#define LIFE_RSP_STRIDE 80
#define LIFE_RSP_TILES_X 2
#define LIFE_RSP_TILES_Y 15
#define LIFE_RSP_CELLS (LIFE_RSP_W*LIFE_RSP_H)
#define LIFE_RSP_HALO_BYTES ((LIFE_RSP_H+2)*LIFE_RSP_STRIDE)
#define LIFE_RSP_IN_BYTES (LIFE_RSP_HALO_BYTES+LIFE_RSP_CELLS*2)
#define LIFE_RSP_OUT_BYTES (LIFE_RSP_CELLS*2)

typedef struct {
    uint8_t halo[LIFE_RSP_HALO_BYTES];
    uint8_t seed[LIFE_RSP_CELLS];
    uint8_t prev_energy[LIFE_RSP_CELLS];
} life_rsp_input_t;
typedef struct {
    uint8_t phase[LIFE_RSP_CELLS];
    uint8_t energy[LIFE_RSP_CELLS];
} life_rsp_output_t;

_Static_assert(sizeof(life_rsp_input_t)==1824,"RSP DMA input size");
_Static_assert(sizeof(life_rsp_output_t)==1024,"RSP DMA output size");
_Static_assert(offsetof(life_rsp_input_t,seed)==800,"RSP seed offset");
_Static_assert(offsetof(life_rsp_input_t,prev_energy)==1312,"RSP energy offset");

static inline void life_rsp_pack_tile(life_rsp_input_t *in,
    const uint8_t oldphase[LIFE_FINE_CELLS],
    const uint8_t energy[LIFE_FINE_CELLS],
    const uint8_t macro_driver[1024],
    uint32_t generation,int tile_x,int tile_y) {
    memset(in,0,sizeof(*in));
    for(int y=0;y<LIFE_RSP_H+2;y++){
        int yy=(tile_y+y-1+LIFE_FINE_H)%LIFE_FINE_H;
        for(int x=0;x<LIFE_RSP_W+2;x++){
            int xx=(tile_x+x-1+LIFE_FINE_W)&(LIFE_FINE_W-1);
            in->halo[y*LIFE_RSP_STRIDE+x]=oldphase[yy*LIFE_FINE_W+xx];
        }
    }
    for(int y=0;y<LIFE_RSP_H;y++){
        int yy=tile_y+y;
        for(int x=0;x<LIFE_RSP_W;x++){
            int xx=tile_x+x;
            int idx=yy*LIFE_FINE_W+xx;
            int local=y*LIFE_RSP_W+x;
            int driver=macro_driver[(yy*32/LIFE_FINE_H)*32+(xx>>2)];
            uint32_t hash=life_fine_nucleation_hash((uint32_t)idx*747796405u+
                generation*2891336453u);
            in->seed[local]=(uint8_t)(driver>56 &&
                (hash&1023u)<(unsigned)(driver>>5));
            in->prev_energy[local]=energy[idx];
        }
    }
}

/* Independent from the full-field function: exact consumer-side contract
 * that RSP assembly must reproduce for all 512 cells. */
static inline void life_rsp_ref_tile(const life_rsp_input_t *in,
                                    life_rsp_output_t *out) {
    for(int y=0;y<LIFE_RSP_H;y++)
      for(int x=0;x<LIFE_RSP_W;x++){
        int base=(y+1)*LIFE_RSP_STRIDE+(x+1);
        unsigned phase=in->halo[base]&15u, ahead=(phase+1u)&15u;
        int matches=0;
        for(int dy=-1;dy<=1;dy++)
          for(int dx=-1;dx<=1;dx++)
            if(dx||dy)
              matches+=(in->halo[base+dy*LIFE_RSP_STRIDE+dx]==ahead);
        int i=y*LIFE_RSP_W+x;
        int seed=in->seed[i]!=0;
        out->phase[i]=(uint8_t)((matches||seed)?ahead:phase);
        unsigned kick=matches?(unsigned)(45+20*matches):0u;
        if(seed && kick<140u) kick=140u;
        unsigned next=(in->prev_energy[i]*13u+kick*3u+8u)>>4;
        out->energy[i]=(uint8_t)(next>255u?255u:next);
      }
}

static inline void life_rsp_scatter_tile(const life_rsp_output_t *out,
    uint8_t newphase[LIFE_FINE_CELLS],
    uint8_t energy[LIFE_FINE_CELLS],int tile_x,int tile_y) {
    for(int y=0;y<LIFE_RSP_H;y++){
        size_t pos=(size_t)(tile_y+y)*LIFE_FINE_W+tile_x;
        memcpy(newphase+pos,out->phase+y*LIFE_RSP_W,LIFE_RSP_W);
        memcpy(energy+pos,out->energy+y*LIFE_RSP_W,LIFE_RSP_W);
    }
}

#ifdef __mips__
#include <stdbool.h>
void life_rsp_init(void);
bool life_rsp_submit(const life_rsp_input_t *in,life_rsp_output_t *out);
bool life_rsp_wait(life_rsp_output_t *out);
void life_rsp_close(void);
#endif
#endif
