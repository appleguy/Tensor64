/*
 * Tensor64 Neural Life alpha, standalone native N64 2D living chemistry.
 * Visual presentation follows the measured Dream Sculpture 2D-only technique:
 * CI8 RDPQ texture + cycling TLUT + 24 textured radial wedges; NO shared edits.
 * This is a HYBRID: neural update blended with known-stable Gray-Scott teacher.
 * Physical CPU-VI test ran; TV visibility awaits owner confirmation.
 */
#include <libdragon.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include "weights.h"
#include "fine_world.h"
#if LIFE_RSP_FINE
#include "rsp_fine.h"
#endif
#include "../../benchmarks/n64/crash_recovery.h"
#include "../../benchmarks/n64/sc64aux.h"

#define N 32
#define CELLS (N*N)
#define SLICES 24
#define PI 3.14159265358979323846f
#define LIFE_NCA_PERIOD 6
#ifndef LIFE_PARTICLES
#define LIFE_PARTICLES 1
#endif
#ifndef LIFE_CAPTURE_PIXELS
#define LIFE_CAPTURE_PIXELS 0
#endif
#ifndef LIFE_CAPTURE_SERIES
#define LIFE_CAPTURE_SERIES 0
#endif
#ifndef LIFE_CAPTURE_AT
#define LIFE_CAPTURE_AT 179
#endif
#ifndef LIFE_SERIES_SCALE
#define LIFE_SERIES_SCALE 1
#endif
#if LIFE_CAPTURE_SERIES && LIFE_CAPTURE_PIXELS
#error "Choose exactly one capture mode"
#endif
#if LIFE_SERIES_SCALE < 1 || LIFE_SERIES_SCALE > 20
#error "Invalid series scale"
#endif
#define LIFE_SERIES_FRAMES 4
#ifndef LIFE_HIRES
#define LIFE_HIRES 0
#endif
#ifndef LIFE_INTERLACED
#define LIFE_INTERLACED 0
#endif
#ifndef LIFE_VIDEO_BARS
#define LIFE_VIDEO_BARS 0
#endif
#ifndef LIFE_FRAMEBUFFERS
#define LIFE_FRAMEBUFFERS 1
#endif
#ifndef LIFE_COMPACT_VIDEO
#define LIFE_COMPACT_VIDEO 1
#endif
#ifndef LIFE_CPU_VIDEO_DIAG
#define LIFE_CPU_VIDEO_DIAG 0
#endif
#ifndef LIFE_CPU_ART
#define LIFE_CPU_ART 0
#endif
#ifndef LIFE_CPU_CACHED_FB
#define LIFE_CPU_CACHED_FB 0
#endif
#ifndef LIFE_CLEAN_ART
#define LIFE_CLEAN_ART 1
#endif
#ifndef LIFE_MICRODOMAINS
#define LIFE_MICRODOMAINS LIFE_HIRES
#endif
#ifndef LIFE_VERSION_TAG
#define LIFE_VERSION_TAG 0
#endif
#ifndef LIFE_FILAMENTS
#define LIFE_FILAMENTS 0
#endif
#ifndef LIFE_VERSION_CELLS
#define LIFE_VERSION_CELLS 0
#endif
#ifndef LIFE_FINE_WORLD
#define LIFE_FINE_WORLD 0
#endif
#ifndef LIFE_RSP_FINE
#define LIFE_RSP_FINE 0
#endif
#ifndef LIFE_RSP_VALIDATE
#define LIFE_RSP_VALIDATE 0
#endif
#if LIFE_RSP_FINE && (!LIFE_FINE_WORLD || LIFE_FINE_BANDS != 5)
#error "RSP fine tile prototype requires five bands of 24 rows each"
#endif
#ifndef LIFE_FINE_BANDS
#define LIFE_FINE_BANDS 2
#endif
#ifndef LIFE_WAIT_MS
#define LIFE_WAIT_MS 55
#endif
#ifndef LIFE_PROFILE
#define LIFE_PROFILE 0
#endif
#if LIFE_FINE_WORLD && (!LIFE_CPU_ART || !LIFE_HIRES || !LIFE_MICRODOMAINS || !LIFE_CPU_CACHED_FB || !LIFE_VERSION_CELLS)
#error "Fine-world incremental renderer requires CPU cached + fine tissue + fixed version cells"
#endif
#if LIFE_FINE_WORLD && (LIFE_FINE_H % LIFE_FINE_BANDS != 0)
#error "Fine-world bands must partition 120 rows evenly"
#endif
#if LIFE_VERSION_CELLS && (!LIFE_HIRES || !LIFE_CPU_ART)
#error "Cell version badge requires fine CPU scanout"
#endif
#ifndef LIFE_SEPARATE_CADENCE
#define LIFE_SEPARATE_CADENCE 0
#endif
#ifndef LIFE_MACRO_PERIOD
#define LIFE_MACRO_PERIOD 2
#endif
#ifndef LIFE_MICRO_PERIOD
#define LIFE_MICRO_PERIOD 2
#endif
#if LIFE_MACRO_PERIOD < 1 || LIFE_MICRO_PERIOD < 1
#error "Update periods must be positive"
#endif
#if LIFE_CPU_ART && LIFE_CPU_VIDEO_DIAG
#error "Choose only one CPU display path"
#endif
#if LIFE_FRAMEBUFFERS != 1
#error "Neural Life deliberately uses a single framebuffer to reserve RDRAM for ML"
#endif
#if LIFE_INTERLACED
#define LIFE_SCREEN_W 512
#define LIFE_SCREEN_H 480
#define LIFE_RESOLUTION RESOLUTION_512x480
#elif LIFE_COMPACT_VIDEO
#define LIFE_SCREEN_W 256
#define LIFE_SCREEN_H 240
#define LIFE_RESOLUTION RESOLUTION_256x240
#else
#define LIFE_SCREEN_W 320
#define LIFE_SCREEN_H 240
#define LIFE_RESOLUTION RESOLUTION_320x240
#endif
#if LIFE_FINE_WORLD && (LIFE_SCREEN_W != 256 || LIFE_SCREEN_H != 240)
#error "Fine-world prototype requires 256x240 RGB5551 VI"
#endif
#if LIFE_FINE_WORLD
#define TEX_W LIFE_FINE_W
#define TEX_H LIFE_FINE_H
#define LIFE_PARTICLE_COUNT 768
#elif LIFE_HIRES
/* CI8 64x48 = 3072 B + TLUT 512 B => 3584 B; under RDP TMEM 4096 B.
   Height 48 is intentionally non-64 to avoid CI8+TLUT overflow. */
#define TEX_W 64
#define TEX_H 48
#define LIFE_PARTICLE_COUNT 768
#else
#define TEX_W 32
#define TEX_H 32
#define LIFE_PARTICLE_COUNT 256
#endif
#define TEX_CELLS (TEX_W*TEX_H)
#if LIFE_MICRODOMAINS && !LIFE_HIRES
#error "Fine-grained microdomains require 64x48 texture"
#endif
#if !LIFE_CPU_ART && TEX_CELLS+512 > 4096
#error "CI8 texture + TLUT exceed RDP TMEM"
#endif
#ifndef LIFE_NEURAL_STRIDE
#define LIFE_NEURAL_STRIDE 4
#endif
#ifndef LIFE_VIEW_WORLD
#define LIFE_VIEW_WORLD 1
#endif

typedef struct { float a[8]; } Cell;
static Cell state[2][CELLS];
static int current;
static int mode = 1; /* bloom first; 0=coral,1=bloom,2=aurora */
static int cursor_x=16, cursor_y=16;
static uint32_t rng=0x41C6CE57;
static const float feed[3]={.0545f,.0367f,.024f};
static const float kill[3]={.062f,.0649f,.0545f};
static surface_t tex; /* one display-owned framebuffer; no Z allocation */
static uint16_t palette[256] __attribute__((aligned(16)));
static float phase_sin[256];
static float wedge_c[SLICES+1],wedge_s[SLICES+1];
static uint32_t frame, model_ticks, draw_ticks, sample_count;
static uint32_t life_steps;
#if LIFE_CAPTURE_SERIES
/* Four actual rendered RDP samples held in RDRAM, no mid-run USB flood.
   4 * 80 * 60 * 2 = 38,400 bytes, safely inside Expansion Pak RDRAM. */
static uint16_t series_words[LIFE_SERIES_FRAMES][60][80];
static uint32_t series_frame[LIFE_SERIES_FRAMES];
static uint32_t series_steps[LIFE_SERIES_FRAMES];
static int series_mode[LIFE_SERIES_FRAMES];
static unsigned series_count;
static const uint32_t series_targets[LIFE_SERIES_FRAMES] = {
    240 / LIFE_SERIES_SCALE, 1440 / LIFE_SERIES_SCALE,
    2880 / LIFE_SERIES_SCALE, 4560 / LIFE_SERIES_SCALE
};
#endif

#if LIFE_PARTICLES
static uint16_t particle_x[LIFE_PARTICLE_COUNT], particle_y[LIFE_PARTICLE_COUNT];
static uint8_t mote_density[TEX_CELLS], mote_trail[TEX_CELLS];
#endif
#if LIFE_MICRODOMAINS
/* Cyclic excitable-medium tissue, independent of the 32x32 learned state.
   3072 bytes per phase buffer, NOT video buffers. Adjacent colonies
   generate traveling domain walls, wrinkles, spirals and repair waves. */
static uint8_t micro_phase[2][TEX_CELLS];
static unsigned micro_current;
#endif
#if LIFE_FINE_WORLD
static uint8_t macro_driver[CELLS], macro_light[CELLS];
/* Consistent 32x32 macro snapshot for every stripe in a fine generation;
   avoids new chemical concentrations appearing mid-sweep as a visible seam. */
static uint8_t fine_driver_snapshot[CELLS],fine_light_snapshot[CELLS];
static uint8_t fine_energy[TEX_CELLS];
static uint32_t fine_generation;
#if LIFE_RSP_FINE
static life_rsp_input_t rsp_stage[2] __attribute__((aligned(16)));
static life_rsp_output_t rsp_result[2] __attribute__((aligned(16)));
#if LIFE_RSP_VALIDATE
static life_rsp_output_t rsp_expected __attribute__((aligned(16)));
static unsigned rsp_validation_tiles;
#endif
#endif
#endif

static unsigned index_of(int x,int y) {
    return ((unsigned)y&31u)*N+((unsigned)x&31u);
}
static uint32_t next_rand(void) {
    rng = rng*1664525u+1013904223u;
    return rng;
}
static float bound(float x) {
    return x<0.f?0.f:(x>1.25f?1.25f:x);
}
static uint16_t rgba5551(int r,int g,int b) {
    return (uint16_t)((((r>>3)&31)<<11)|(((g>>3)&31)<<6)|(((b>>3)&31)<<1)|1);
}
static void seed_blob(int cx,int cy,int radius) {
    Cell *s=state[current];
    for(int y=0;y<N;y++) for(int x=0;x<N;x++) {
        int dx=x-cx,dy=y-cy;
        if(dx*dx+dy*dy<radius*radius) {
            Cell *c=&s[index_of(x,y)];
            c->a[0]=.38f;
            c->a[1]=.25f + ((next_rand()>>24)&31)*.001f;
        }
    }
}
static void reset_world(void) {
#if LIFE_FINE_WORLD
    fine_generation=0;
    for(int i=0;i<TEX_CELLS;i++)fine_energy[i]=0;
#endif
#if LIFE_MICRODOMAINS
    micro_current=0;
    for(int i=0;i<TEX_CELLS;i++){
        micro_phase[0][i]=(uint8_t)(next_rand()>>28);
        micro_phase[1][i]=micro_phase[0][i];
    }
#endif
#if LIFE_PARTICLES
    for(int k=0;k<TEX_CELLS;k++){mote_density[k]=0;mote_trail[k]=0;}
    for(int k=0;k<LIFE_PARTICLE_COUNT;k++){
        particle_x[k]=(uint16_t)(next_rand()&8191);
        particle_y[k]=(uint16_t)(next_rand()&8191);
    }
#endif
    for(int i=0;i<CELLS;i++) {
        for(int j=0;j<8;j++)state[0][i].a[j]=0.f;
        state[0][i].a[0]=1.f;
        state[0][i].a[4]=1.f;
        state[0][i].a[5]=.5f;
    }
    current=0;life_steps=0;
    if(mode==0){seed_blob(16,16,3);seed_blob(9,23,3);seed_blob(25,8,3);}
    else if(mode==1){seed_blob(16,16,3);seed_blob(15,21,3);seed_blob(21,17,3);}
    else {seed_blob(5,5,2);seed_blob(25,25,2);seed_blob(25,5,2);seed_blob(5,25,2);}
#if LIFE_FINE_WORLD
    /* Exact fine driver reinitialized after each controller reset. */
    for(int i=0;i<CELLS;i++){
        float c=state[current][i].a[1]*255.f;
        macro_driver[i]=(uint8_t)(c>255.f?255.f:(c<0.f?0.f:c));
        macro_light[i]=(uint8_t)(26+macro_driver[i]*3/4);
    }
    memcpy(fine_driver_snapshot,macro_driver,sizeof(macro_driver));
    memcpy(fine_light_snapshot,macro_light,sizeof(macro_light));
#endif
}
static void disturbance(int type,int cx,int cy,int radius) {
    Cell *s=state[current];
    for(int y=0;y<N;y++) for(int x=0;x<N;x++) {
        int dx=abs(x-cx), dy=abs(y-cy);
        if(dx>16)dx=32-dx;
        if(dy>16)dy=32-dy;
        if(dx*dx+dy*dy<=radius*radius) {
            Cell *c=&s[index_of(x,y)];
            if(type==0){c->a[0]=1.f;c->a[1]=0.f;c->a[2]=0.f;} /* damage */
            if(type==1){c->a[0]=.35f;c->a[1]=.55f;c->a[4]=1.f;} /* nutrient */
            if(type==2){c->a[5]=1.f;c->a[1]*=.65f;} /* heat */
        }
    }
}
#if LIFE_PARTICLES
static void update_motes(void) {
    /* Fixed point Q8.8 motes, reaction gradients produce chemotaxis.
       This secondary velocity field is procedural, not part of the NCA. */
    for(int i=0;i<TEX_CELLS;i++)mote_density[i]=0;
    const Cell *src=state[current];
    for(int k=0;k<LIFE_PARTICLE_COUNT;k++) {
        int x=particle_x[k]>>8, y=particle_y[k]>>8;
        int dx=(int)(1024.f*(src[index_of(x+1,y)].a[1]-src[index_of(x-1,y)].a[1]));
        int dy=(int)(1024.f*(src[index_of(x,y+1)].a[1]-src[index_of(x,y-1)].a[1]));
        /* Tangent to a chemical membrane, with a swirled background flow. */
        int phase=(x*9+y*5+(int)(life_steps*3)+(k&31)*7)&255;
        int vx=-dy/9+(int)(42.f*phase_sin[phase]);
        int vy=dx/9+(int)(42.f*phase_sin[(phase+71)&255]);
        if(vx>180)vx=180;
        if(vx< -180)vx=-180;
        if(vy>180)vy=180;
        if(vy< -180)vy=-180;
        particle_x[k]=(uint16_t)((particle_x[k]+vx)&8191);
        particle_y[k]=(uint16_t)((particle_y[k]+vy)&8191);
#if LIFE_HIRES
        int idx=((particle_y[k]*TEX_H)>>13)*TEX_W+
                ((particle_x[k]*TEX_W)>>13);
        if(mote_density[idx]<224)mote_density[idx]+=28;
#else
        int idx=index_of(particle_x[k]>>8,particle_y[k]>>8);
        if(mote_density[idx]<248)mote_density[idx]+=7;
#endif
    }
    for(int i=0;i<TEX_CELLS;i++) {
        /* Persistent visual memory gives each subcellular mote a visible path. */
#if LIFE_HIRES
        unsigned next=(mote_trail[i]*231u+mote_density[i]*45u)/256u;
#else
        unsigned next=(mote_trail[i]*8u+mote_density[i]*2u)/10u;
#endif
        mote_trail[i]=(uint8_t)(next>255?255:next);
    }
}
#endif

#if LIFE_MICRODOMAINS && !LIFE_FINE_WORLD
static void micro_step(void){
    const uint8_t *src=micro_phase[micro_current];
    uint8_t *dst=micro_phase[micro_current^1];
    /* 16-state cyclic excitable CA with wraparound and diagonal coupling.
       No floating point, no new neural weights, no extra screen surfaces. */
    for(int y=0;y<TEX_H;y++){
        int ym=y?y-1:TEX_H-1,yp=(y+1==TEX_H)?0:y+1;
        for(int x=0;x<TEX_W;x++){
            int xm=x?x-1:TEX_W-1,xp=(x+1==TEX_W)?0:x+1;
            int i=y*TEX_W+x;
            unsigned want=(src[i]+1u)&15u;
            unsigned match=(src[ym*TEX_W+x]==want)+
              (src[yp*TEX_W+x]==want)+
              (src[y*TEX_W+xm]==want)+
              (src[y*TEX_W+xp]==want)+
              (src[ym*TEX_W+xm]==want)+
              (src[yp*TEX_W+xp]==want);
            /* One local next-phase neighbor makes the wave advance.
               Seed a sparse nucleation event in nutrient-rich areas. */
            unsigned v=match?want:src[i];
            if(((life_steps+i*53u)&511u)==0u &&
               state[current][index_of(x>>1,(y*2)/3)].a[1]>.16f)
                v=(v+1u)&15u;
            dst[i]=(uint8_t)v;
        }
    }
    micro_current^=1u;
}
#endif

static void sim_step(void) {
    const Cell *src=state[current];
    Cell *dst=state[!current];
    float feat[LIFE_IN], hidden[LIFE_H], neural[LIFE_C], exact[LIFE_C];
    const float mix=(mode==1)? .12f : .02f;
    for(int y=0;y<N;y++)for(int x=0;x<N;x++) {
        unsigned i=index_of(x,y);
        const float *s=src[i].a;
        const float *up=src[index_of(x,y-1)].a,*down=src[index_of(x,y+1)].a;
        const float *left=src[index_of(x-1,y)].a,*right=src[index_of(x+1,y)].a;
        for(int j=0;j<8;j++){
            feat[j]=s[j];
            feat[j+8]=(up[j]+down[j]+left[j]+right[j]-4.f*s[j]);
        }
        feat[16]=feed[mode];feat[17]=kill[mode];
        /* Q8-trained kernel: quantize 18 scaled inputs to signed Q7;
           INT8 weights and int32 accumulation; float activation/bias. */
        int16_t input[LIFE_IN];
        for(int j=0;j<LIFE_IN;j++) {
            float v=feat[j]*life_scale[j]*128.f;
            if(v>32767.f)v=32767.f;
            if(v< -32768.f)v=-32768.f;
            input[j]=(int16_t)v;
        }
        if(((i+life_steps)%LIFE_NEURAL_STRIDE)==0) {
        for(int h=0;h<LIFE_H;h++) {
            int32_t acc=0;
            for(int j=0;j<LIFE_IN;j++)acc+=(int32_t)input[j]*life_w1[j][h];
            float v=acc*(LIFE_S1/128.f)+life_b1[h];
            hidden[h]=v>0.f?v:0.f;
        }
        for(int c=0;c<LIFE_C;c++) {
            float a=life_b2[c];
            for(int h=0;h<LIFE_H;h++)a+=hidden[h]*(float)life_w2[h][c]*LIFE_S2;
            neural[c]=a*.2f;
        }
        } else {for(int c=0;c<LIFE_C;c++)neural[c]=0.f;}
        float u=s[0],v=s[1],uvv=u*v*v;
        exact[0]=.16f*feat[8]-uvv+feed[mode]*(1.f-u);
        exact[1]=.08f*feat[9]+uvv-(feed[mode]+kill[mode])*v;
        exact[2]=.09f*(v-s[2])+.035f*feat[10];
        exact[3]=.035f*(fabsf(feat[9])-s[3])+.025f*feat[11];
        exact[4]=.016f*(1.f-s[4])-.022f*v*s[4]+.055f*feat[12];
        exact[5]=.016f*(.5f-s[5])+.05f*feat[13];
        exact[6]=.027f*(v-s[6])+.02f*feat[14];
        exact[7]=.009f*(v-s[7])+.012f*feat[15];
        for(int c=0;c<LIFE_C;c++)
            dst[i].a[c]=bound(s[c]+(neural[c]!=0.f?mix:0.f)*neural[c] +
                         (((i+life_steps)%LIFE_NEURAL_STRIDE)==0?(1.f-mix):1.f)*exact[c]);
    }
    current=!current;
    ++life_steps;
#if LIFE_FINE_WORLD
    for(int i=0;i<CELLS;i++){
        const float *cell=state[current][i].a;
        float activator=cell[1]*255.f;
        macro_driver[i]=(uint8_t)(activator<0?0:(activator>255?255:activator));
        float q=28.f+168.f*cell[1]+60.f*cell[2]+32.f*cell[6];
        macro_light[i]=(uint8_t)(q<0?0:(q>255?255:q));
    }
#endif
#if LIFE_MICRODOMAINS && !LIFE_SEPARATE_CADENCE
    micro_step();
#endif
#if LIFE_PARTICLES
    update_motes();
#endif
    if(life_steps%109==0){
        disturbance(1,(int)(next_rand()&31),(int)(next_rand()&31),3);
    }
}
#if LIFE_FINE_WORLD
static void write_fine_texture_band(const uint8_t *phase,int first,int rows){
    const uint8_t *light=fine_light_snapshot;
    uint8_t *pixels=(uint8_t*)tex.buffer;
    for(int y=first;y<first+rows;y++){
        uint8_t *dst=pixels+y*tex.stride;
        int macro_y=(y*32)/TEX_H;
        int fy=((y*32)%TEX_H)*256/TEX_H;
        int next_y=(macro_y+1)&31;
        for(int x=0;x<TEX_W;x++){
            int macro_x=x>>2, next_x=(macro_x+1)&31;
            int fx=(x&3)*64;
            int a=light[macro_y*32+macro_x];
            int b=light[macro_y*32+next_x];
            int c=light[next_y*32+macro_x];
            int d=light[next_y*32+next_x];
            int upper=((a*(256-fx)+b*fx)>>8);
            int lower=((c*(256-fx)+d*fx)>>8);
            int base=((upper*(256-fy)+lower*fy)>>8);
            int idx=y*TEX_W+x;
            int level=base+((int)(phase[idx]&15)-7)*4+
                (int)fine_energy[idx]/3+(int)mote_trail[idx]*2+
                (int)mote_density[idx]/4;
            dst[x]=(uint8_t)(level<0?0:(level>255?255:level));
        }
    }
    /* CPU makes and consumes this texture; no RDP/PI/SP DMA reader.
       Avoid redundant cache writeback of its 15 KiB live working set. */
}
#endif
#if LIFE_RSP_FINE
/* Single RSPQ task outstanding; CPU packs the NEXT 64x8 tile while
   RSP computes the CURRENT one. Each tile returns 512 phase and 512
   afterglow bytes. We scatter only after SP DMA completion/invalidate;
   old phase stays immutable until the final band is fully computed. */
static bool life_rsp_step_band(int first,int rows){
    if((first%LIFE_RSP_H)||(rows%LIFE_RSP_H))return false;
    int count=(rows/LIFE_RSP_H)*2;
    const uint8_t *oldphase=micro_phase[micro_current];
    uint8_t *newphase=micro_phase[micro_current^1];
    life_rsp_pack_tile(&rsp_stage[0],oldphase,fine_energy,
        fine_driver_snapshot,fine_generation,0,first);
    for(int i=0;i<count;i++){
        int slot=i&1;
        if(!life_rsp_submit(&rsp_stage[slot],&rsp_result[slot]))return false;
        if(i+1<count){
            int next=i+1;
            life_rsp_pack_tile(&rsp_stage[next&1],oldphase,fine_energy,
                fine_driver_snapshot,fine_generation,(next&1)*LIFE_RSP_W,
                first+(next/2)*LIFE_RSP_H);
        }
        if(!life_rsp_wait(&rsp_result[slot]))return false;
#if LIFE_RSP_VALIDATE
        if(fine_generation<2){
            life_rsp_ref_tile(&rsp_stage[slot],&rsp_expected);
            for(int k=0;k<LIFE_RSP_CELLS;k++){
                if(rsp_result[slot].phase[k]!=rsp_expected.phase[k] ||
                   rsp_result[slot].energy[k]!=rsp_expected.energy[k]){
                    debugf("LIFE,RSP_NUMERIC_FAIL,gen=%lu,band_first=%d,tile=%d,cell=%d,phase=%u/%u,energy=%u/%u\n",
                        (unsigned long)fine_generation,first,i,k,
                        rsp_result[slot].phase[k],rsp_expected.phase[k],
                        rsp_result[slot].energy[k],rsp_expected.energy[k]);
                    return false;
                }
            }
            rsp_validation_tiles++;
        }
#endif
        life_rsp_scatter_tile(&rsp_result[slot],newphase,fine_energy,
            (i&1)*LIFE_RSP_W,first+(i/2)*LIFE_RSP_H);
    }
    return true;
}
#endif
static void write_texture(void) {
#if LIFE_FINE_WORLD
    write_fine_texture_band(micro_phase[micro_current],0,TEX_H);
#else
    uint8_t *pixels=(uint8_t*)tex.buffer;
#if LIFE_HIRES
    /* Interpolate the 32x32 neural chemistry into 64x48 presentation cells.
       No new neural state, VRAM texture caches, or RSP microcode required. */
    uint16_t light[CELLS];
    for(int y=0;y<N;y++)for(int x=0;x<N;x++) {
        const float *c=state[current][index_of(x,y)].a;
        float v=c[1],lum=28.f+180.f*v+62.f*c[2]+38.f*c[6];
        float edge=fabsf(v-state[current][index_of(x+1,y)].a[1])+                   fabsf(v-state[current][index_of(x,y+1)].a[1]);
        lum+=115.f*edge;
        light[index_of(x,y)]=(uint16_t)(lum<0.f?0.f:(lum>255.f?255.f:lum));
    }
    for(int y=0;y<TEX_H;y++) {
        uint8_t *row=pixels+y*tex.stride;
        int sy=y*2/3, fy=(y*2)%3;
        for(int x=0;x<TEX_W;x++) {
            int sx=x>>1, fx=x&1;
            unsigned c00=light[index_of(sx,sy)];
            unsigned c10=light[index_of(sx+1,sy)];
            unsigned c01=light[index_of(sx,sy+1)];
            unsigned c11=light[index_of(sx+1,sy+1)];
            int f=(int)((c00*(2-fx)*(3-fy)+c10*fx*(3-fy)+
                        c01*(2-fx)*fy+c11*fx*fy)/6u);
            unsigned idx=(unsigned)y*TEX_W+x;
            /* Subpixel veins and eddy highlights: bounded, deterministic.
               Tiny phase oscillations are deliberately driven by local
               persistent particle trails instead of global checkerboard. */
            int trail=mote_trail[idx];
            int spark=mote_density[idx];
            int wave=(int)(6.f*phase_sin[(x*13+y*7+(int)(frame>>1))&255]);
            f += trail*2+spark/3+(wave*(trail+20))/80;
#if LIFE_MICRODOMAINS
            /* Fine living domains modulate the macro neural chemistry;
               boundaries glow, interiors retain slowly moving chroma. */
            int m=micro_phase[micro_current][idx];
            int mx=micro_phase[micro_current][y*TEX_W+((x+1)&(TEX_W-1))];
            int boundary=((m-mx)&15);
            if(boundary>8)boundary=16-boundary;
            f+=(m-7)*5 + boundary*14;
#endif
            row[x]=(uint8_t)(f<0?0:(f>255?255:f));
        }
    }
#else
    for(int y=0;y<N;y++) {
        uint8_t *row=pixels+y*tex.stride;
        for(int x=0;x<N;x++) {
            const float *s=state[current][index_of(x,y)].a;
            float contour=fabsf(s[1]-state[current][index_of(x+1,y)].a[1])+
                          fabsf(s[1]-state[current][index_of(x,y+1)].a[1]);
            float f=24.f+175.f*s[1]+42.f*s[2]+135.f*contour;
            f+=11.f*phase_sin[((x*11+y*7+(int)(frame>>2))&255)];
#if LIFE_PARTICLES
            f+=.68f*mote_trail[index_of(x,y)] + .24f*mote_density[index_of(x,y)];
#endif
            row[x]=(uint8_t)(f<0.f?0.f:(f>255.f?255.f:f));
        }
    }
#endif
    data_cache_hit_writeback(tex.buffer,tex.stride*TEX_H);
#endif
}
static void update_palette(void) {
    static const uint8_t anchors[3][4][3]={
        {{4,12,21},{9,184,160},{244,96,37},{190,12,169}},   /* coral */
        {{7,5,31},{60,13,172},{244,28,121},{255,205,52}},   /* bloom */
        {{2,13,42},{11,150,219},{125,255,176},{246,37,122}} /* aurora */
    };
    for(int i=0;i<256;i++) {
        int index=(i*2+(int)(frame>>2))&255;
        int a=index>>6,b=(a+1)&3, frac=index&63;
        const uint8_t (*p)[3]=anchors[mode];
        int r=(p[a][0]*(64-frac)+p[b][0]*frac)>>6;
        int g=(p[a][1]*(64-frac)+p[b][1]*frac)>>6;
        int bl=(p[a][2]*(64-frac)+p[b][2]*frac)>>6;
        palette[i]=rgba5551(r,g,bl);
    }
    data_cache_hit_writeback(palette,sizeof(palette));
}
#if LIFE_CAPTURE_PIXELS
static void __attribute__((noreturn)) capture_pixels(const surface_t *fb) {
    /* Actual RDP RGB5551 framebuffer samples, NOT VI/HDMI recording. */
    data_cache_hit_invalidate(fb->buffer,fb->stride*240u);
    static const char hex[]="0123456789abcdef";
    char line[161]; uint32_t signature=0;
    debugf("LIFE,PIX_BEGIN,width=80,height=60,stride=4,format=RGBA16,frame=%lu\n",
           (unsigned long)frame);
    for(int y=0;y<60;y++) {
        const uint16_t *src=(const uint16_t*)((const uint8_t*)fb->buffer+4*y*fb->stride);
        for(int half=0;half<2;half++) {
            for(int x=0;x<40;x++) {
                int col=half*40+x;
                unsigned pix=src[4*col];
                signature^=(pix+(unsigned)(col*257+y*13));
                for(int k=0;k<4;k++)line[4*x+k]=hex[(pix>>(12-4*k))&15];
            }
            line[160]=0;
            debugf("LIFE,PIX,row=%d,half=%d,data=%s\n",y,half,line);
        }
    }
    debugf("LIFE,PIX_END,frame=%lu,xor=%08lx\n",
           (unsigned long)frame,(unsigned long)signature);
    debugf("LIFE,PIX_CAPTURE_DONE,holding_for_host_reboot\n");
    fflush(stderr);
    /* Do not return through USB logging stack frames. Keep CART IRQ alive. */
    for(;;)wait_ms(100);
}
#endif

#if LIFE_CAPTURE_SERIES
static void collect_series_sample(const surface_t *fb) {
    if (series_count >= LIFE_SERIES_FRAMES) return;
    data_cache_hit_invalidate(fb->buffer,fb->stride*240u);
    unsigned k=series_count;
    for(int y=0;y<60;y++) {
        const uint16_t *src=(const uint16_t*)((const uint8_t*)fb->buffer+4*y*fb->stride);
        for(int x=0;x<80;x++) series_words[k][y][x]=src[x*4];
    }
    series_frame[k]=frame;
    series_steps[k]=life_steps;
    series_mode[k]=mode;
    series_count++;
    debugf("LIFE,SNAPSHOT,slot=%u,frame=%lu,steps=%lu,mode=%d\n",
           k,(unsigned long)frame,(unsigned long)life_steps,mode);
}
static void __attribute__((noreturn)) dump_series(void) {
    static const char hex[]="0123456789abcdef";
    char line[161];
    debugf("LIFE,SERIES_BEGIN,count=%u,format=RGBA16,stride=4\n",series_count);
    for(unsigned k=0;k<series_count;k++) {
        uint32_t signature=0;
        debugf("LIFE,PIX_BEGIN,width=80,height=60,stride=4,format=RGBA16,frame=%lu,slot=%u,steps=%lu,mode=%d\n",
               (unsigned long)series_frame[k],k,(unsigned long)series_steps[k],series_mode[k]);
        for(int y=0;y<60;y++)for(int half=0;half<2;half++) {
            for(int x=0;x<40;x++) {
                int col=half*40+x;
                unsigned pix=series_words[k][y][col];
                signature^=(pix+(unsigned)(col*257+y*13));
                for(int c=0;c<4;c++)line[x*4+c]=hex[(pix>>(12-4*c))&15];
            }
            line[160]=0;
            debugf("LIFE,PIX,row=%d,half=%d,data=%s\n",y,half,line);
        }
        debugf("LIFE,PIX_END,frame=%lu,xor=%08lx,slot=%u\n",
               (unsigned long)series_frame[k],(unsigned long)signature,k);
    }
    debugf("LIFE,SERIES_END,count=%u\n",series_count);
    debugf("LIFE,PIX_CAPTURE_DONE,holding_for_host_reboot\n");
    fflush(stderr);
    for(;;)wait_ms(100); /* crash-safe, CART IRQ remains enabled */
}
#endif

#if LIFE_CPU_ART
#if LIFE_VERSION_TAG && LIFE_VERSION_CELLS
/* Prepare tiny 3x5 cell glyphs ONCE. The overlaid texel colors are
   invariant, so the version never samples the animated palette/plate. */
static uint8_t version_cells[TEX_CELLS];
static void init_version_cells(void){
    static const uint8_t digits[10][5]={
        {7,5,5,5,7}, {2,6,2,2,7}, {7,1,7,4,7}, {7,1,7,1,7},
        {5,5,7,1,1}, {7,4,7,1,7}, {7,4,7,5,7}, {7,1,1,1,1},
        {7,5,7,5,7}, {7,5,7,1,7}
    };
    static const uint8_t v[5]={5,5,5,5,2};
    char tag[12];
    snprintf(tag,sizeof(tag),"V%d",LIFE_VERSION_TAG);
    int nch=(int)strlen(tag);
    int width=4*nch+3;
    int left=TEX_W-width,top=1;
    if(left<0 || top+7>TEX_H)return;
    for(int y=0;y<7;y++)for(int x=0;x<width;x++)
        version_cells[(top+y)*TEX_W+left+x]=1; /* fixed navy cells */
    for(int i=0;i<nch;i++){
        const uint8_t *glyph=(tag[i]=='V')?v:
            ((tag[i]>='0'&&tag[i]<='9')?digits[tag[i]-'0']:NULL);
        if(!glyph)continue;
        for(int y=0;y<5;y++)for(int x=0;x<3;x++)
            if(glyph[y]&(4>>x))
                version_cells[(top+1+y)*TEX_W+left+2+4*i+x]=2;
    }
}
#endif
#if LIFE_VERSION_TAG && !LIFE_VERSION_CELLS
/* Unobtrusive 2x 5x7 built-in ROM label. No RDP, font assets or buffers. */
static uint8_t life_glyph_row(char c, int row){
    static const uint8_t font[][7]={
        /* L */ {16,16,16,16,16,16,31},
        /* I */ {31,4,4,4,4,4,31},
        /* F */ {31,16,16,30,16,16,16},
        /* E */ {31,16,16,30,16,16,31},
        /* V */ {17,17,17,17,17,10,4},
        /* 0 */ {14,17,19,21,25,17,14},
        /* 1 */ {4,12,4,4,4,4,14},
        /* 2 */ {14,17,1,2,4,8,31},
        /* 3 */ {30,1,1,14,1,1,30},
        /* 4 */ {2,6,10,18,31,2,2},
        /* 5 */ {31,16,16,30,1,1,30},
        /* 6 */ {14,16,16,30,17,17,14},
        /* 7 */ {31,1,2,4,8,8,8},
        /* 8 */ {14,17,17,14,17,17,14},
        /* 9 */ {14,17,17,15,1,1,14}
    };
    int i=-1;
    switch(c){case 'L':i=0;break;case 'I':i=1;break;
        case 'F':i=2;break;case 'E':i=3;break;case 'V':i=4;break;
        default:if(c>='0'&&c<='9')i=5+c-'0';break;}
    return i<0?0:font[i][row];
}
static void life_label(volatile uint16_t *screen,int stride){
    char text[20];
    snprintf(text,sizeof(text),"LIFE V%d",LIFE_VERSION_TAG);
    int count=(int)strlen(text);
    int left=LIFE_SCREEN_W-count*12-11;
    const int top=6, width=count*12+8, height=20;
    if(left<0)return;
    /* Muted translucent-looking plate: shallow navy, no banner or progress. */
    for(int y=top;y<top+height;y++)for(int x=left;x<left+width;x++){
        uint16_t old=screen[y*stride+x];
        int r=(old>>11)&31,g=(old>>6)&31,b=(old>>1)&31;
        screen[y*stride+x]=(uint16_t)(((r>>2)<<11)|((g>>2)<<6)|(((b>>2)+2)<<1)|1);
    }
    const uint16_t ink=0xd6ff;
    for(int i=0;i<count;i++)for(int y=0;y<7;y++){
        uint8_t bits=life_glyph_row(text[i],y);
        for(int x=0;x<5;x++)if(bits&(16>>x)){
            int sx=left+5+i*12+x*2,sy=top+3+y*2;
            for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
                screen[(sy+dy)*stride+sx+dx]=ink;
        }
    }
}
#endif
static void cpu_draw_life(surface_t *visible) {
    /* Full-screen palette-driven ecosystem; no diagnostic bars or HUD.
       Cached CPU stores with final writeback give the VI one permanent,
       physically contiguous 16-bit scanout surface. */
#if LIFE_CPU_CACHED_FB
    uint16_t *screen=(uint16_t*)visible->buffer;
#else
    volatile uint16_t *screen=UncachedAddr(visible->buffer);
#endif
    const int stride=visible->stride/2;
    const uint8_t *pixels=(const uint8_t*)tex.buffer;
#if LIFE_HIRES
    /* Exactly 64x48 texels into 256x240 or 320x240: fixed 4x5/5x5
       pixel domains avoid per-pixel divide and floating point. */
    const int scale_x=LIFE_SCREEN_W/TEX_W,scale_y=LIFE_SCREEN_H/TEX_H;
    for(int ty=0;ty<TEX_H;ty++){
        const uint8_t *row=pixels+ty*tex.stride;
        for(int ry=0;ry<scale_y;ry++){
            uint16_t *dst=(uint16_t*)screen+(ty*scale_y+ry)*stride;
            for(int tx=0;tx<TEX_W;tx++){
                uint16_t color=palette[row[tx]];
#if LIFE_VERSION_CELLS && LIFE_VERSION_TAG
                unsigned badge=version_cells[ty*TEX_W+tx];
                if(badge)color=(badge==2)?0xd6ff:0x0843;
#endif
#if LIFE_FILAMENTS && LIFE_MICRODOMAINS
                /* Subtexel filaments: propagate light along cellular
                   excitation fronts. 1-pixel details inside 4x5 domains. */
                const uint8_t *micro=micro_phase[micro_current];
                int cell=ty*TEX_W+tx;
                int phase=micro[cell];
                bool right=(micro[ty*TEX_W+((tx+1)&(TEX_W-1))]==((phase+1)&15));
                bool down=(micro[((ty+1)%TEX_H)*TEX_W+tx]==((phase+1)&15));
                bool energetic=(row[tx]>55);
                int glow_idx=row[tx]+38;
                if(glow_idx>255)glow_idx=255;
                uint16_t glow=palette[glow_idx];
                for(int rx=0;rx<scale_x;rx++){
                    bool filament=energetic &&
                        ((right && rx==scale_x-1 && (ry+(phase&3))%3!=0) ||
                         (down && ry==scale_y-1 && (rx+phase)%3!=0));
                    dst[tx*scale_x+rx]=filament?glow:color;
                }
#else
                for(int rx=0;rx<scale_x;rx++)dst[tx*scale_x+rx]=color;
#endif
            }
        }
    }
#else
    for(int y=0;y<LIFE_SCREEN_H;y++){
        const uint8_t *row=pixels+(y*TEX_H/LIFE_SCREEN_H)*tex.stride;
        uint16_t *dst=(uint16_t*)screen+y*stride;
        for(int x=0;x<LIFE_SCREEN_W;x++)
            dst[x]=palette[row[x*TEX_W/LIFE_SCREEN_W]];
    }
#endif
#if !LIFE_CLEAN_ART
    /* Optional old test fixtures, not part of default artwork. */
    const uint16_t bar[6]={0xf801,0x07c1,0x003f,0xffc1,0x801f,0xffff};
    for(int y=0;y<16;y++)for(int x=0;x<LIFE_SCREEN_W;x++)
        screen[y*stride+x]=bar[((x*6)/LIFE_SCREEN_W+(frame/40))%6];
    for(int x=0;x<LIFE_SCREEN_W;x++)
        screen[(LIFE_SCREEN_H-1)*stride+x]=x<((frame*5)%LIFE_SCREEN_W)?0xffff:0x001f;
#endif
#if LIFE_VERSION_TAG && !LIFE_VERSION_CELLS
    life_label(screen,stride);
#endif
#if LIFE_CPU_CACHED_FB
    data_cache_hit_writeback(visible->buffer,visible->stride*LIFE_SCREEN_H);
#endif
}
static void __attribute__((noreturn)) cpu_art_loop(surface_t *visible){
#if LIFE_RSP_FINE
    life_rsp_init();
#endif
#if LIFE_VERSION_TAG && LIFE_VERSION_CELLS
    init_version_cells();
#endif
    reset_world();
    write_texture();
    update_palette();
    cpu_draw_life(visible);
    display_show(visible);
    debugf("LIFE,CPU_ART_START,width=%d,height=%d,fb_count=1,depth=0,mode=%d,tex=%dx%d,micro=%d,cached=%d,clean=%d,decoupled=%d,macro_period=%d,micro_period=%d\n",
           LIFE_SCREEN_W,LIFE_SCREEN_H,mode,TEX_W,TEX_H,LIFE_MICRODOMAINS,LIFE_CPU_CACHED_FB,LIFE_CLEAN_ART,
           LIFE_SEPARATE_CADENCE,LIFE_MACRO_PERIOD,LIFE_MICRO_PERIOD);
    debugf("LIFE,BUILD,v=%d,filaments=%d,texture=%dx%d,cell_tag=%d\n",
        LIFE_VERSION_TAG,LIFE_FILAMENTS,TEX_W,TEX_H,LIFE_VERSION_CELLS);
#if LIFE_FINE_WORLD
    debugf("LIFE,FINE,bands=%d,rows_per_band=%d,simulation_cells=%d,phase_bytes=%d,energy_bytes=%d,screen_bytes=%d,dirty_bytes_per_frame=%d,wait_ms=%d,cpu=1,rsp=%d,rdp=0\n",
        LIFE_FINE_BANDS,TEX_H/LIFE_FINE_BANDS,TEX_CELLS,
        2*TEX_CELLS,TEX_CELLS,LIFE_SCREEN_W*LIFE_SCREEN_H*2,
        (LIFE_SCREEN_W*LIFE_SCREEN_H*2)/LIFE_FINE_BANDS,LIFE_WAIT_MS,LIFE_RSP_FINE);
#if LIFE_RSP_FINE
    debugf("LIFE,RSP_ENABLED,tiles_per_generation=30,tiles_per_band=6,phase_bytes=512,energy_bytes=512,cpu_pack_overlap=1,verified_physical=0\n");
#endif
    uint32_t profile_macro=0,profile_fine=0,profile_tex=0,profile_paint=0;
#endif
    for(frame=1;;frame++){
        joypad_poll();
        joypad_buttons_t pressed=joypad_get_buttons_pressed(JOYPAD_PORT_1);
        joypad_buttons_t held=joypad_get_buttons_held(JOYPAD_PORT_1);
        if(pressed.r){mode=(mode+1)%3;reset_world();}
        if(pressed.start)reset_world();
        if(pressed.d_left)cursor_x=(cursor_x+31)&31;
        if(pressed.d_right)cursor_x=(cursor_x+1)&31;
        if(pressed.d_up)cursor_y=(cursor_y+31)&31;
        if(pressed.d_down)cursor_y=(cursor_y+1)&31;
        if(held.a)disturbance(1,cursor_x,cursor_y,3);
        if(held.b)disturbance(0,cursor_x,cursor_y,3);
        if(held.z)disturbance(2,cursor_x,cursor_y,3);
#if LIFE_FINE_WORLD
        /* Only update + paint one contiguous VI band this iteration.
           The old phase buffer stays immutable until all bands finish;
           new phase rows can be rendered immediately from destination.
           No second 120 KiB screen and no mid-frame RDPQ synchronization. */
        int band=(int)((frame-1u)%LIFE_FINE_BANDS);
        int first=band*(TEX_H/LIFE_FINE_BANDS);
        int rows=TEX_H/LIFE_FINE_BANDS;
        uint32_t t0=TICKS_READ();
        if(frame%LIFE_MACRO_PERIOD==0)sim_step();
        if(band==0){
            memcpy(fine_driver_snapshot,macro_driver,sizeof(macro_driver));
            memcpy(fine_light_snapshot,macro_light,sizeof(macro_light));
        }
        uint32_t t1=TICKS_READ();
#if LIFE_RSP_FINE
        if(!life_rsp_step_band(first,rows)){
            debugf("LIFE,RSP_FAILURE,frame=%lu,band=%d\n",
                   (unsigned long)frame,band);
            /* Cannot safely reuse DMA buffers after a timeout. */
            for(;;)wait_ms(250);
        }
#else
        life_fine_step_band(micro_phase[micro_current],
            micro_phase[micro_current^1],fine_energy,fine_driver_snapshot,
            first,rows,fine_generation);
#endif
        uint32_t t2=TICKS_READ();
        write_fine_texture_band(micro_phase[micro_current^1],first,rows);
        if(band==0)update_palette();
        uint32_t t3=TICKS_READ();
        life_fine_paint_band((uint16_t*)visible->buffer,visible->stride/2,
            (const uint8_t*)tex.buffer,tex.stride,palette,version_cells,
            first,rows);
        /* Cached CPU pixel stores are not coherent with VI scanout;
           flush ONLY the dirty, contiguous output band (not full FB). */
        data_cache_hit_writeback(
            (uint8_t*)visible->buffer+(first*2)*visible->stride,
            (size_t)(rows*2)*visible->stride);
        uint32_t t4=TICKS_READ();
        if(band==LIFE_FINE_BANDS-1){
            micro_current^=1;
#if LIFE_RSP_FINE && LIFE_RSP_VALIDATE
            if(fine_generation<2){
                debugf("LIFE,RSP_CHECK,gen=%lu,tiles=%u,cells=%u,errors=0\n",
                    (unsigned long)fine_generation,rsp_validation_tiles,
                    rsp_validation_tiles*LIFE_RSP_CELLS);
                rsp_validation_tiles=0;
            }
#endif
            fine_generation++;
        }
#if LIFE_PROFILE
        profile_macro+=t1-t0;
        profile_fine+=t2-t1;
        profile_tex+=t3-t2;
        profile_paint+=t4-t3;
        if(frame%48==0){
            debugf("LIFE,PROFILE,frames=%lu,bands=%d,macro_ticks_per_frame=%lu,fine_ticks_per_frame=%lu,texture_ticks_per_frame=%lu,paint_flush_ticks_per_frame=%lu\n",
                (unsigned long)frame,LIFE_FINE_BANDS,
                (unsigned long)(profile_macro/48),
                (unsigned long)(profile_fine/48),
                (unsigned long)(profile_tex/48),
                (unsigned long)(profile_paint/48));
            profile_macro=profile_fine=profile_tex=profile_paint=0;
        }
#else
        (void)t0;(void)t1;(void)t2;(void)t3;(void)t4;
#endif
#elif LIFE_SEPARATE_CADENCE && LIFE_MICRODOMAINS
        /* Expensive learned macrochemistry ticks 1/4 as often; fine tissue
           continues to propagate at 1/2 the display cadence. */
        if(frame%LIFE_MACRO_PERIOD==0)sim_step();
        if(frame%LIFE_MICRO_PERIOD==0)micro_step();
        if(frame%LIFE_MICRO_PERIOD==0 || frame%LIFE_MACRO_PERIOD==0)
            write_texture();
#else
        if((frame%2)==0){sim_step();write_texture();}
#endif
#if !LIFE_FINE_WORLD
        update_palette();
        cpu_draw_life(visible);
#endif
        if((frame%24)==0)debugf("LIFE,CPU_ART_FRAME,frames=%lu,steps=%lu,mode=%d,width=%d,height=%d\n",
                (unsigned long)frame,(unsigned long)life_steps,mode,LIFE_SCREEN_W,LIFE_SCREEN_H);
        if(LIFE_WAIT_MS)wait_ms(LIFE_WAIT_MS);
    }
}
#endif

static void render_wedges(void) {
#if LIFE_VIDEO_BARS
    if(frame<180) {
        /* Display visibility test, not an RDP framebuffer-only test. */
        static const uint8_t colors[6][3]={
            {255,15,25},{20,235,40},{30,45,255},
            {245,245,245},{255,180,10},{125,30,200}
        };
        for(int j=0;j<6;j++){
            rdpq_set_mode_fill(RGBA32(colors[j][0],colors[j][1],colors[j][2],255));
            rdpq_fill_rectangle(j*LIFE_SCREEN_W/6,0,(j+1)*LIFE_SCREEN_W/6,LIFE_SCREEN_H);
        }
        /* Animated high-contrast rectangle tests whether VI frames advance. */
        rdpq_set_mode_fill(RGBA32(4,4,4,255));
        rdpq_fill_rectangle(0,LIFE_SCREEN_H*3/4,LIFE_SCREEN_W,LIFE_SCREEN_H);
        rdpq_set_mode_fill(RGBA32(255,255,255,255));
        int pos=(int)(frame*3)%(LIFE_SCREEN_W-72);
        rdpq_fill_rectangle(pos,LIFE_SCREEN_H*3/4+12,pos+72,LIFE_SCREEN_H-12);
        return;
    }
#endif
    rdpq_set_mode_standard();
    rdpq_mode_zbuf(false,false);
    rdpq_mode_persp(false);
    rdpq_mode_combiner(RDPQ_COMBINER_TEX_FLAT);
    rdpq_mode_tlut(TLUT_RGBA16);
    rdpq_mode_filter(FILTER_BILINEAR);
    rdpq_set_prim_color(RGBA32(155,155,155,255));
    rdpq_texparms_t parms={.s.repeats=REPEAT_INFINITE,.t.repeats=REPEAT_INFINITE};
    rdpq_tex_upload(TILE0,&tex,&parms);
    rdpq_tex_upload_tlut(palette,0,256);
#if LIFE_VIEW_WORLD
    /* N64 RDP textured 2-triangle widefield: make actual organisms visible,
       rather than only the original Dream-inspired star-shaped kaleidoscope. */
    float pan=1.4f*phase_sin[(frame/3)&255];
    float a[5]={0.f,0.f,0.f+pan,0.f,1.f};
    float b[5]={LIFE_SCREEN_W,0.f,TEX_W-.2f+pan,0.f,1.f};
    float c[5]={LIFE_SCREEN_W,LIFE_SCREEN_H,TEX_W-.2f+pan,TEX_H-.2f,1.f};
    float e[5]={0.f,LIFE_SCREEN_H,0.f+pan,TEX_H-.2f,1.f};
    rdpq_triangle(&TRIFMT_TEX,a,b,c);
    rdpq_triangle(&TRIFMT_TEX,a,c,e);
    return;
#endif
    float rotation=frame*.0038f;
    float cs=cosf(rotation),ss=sinf(rotation);
    float uvspin=frame*.009f,ucs=cosf(uvspin),uss=sinf(uvspin);
    for(int k=0;k<SLICES;k++) {
        float ax=wedge_c[k]*cs-wedge_s[k]*ss;
        float ay=wedge_s[k]*cs+wedge_c[k]*ss;
        float bx=wedge_c[k+1]*cs-wedge_s[k+1]*ss;
        float by=wedge_s[k+1]*cs+wedge_c[k+1]*ss;
        float r=225.f;
        float rr=15.0f, off=(k&1)?-1.f:1.f;
        float center[5]={160.f,120.f,16.f+3.f*off*phase_sin[(frame*2)&255],16.f,1.f};
        float edge1[5]={160.f+r*ax,120.f+r*ay,
             16.f+rr*cosf(.5f*PI*(k&3)+uvspin),16.f+rr*sinf(.5f*PI*(k&3)+uvspin),1.f};
        float edge2[5]={160.f+r*bx,120.f+r*by,
             16.f+rr*cosf(.5f*PI*((k+1)&3)+uvspin),16.f+rr*sinf(.5f*PI*((k+1)&3)+uvspin),1.f};
        (void)ucs;(void)uss;
        rdpq_triangle(&TRIFMT_TEX,center,edge1,edge2);
    }
}
int main(void) {
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_USB|DEBUG_FEATURE_LOG_EMU);
    timer_init();
    joypad_init();
    display_init(LIFE_RESOLUTION,DEPTH_16_BPP,LIFE_FRAMEBUFFERS,GAMMA_NONE,FILTERS_RESAMPLE);
    debugf("LIFE,VIDEO_ALLOC,framebuffers=%d,depth_bytes=0,width=%d,height=%d,bpp=16,framebuffer_bytes=%d\n",
        LIFE_FRAMEBUFFERS,LIFE_SCREEN_W,LIFE_SCREEN_H,LIFE_SCREEN_W*LIFE_SCREEN_H*2);
#if LIFE_CPU_VIDEO_DIAG
    /* Proven SOL5-style CPU/VI display. Isolate the actual visible scanout
       from the neural runtime, RDPQ, texture upload, and framebuffer readback. */
    surface_t *visible=display_get();
    graphics_fill_screen(visible,0x000000ff);
    const uint16_t bands[6]={0xf801,0x07c1,0x003f,0xffff,0xffc1,0x801f};
    volatile uint16_t *screen=UncachedAddr(visible->buffer);
    int pitch=visible->stride/2;
    for(int y=0;y<LIFE_SCREEN_H;y++)for(int x=0;x<LIFE_SCREEN_W;x++)
        screen[y*pitch+x]=bands[(x*6)/LIFE_SCREEN_W];
    /* A real VI-visible frame, not an RDP memory capture. */
    display_show(visible);
    uint32_t tick=0;
    for(;;) {
        /* Alternate a high contrast 16x16 square, visible in progressive
           scanout even without RSP/RDP activity or repeated display_get. */
        for(int y=0;y<16;y++)for(int x=0;x<16;x++)
            screen[(32+y)*pitch+((16+x+(tick%8)*18)%LIFE_SCREEN_W)]=0xffff;
        if(tick%8==0)debugf("LIFE,VI_HEARTBEAT,tick=%lu,width=%d,height=%d,bytes=%d\n",
                             (unsigned long)tick,LIFE_SCREEN_W,LIFE_SCREEN_H,LIFE_SCREEN_W*LIFE_SCREEN_H*2);
        tick++;
        wait_ms(200);
    }
#endif
#if LIFE_CPU_ART
    for(int i=0;i<256;i++)phase_sin[i]=sinf((float)i*(2.f*PI/256.f));
    tex=surface_alloc(FMT_CI8,TEX_W,TEX_H);
    surface_t *visible=display_get();
    graphics_fill_screen(visible,0x000000ff);
    data_cache_hit_writeback(visible->buffer,visible->stride*LIFE_SCREEN_H);
    cpu_art_loop(visible);
#endif
    rdpq_init();
    for(int i=0;i<256;i++)phase_sin[i]=sinf((float)i*(2.f*PI/256.f));
    for(int k=0;k<=SLICES;k++){
        float a=2.f*PI*k/SLICES;
        wedge_c[k]=cosf(a);wedge_s[k]=sinf(a);
    }
    tex=surface_alloc(FMT_CI8,TEX_W,TEX_H);
    /* No depth surface: RDP depth testing is disabled throughout this 2D ROM. */
    reset_world();
    write_texture();
    debugf("LIFE,START,version=1,hybrid=1,cells=%d,channels=%d,q8weights=%d,period=%d\n",
          CELLS,LIFE_C,LIFE_IN*LIFE_H+LIFE_H*LIFE_C,LIFE_NCA_PERIOD);
    debugf("LIFE,CONFIG,particles=%d,capture=%d,series=%d,mode=%d,tex=%dx%d,hires=%d\n",LIFE_PARTICLES,LIFE_CAPTURE_PIXELS,LIFE_CAPTURE_SERIES,mode,TEX_W,TEX_H,LIFE_HIRES);
    debugf("LIFE,VIDEO,interlaced=%d,width=%d,height=%d,bars=%d\n",
        LIFE_INTERLACED,LIFE_SCREEN_W,LIFE_SCREEN_H,LIFE_VIDEO_BARS);
    for(frame=0;;frame++) {
        joypad_poll();
        joypad_buttons_t pressed=joypad_get_buttons_pressed(JOYPAD_PORT_1);
        joypad_buttons_t held=joypad_get_buttons_held(JOYPAD_PORT_1);
        if(pressed.r){mode=(mode+1)%3;reset_world();}
        if(pressed.start)reset_world();
        if(pressed.d_left)cursor_x=(cursor_x+31)&31;
        if(pressed.d_right)cursor_x=(cursor_x+1)&31;
        if(pressed.d_up)cursor_y=(cursor_y+31)&31;
        if(pressed.d_down)cursor_y=(cursor_y+1)&31;
        if(held.a)disturbance(1,cursor_x,cursor_y,3);
        if(held.b)disturbance(0,cursor_x,cursor_y,3);
        if(held.z)disturbance(2,cursor_x,cursor_y,3);
        uint32_t started=TICKS_READ();
        if((frame%LIFE_NCA_PERIOD)==0)sim_step();
        if((frame%LIFE_NCA_PERIOD)==0)write_texture();
        uint32_t inference=TICKS_SINCE(started);
        update_palette();
        surface_t *fb=display_get();
        rdpq_attach_clear(fb,NULL);
        render_wedges();
#if LIFE_CAPTURE_SERIES
        if(series_count<LIFE_SERIES_FRAMES && frame>=series_targets[series_count]) {
            /* Queue the one and only display_show via rdpq_detach_show.
               A manual second show previously asserted drawing_mask.
               Wait for RDP completion before sampling the buffer; the next
               display_get cannot recycle it until the next loop. */
            rdpq_detach_show();
            rspq_wait();
            collect_series_sample(fb);
            if(series_count==LIFE_SERIES_FRAMES) dump_series();
        } else rdpq_detach_show();
#elif LIFE_CAPTURE_PIXELS
        if(frame==LIFE_CAPTURE_AT) {
            /* Proven Dream capture discipline: sync and log a single frame,
               then stop all RSPQ submission until host session parks ROM. */
            rdpq_detach_wait();
            capture_pixels(fb);
        } else rdpq_detach_show();
#else
        rdpq_detach_show();
#endif
        model_ticks+=inference;draw_ticks+=TICKS_SINCE(started);sample_count++;
        if((frame%120)==119) {
            debugf("LIFE,FRAME,frames=%lu,steps=%lu,mode=%d,model_us=%lu,frame_us=%lu\n",
                (unsigned long)(frame+1),(unsigned long)life_steps,mode,
                (unsigned long)TICKS_TO_US(model_ticks/sample_count),
                (unsigned long)TICKS_TO_US(draw_ticks/sample_count));
            model_ticks=0;draw_ticks=0;sample_count=0;
        }
    }
}
