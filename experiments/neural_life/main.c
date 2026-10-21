/*
 * Tensor64 Neural Life alpha, standalone native N64 2D living chemistry.
 * Visual presentation follows the measured Dream Sculpture 2D-only technique:
 * CI8 RDPQ texture + cycling TLUT + 24 textured radial wedges; NO shared edits.
 * This is a HYBRID: neural update blended with known-stable Gray-Scott teacher.
 * Native frame rates have NOT been measured on hardware.
 */
#include <libdragon.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include "weights.h"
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
#define LIFE_PARTICLE_COUNT 256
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
static surface_t tex, depth;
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
static uint8_t mote_density[CELLS], mote_trail[CELLS];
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
#if LIFE_PARTICLES
    for(int k=0;k<CELLS;k++){mote_density[k]=0;mote_trail[k]=0;}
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
    for(int i=0;i<CELLS;i++)mote_density[i]=0;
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
        int idx=index_of(particle_x[k]>>8,particle_y[k]>>8);
        if(mote_density[idx]<248)mote_density[idx]+=7;
    }
    for(int i=0;i<CELLS;i++) {
        /* Short visual memories generate filaments between simulation ticks. */
        unsigned next=(mote_trail[i]*8u+mote_density[i]*2u)/10u;
        mote_trail[i]=(uint8_t)(next>255?255:next);
    }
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
#if LIFE_PARTICLES
    update_motes();
#endif
    if(life_steps%109==0){
        disturbance(1,(int)(next_rand()&31),(int)(next_rand()&31),3);
    }
}
static void write_texture(void) {
    uint8_t *pixels=(uint8_t*)tex.buffer;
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
    data_cache_hit_writeback(tex.buffer,tex.stride*N);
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

static void render_wedges(void) {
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
    float b[5]={320.f,0.f,31.8f+pan,0.f,1.f};
    float c[5]={320.f,240.f,31.8f+pan,31.8f,1.f};
    float e[5]={0.f,240.f,0.f+pan,31.8f,1.f};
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
    display_init(RESOLUTION_320x240,DEPTH_16_BPP,3,GAMMA_NONE,FILTERS_RESAMPLE);
    rdpq_init();
    for(int i=0;i<256;i++)phase_sin[i]=sinf((float)i*(2.f*PI/256.f));
    for(int k=0;k<=SLICES;k++){
        float a=2.f*PI*k/SLICES;
        wedge_c[k]=cosf(a);wedge_s[k]=sinf(a);
    }
    tex=surface_alloc(FMT_CI8,N,N);
    depth=surface_alloc(FMT_RGBA16,320,240);
    reset_world();
    write_texture();
    debugf("LIFE,START,version=1,hybrid=1,cells=%d,channels=%d,q8weights=%d,period=%d\n",
          CELLS,LIFE_C,LIFE_IN*LIFE_H+LIFE_H*LIFE_C,LIFE_NCA_PERIOD);
    debugf("LIFE,CONFIG,particles=%d,capture=%d,series=%d,mode=%d\n",LIFE_PARTICLES,LIFE_CAPTURE_PIXELS,LIFE_CAPTURE_SERIES,mode);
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
        rdpq_attach_clear(fb,&depth);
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
