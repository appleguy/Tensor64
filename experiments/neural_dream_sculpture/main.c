/*
 * Tensor64 Neural Dream Sculpture v0: actual trained 12-hidden-unit Q8 neural
 * cellular automaton, CI8/CI4 texture, cycling TLUT and CPU-projected torus.
 * Deliberately isolated from Tensor64 LM, Tiny3D not required in v0.
 */
#include <libdragon.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include "../../benchmarks/n64/crash_recovery.h"
#include "../../benchmarks/n64/sc64aux.h"
#ifndef DREAM_ART
#define DREAM_ART 0
#endif
#ifndef DREAM_CAPTURE_PIXELS
#define DREAM_CAPTURE_PIXELS 0
#endif
#ifndef DREAM_FIXED
#define DREAM_FIXED 0
#endif
#ifndef DREAM_BG_TEX
#define DREAM_BG_TEX 0
#endif
#if DREAM_ART
#include "image_nca_weights.h"
#else
#include "nca_weights.h"
#endif

#define W 32
#define H 32
#define NU 24
#define NV 12
#define PI 3.14159265358979323846f
#ifndef DREAM_CI4
#define DREAM_CI4 0
#endif

typedef struct { float a, b; } Cell;
typedef struct { float x,y,z,u,v; } Vert;
typedef struct { float px[10]; } Screen;
static Cell cells[2][W*H];
static int buffer_id=0;
static Vert mesh[(NU+1)*(NV+1)];
static Screen verts[(NU+1)*(NV+1)];
static float ctu[NU+1], stu[NU+1], ctv[NV+1], stv[NV+1];
static float waves[256];
static uint16_t palettes[256] __attribute__((aligned(16)));
#if !DREAM_ART
static uint32_t rngstate=0x41c6ce57u;
#endif
static uint32_t tick_draw_acc, tick_nca_acc, samples;
static unsigned frame=0;
static surface_t tex, depth;

static float bounded(float x) { return x<0 ? 0 : x>1 ? 1 : x; }
#if !DREAM_ART
static uint32_t rnd(void) { rngstate=rngstate*1664525u+1013904223u; return rngstate; }
#endif
static unsigned cell_index(int x, int y) { return ((unsigned)y & 31u)*W + ((unsigned)x&31u); }
static inline Cell getcell(const Cell *c,int x,int y) { return c[cell_index(x,y)]; }

static void seed_cells(void) {
    for (int y=0;y<H;y++) for (int x=0;x<W;x++) {
#if !DREAM_ART
        float dx=x-15.5f, dy=y-15.5f;
        float r2=dx*dx+dy*dy;
        bool seed=r2<20.0f || ((x-8)*(x-8)+(y-9)*(y-9)<9)
                || ((x-25)*(x-25)+(y-23)*(y-23)<11);
#endif
        #if DREAM_ART
        /* Independent seed phase is inside the training distribution. */
        float phase=.23f, xx=(float)x, yy=(float)y;
        float u=.5f+.19f*sinf(2.f*PI*(xx+.7f*yy)/32.f+phase)
                    +.13f*sinf(2.f*PI*(2.3f*xx-1.3f*yy)/32.f+.7f*phase)
                    +.13f*cosf(2.f*PI*(.3f*xx+2.7f*yy)/32.f-phase);
        Cell p={bounded(u),.5f};
#else
        Cell p={seed?.30f:1.f, seed?.60f:0.f};
        if (seed) p.b+=((rnd()>>26)&31)*.001f;
#endif
        cells[0][cell_index(x,y)]=p;
        cells[1][cell_index(x,y)]=p;
    }
}
/* External stimulation prevents the finite 32x32 learned field collapsing
 * onto a spatially uniform fixed point. This is part of the art direction,
 * not a change to the frozen learned weights. */
static void inject_life(unsigned f) {
#if DREAM_ART
    /* A tiny traveling perturbation keeps the learned image manifold alive
       after initial convergence. The NCA continually repairs and tracks it. */
    if ((f%3)!=0) return;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++) {
        int i=cell_index(x,y);
        float drift=.0027f*waves[(f+x*9+y*5)&255];
        cells[buffer_id][i].a=bounded(cells[buffer_id][i].a+drift);
    }
#else
    if (f==0 || (f%216)!=0) return;
    int n=(int)(f/216);
    int cx=(7+n*11)&31, cy=(19+n*7)&31;
    for(int dy=-3;dy<=3;dy++) for(int dx=-3;dx<=3;dx++) {
        if(dx*dx+dy*dy>9)continue;
        cells[buffer_id][cell_index(cx+dx,cy+dy)]=(Cell){.24f,.74f};
    }
#endif
}
#if DREAM_FIXED
static int32_t fixed_b1[NCA_HIDDEN], fixed_b2[2];
static float fixed_output_scale;
static void init_fixed(void) {
    float s1=NCA_W1_SCALE, s2=NCA_W2_SCALE;
    for(int j=0;j<NCA_HIDDEN;j++) fixed_b1[j]=(int32_t)lrintf(NCA_B1[j]*(256.f/s1));
    for(int k=0;k<2;k++) fixed_b2[k]=(int32_t)lrintf(NCA_B2[k]*(256.f/(s1*s2)));
    fixed_output_scale=s1*s2*(.2f/256.f);
}
#endif
static void neural_step(void) {
    Cell *old=cells[buffer_id], *next=cells[buffer_id^1];
    for(int y=0;y<H;y++) for(int x=0;x<W;x++) {
        Cell c=getcell(old,x,y);
        Cell l=getcell(old,x-1,y), r=getcell(old,x+1,y);
        Cell t=getcell(old,x,y-1), b=getcell(old,x,y+1);
        float ins[4]={c.a,c.b,l.a+r.a+t.a+b.a-4.f*c.a,
                               l.b+r.b+t.b+b.b-4.f*c.b};
#if DREAM_FIXED
        int32_t fi[4];
        for(int k=0;k<4;k++) {
            float q=ins[k]*256.f;
            fi[k]=(int32_t)(q+(q>=0.f?.5f:-.5f));
        }
        int32_t hidden[NCA_HIDDEN];
        for(int j=0;j<NCA_HIDDEN;j++) {
            int32_t z=fixed_b1[j];
            for(int k=0;k<4;k++) z+=fi[k]*(int32_t)NCA_W1[k][j];
            hidden[j]=z<0?0:z>32767?32767:z;
        }
        int32_t o[2]={fixed_b2[0],fixed_b2[1]};
        for(int j=0;j<NCA_HIDDEN;j++) for(int k=0;k<2;k++)
            o[k]+=hidden[j]*(int32_t)NCA_W2[j][k];
        next[cell_index(x,y)]=(Cell){bounded(c.a+(float)o[0]*fixed_output_scale),
                                     bounded(c.b+(float)o[1]*fixed_output_scale)};
#else
        float hidden[NCA_HIDDEN];
        for(int j=0;j<NCA_HIDDEN;j++) {
            float z=NCA_B1[j];
            for(int k=0;k<4;k++) z+=ins[k]*(float)NCA_W1[k][j]*NCA_W1_SCALE;
            hidden[j]=z>0.f?z:0.f;
        }
        float o[2]={NCA_B2[0],NCA_B2[1]};
        for(int j=0;j<NCA_HIDDEN;j++) for(int k=0;k<2;k++)
            o[k]+=hidden[j]*(float)NCA_W2[j][k]*NCA_W2_SCALE;
        next[cell_index(x,y)]=(Cell){bounded(c.a+o[0]*.2f),
                                     bounded(c.b+o[1]*.2f)};
#endif
    }
    buffer_id^=1;
}
#if !DREAM_ART
static int lum_index(float u,float v,int x,int y,unsigned f) {
    /* Five interacting phase fields. The learned NCA controls local phase,
       not merely a decorative mask; a uniform NCA yields different motion. */
    int neural_x=(int)(v*205.f), neural_y=(int)(u*130.f);
    int phase0=x*13+y*8+(int)(f*3)+neural_x;
    int phase1=y*17-x*9-(int)(f*2)+neural_y;
    int phase2=((x-16)*(x-16)+(y-16)*(y-16))+(int)(f*2)+neural_x;
    int phase3=x*11-y*9-(int)(f*4)+(neural_x-neural_y);
    int idx=128+(int)(41.f*waves[phase0&255])+
                (int)(43.f*waves[phase1&255])+
                (int)(30.f*waves[phase2&255])+
                (int)(30.f*waves[phase3&255]);
    return idx<0?0:idx>255?255:idx;
}
#endif
static void update_texture(void) {
    uint8_t *dst=(uint8_t*)tex.buffer;
    const Cell *cur=cells[buffer_id];
    for (int y=0;y<H;y++) {
        uint8_t *line=dst+y*tex.stride;
        for(int x=0;x<W;x++) {
            #if DREAM_ART
            int idx=(int)(255.f*bounded(cur[y*W+x].b));
#else
            int idx=lum_index(cur[y*W+x].a,cur[y*W+x].b,x,y,frame);
#endif
#if DREAM_CI4
            uint8_t color=(uint8_t)(idx>>4);
            if ((x&1)==0) line[x>>1]=(uint8_t)(color<<4);
            else line[x>>1]|=color;
#else
            line[x]=(uint8_t)idx;
#endif
        }
    }
    data_cache_hit_writeback(tex.buffer,tex.stride*H);
}
static uint16_t rgba5551(int r,int g,int b) {
    return (uint16_t)(((r>>3)<<11)|((g>>3)<<6)|((b>>3)<<1)|1);
}
static int channel(int phase) {
    /* Smooth, saturated cosine-based color wheel with phase coupling. */
    float v=.5f+.5f*waves[(unsigned)phase&255u];
    float bright=.23f+.77f*v*v;
    return (int)(255.f*bright);
}
static void update_palette(unsigned f) {
    int count=DREAM_CI4?16:256;
    for(int i=0;i<count;i++) {
        int phase=(i*(DREAM_CI4?17:2) + (int)(f*2))&255;
        int r=channel(phase+0);
        int g=channel(phase+85);
        int b=channel(phase+171);
        palettes[i]=rgba5551(r,g,b);
    }
    data_cache_hit_writeback(palettes,count*sizeof(uint16_t));
}
static void init_trig(void) {
    for(int i=0;i<=NU;i++) {
        float t=2.f*PI*i/NU; ctu[i]=cosf(t); stu[i]=sinf(t);
    }
    for(int j=0;j<=NV;j++) {
        float t=2.f*PI*j/NV; ctv[j]=cosf(t); stv[j]=sinf(t);
    }
    for(int i=0;i<256;i++) waves[i]=sinf(2.f*PI*i/256.f);
}
static void build_mesh(unsigned f) {
    const Cell *c=cells[buffer_id];
    float ry=.0060f*f, rx=.0040f*f;
    float cy=cosf(ry), sy=sinf(ry), cx=cosf(rx), sx=sinf(rx);
    float wobble=.14f*waves[(f*2)&255];
    for(int i=0;i<=NU;i++) for(int j=0;j<=NV;j++) {
        int k=i*(NV+1)+j;
        float cellb=c[cell_index((i*W)/NU,(j*H)/NV)].b;
        float minor=.65f + wobble + .18f*(cellb-.28f);
        float radial=1.55f+minor*ctv[j];
        float x=radial*ctu[i], y=radial*stu[i], z=minor*stv[j];
        float ty=y*cx-z*sx, tz=y*sx+z*cx;
        float tx=x*cy+tz*sy, tz2=-x*sy+tz*cy;
        float camera_z=5.7f+tz2;
        float perspective=240.f/camera_z;
        float u=32.f*i/NU, v=32.f*j/NV;
        mesh[k]=(Vert){tx,ty,camera_z,u,v};
        float nx=ctu[i]*ctv[j], ny=stu[i]*ctv[j], nz=stv[j];
        float nty=ny*cx-nz*sx, ntz=ny*sx+nz*cx;
        float ntx=nx*cy+ntz*sy, nzz=-nx*sy+ntz*cy;
        float diffuse=ntx*.38f+nty*.48f+nzz*.70f;
        if(diffuse<0) diffuse=0;
        float illumination=.62f+.38f*diffuse;
        verts[k].px[0]=160.f+perspective*tx;
        verts[k].px[1]=120.f-perspective*ty;
        verts[k].px[2]=bounded((camera_z-2.5f)/7.f);
        verts[k].px[3]=bounded(illumination*.99f);
        verts[k].px[4]=bounded(illumination*.94f+.04f);
        verts[k].px[5]=bounded(illumination*.97f+.02f);
        verts[k].px[6]=1.f;
        verts[k].px[7]=u;
        verts[k].px[8]=v;
        verts[k].px[9]=1.f/camera_z;
    }
}
static void draw_background(unsigned f) {
    /* 24 kaleidoscopic wedge fans using inexpensive flat RDP triangles. */
    rdpq_set_mode_standard();
    rdpq_mode_combiner(RDPQ_COMBINER_FLAT);
    float cx=160.f, cy=120.f;
    float spin=f*.0061f;
    for(int k=0;k<NU;k++) {
        float a=spin+2.f*PI*k/NU, b=spin+2.f*PI*(k+1)/NU;
        float radius=190.f+32.f*waves[(f+k*17)&255];
        float v1[2]={cx,cy};
        float v2[2]={cx+radius*cosf(a),cy+radius*sinf(a)};
        float v3[2]={cx+radius*cosf(b),cy+radius*sinf(b)};
        int phase=(k*10+(int)f)&255;
        rdpq_set_prim_color(RGBA32(channel(phase)/4,channel(phase+85)/5,
                                    channel(phase+171)/4,255));
        rdpq_triangle(&TRIFMT_FILL,v1,v2,v3);
    }
}
#if DREAM_CAPTURE_PIXELS
static void capture_pixels(const surface_t *fb) {
    /* Physical RDP framebuffer sample, NOT proof of VI/DAC/HDMI correctness.
       80x60 grid, native RGB5551 words from 320x240 backbuffer.
       Synchronized via rdpq_detach_wait before touching the buffer. */
    data_cache_hit_invalidate(fb->buffer, fb->stride * 240u);
    static const char hex[]="0123456789abcdef";
    char line[80*4+1];
    uint32_t xor_sig=0;
    debugf("DREAM,PIX_BEGIN,width=80,height=60,stride=4,format=RGBA16,frame=%u\n",frame);
    for(int y=0;y<60;y++) {
        const uint16_t *pixels=(const uint16_t*)((const uint8_t*)fb->buffer+(y*4)*fb->stride);
        for(int x=0;x<80;x++) {
            unsigned pix=pixels[x*4];
            xor_sig^=(pix+(unsigned)(x*257+y*13));
            for(int k=0;k<4;k++) line[x*4+k]=hex[(pix>>(12-4*k))&15];
        }
        line[320]=0;
        debugf("DREAM,PIX,row=%d,data=%s\n",y,line);
    }
    debugf("DREAM,PIX_END,frame=%u,xor=%08lx\n",frame,(unsigned long)xor_sig);
}
#endif
#if DREAM_BG_TEX
static void draw_background_tex(unsigned f) {
    /* Mirrored sixfold neural kaleidoscope from the SAME tiny CI8 texture.
       No texture or palette reload: we only reinterpret its UV coordinates.
       RDP textured triangles cover the screen before depth-tested sculpture. */
    rdpq_mode_zbuf(false,false);
    rdpq_mode_persp(false);
    rdpq_mode_combiner(RDPQ_COMBINER_TEX_FLAT);
    rdpq_set_prim_color(RGBA32(119,119,134,255));
    float spin=f*.0038f, scroll=f*.027f;
    const float cx=160.f,cy=120.f;
    for(int k=0;k<NU;k++) {
        float a=2.f*PI*k/NU+spin;
        float b=2.f*PI*(k+1)/NU+spin;
        float radial=226.f;
        int pos=k%4,next=(k+1)%4;
        float ua=16.f+15.f*cosf(PI*.5f*pos+scroll);
        float va=16.f+15.f*sinf(PI*.5f*pos+scroll);
        float ub=16.f+15.f*cosf(PI*.5f*next+scroll);
        float vb=16.f+15.f*sinf(PI*.5f*next+scroll);
        float mirror=(k&1)?-1.f:1.f;
        float center[5]={cx,cy,16.f+mirror*waves[(f*2)&255]*5.f,16.f,1.f};
        float edge1[5]={cx+radial*cosf(a),cy+radial*sinf(a),ua,va,1.f};
        float edge2[5]={cx+radial*cosf(b),cy+radial*sinf(b),ub,vb,1.f};
        rdpq_triangle(&TRIFMT_TEX,center,edge1,edge2);
    }
}
#endif
static void draw_mesh(void) {
    for(int i=0;i<NU;i++) for(int j=0;j<NV;j++) {
        const float *a=verts[i*(NV+1)+j].px;
        const float *b=verts[(i+1)*(NV+1)+j].px;
        const float *c=verts[(i+1)*(NV+1)+j+1].px;
        const float *d=verts[i*(NV+1)+j+1].px;
        /* RDP depth-buffer handles opaque self-overlap; both orientations drawn. */
        rdpq_triangle(&TRIFMT_ZBUF_SHADE_TEX,a,b,c);
        rdpq_triangle(&TRIFMT_ZBUF_SHADE_TEX,a,c,d);
    }
}
int main(void) {
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_USB|DEBUG_FEATURE_LOG_EMU);
    timer_init();
    display_init(RESOLUTION_320x240,DEPTH_16_BPP,3,GAMMA_NONE,FILTERS_RESAMPLE);
    rdpq_init();
    init_trig();
    seed_cells();
#if DREAM_FIXED
    init_fixed();
#endif
    tex=surface_alloc(DREAM_CI4?FMT_CI4:FMT_CI8,W,H);
    depth=surface_alloc(FMT_RGBA16,320,240);
    debugf("DREAM,START,version=2,ci=%u,art=%u,fixed=%u,hidden=%u,neural_weights=%u,mesh_triangles=%u\n",
           DREAM_CI4?4:8,DREAM_ART,DREAM_FIXED,NCA_HIDDEN,DREAM_ART?144:72,NU*NV*2);
    for(;;frame++) {
        uint32_t start=TICKS_READ();
        if((frame%3)==0) { inject_life(frame); neural_step(); }
        if((frame%3)==0) update_texture();
        uint32_t model_ticks=TICKS_SINCE(start);
        update_palette(frame);
        build_mesh(frame);
        surface_t *fb=display_get();
        rdpq_attach_clear(fb,&depth);
#if !DREAM_BG_TEX
        draw_background(frame);
#endif
        rdpq_set_mode_standard();
        rdpq_mode_combiner(RDPQ_COMBINER_TEX_SHADE);
        rdpq_mode_tlut(TLUT_RGBA16);
        rdpq_mode_persp(true);
        rdpq_mode_zbuf(true,true);
        rdpq_mode_filter(FILTER_BILINEAR);
        rdpq_texparms_t parms={.s.repeats=REPEAT_INFINITE,.t.repeats=REPEAT_INFINITE};
        rdpq_tex_upload(TILE0,&tex,&parms);
        rdpq_tex_upload_tlut(palettes,0,DREAM_CI4?16:256);
#if DREAM_BG_TEX
        draw_background_tex(frame);
        rdpq_mode_zbuf(true,true);
        rdpq_mode_persp(true);
        rdpq_mode_combiner(RDPQ_COMBINER_TEX_SHADE);
#endif
        draw_mesh();
#if DREAM_CAPTURE_PIXELS
        if(frame==119) {
            /* One-shot diagnostic: never resume an RSPQ command stream after
               large USB framebuffer logging. The first capture crashed on
               the following frame (RSPQ misaligned), while normal art runs
               remained stable. Preserve that failure; avoid retriggering it. */
            rdpq_detach_wait();
            capture_pixels(fb);
            debugf("DREAM,PIX_CAPTURE_DONE,holding_for_host_reboot\n");
            fflush(stderr);
            /* Keep CART IRQ active and avoid new RSPQ work. The session's
               AUX teardown reboots the guest and frees the SC64 lock. */
            while(1) wait_ms(100);
        } else rdpq_detach_show();
#else
        rdpq_detach_show();
#endif
        uint32_t draw_ticks=TICKS_SINCE(start);
        tick_nca_acc+=model_ticks;
        tick_draw_acc+=draw_ticks;
        samples++;
        if((frame%120)==119) {
            debugf("DREAM,FRAME,frames=%u,ci=%u,nca_us=%lu,submit_us=%lu,triangle_count=%u\n",
                  frame+1,DREAM_CI4?4:8,
                  (unsigned long)TICKS_TO_US(tick_nca_acc/samples),
                  (unsigned long)TICKS_TO_US(tick_draw_acc/samples),NU*NV*2);
            tick_nca_acc=0;tick_draw_acc=0;samples=0;
        }
    }
}
