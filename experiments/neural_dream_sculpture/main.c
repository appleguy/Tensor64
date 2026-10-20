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
#ifndef DREAM_BG_FAST
#define DREAM_BG_FAST 0
#endif
/* Independent controlled rendering variants. 0=full, 1=2D kaleidoscope only,
   2=3D sculpture only. Never touch the shared SC64 lane from a build. */
#ifndef DREAM_SCENE
#define DREAM_SCENE 0
#endif
#ifndef DREAM_NCA_ENABLE
#define DREAM_NCA_ENABLE 1
#endif
#ifndef DREAM_NCA_PERIOD
#define DREAM_NCA_PERIOD 3
#endif
/* Default OFF, Q8 feedback toward an *inference-generated* 20-step snapshot.
   19/256 approximates the .075 host candidate; no target pixels in ROM. */
#ifndef DREAM_ANCHOR_Q8
#define DREAM_ANCHOR_Q8 0
#endif
#if DREAM_ANCHOR_Q8 < 0 || DREAM_ANCHOR_Q8 > 255
#error "Anchor strength must be unsigned Q8 in 0..255"
#endif
#ifndef DREAM_TEX_PERIOD
#define DREAM_TEX_PERIOD 3
#endif
#if DREAM_NCA_PERIOD < 1 || DREAM_NCA_PERIOD > 60 || DREAM_TEX_PERIOD < 1 || DREAM_TEX_PERIOD > 60
#error "Neural/texture update period must be 1..60 frames"
#endif
#ifndef DREAM_PALETTE_CYCLE
#define DREAM_PALETTE_CYCLE 1
#endif
#ifndef DREAM_PALETTE_STYLE
#define DREAM_PALETTE_STYLE 0
#endif
#ifndef DREAM_SYNC_FENCE
#define DREAM_SYNC_FENCE 0
#endif
#ifndef DREAM_STAGED_FENCE
#define DREAM_STAGED_FENCE 0
#endif
#if DREAM_STAGED_FENCE && !DREAM_SYNC_FENCE
#error "RSP syncpoint separation requires a deliberate synchronous RDP fence"
#endif
#ifndef DREAM_FAMILY
#define DREAM_FAMILY 0
#endif
#ifndef DREAM_UPSCALE
#define DREAM_UPSCALE 0
#endif
#if DREAM_UPSCALE && !DREAM_CI4
#error "64x64 tile with TLUT fits TMEM only as CI4; enable DREAM_CI4=1"
#endif
#if DREAM_ART
#if DREAM_FAMILY == 1
#include "image_nca_coral_weights.h"
#elif DREAM_FAMILY == 2
#include "image_nca_caustic_weights.h"
#elif DREAM_FAMILY == 3
/* Long-horizon-trained coral candidate: host numerical gate only. */
#include "image_nca_coral_longtrain_shortguard_candidate.h"
#else
#include "image_nca_weights.h"
#endif
#else
#include "nca_weights.h"
#endif

#define W 32
#define H 32
#define TW (DREAM_UPSCALE ? 64 : 32)
#define TH (DREAM_UPSCALE ? 64 : 32)
#ifndef DREAM_MESH_U
#define DREAM_MESH_U 24
#endif
#ifndef DREAM_MESH_V
#define DREAM_MESH_V 12
#endif
#if DREAM_MESH_U < 8 || DREAM_MESH_U > 64 || DREAM_MESH_V < 4 || DREAM_MESH_V > 32
#error "Unsupported mesh shape: choose U in 8..64 and V in 4..32"
#endif
#define NU DREAM_MESH_U
#define NV DREAM_MESH_V
/* The 2D wedge count must remain fixed in mesh-density controls. */
#define DREAM_BG_SLICES 24
#define PI 3.14159265358979323846f
#ifndef DREAM_CI4
#define DREAM_CI4 0
#endif

typedef struct { float a, b; } Cell;
typedef struct { float x,y,z,u,v; } Vert;
typedef struct { float px[10]; } Screen;
static Cell cells[2][W*H];
static int buffer_id=0;
#if DREAM_ANCHOR_Q8 > 0
static Cell anchor_state[W*H];
static unsigned neural_updates=0;
#endif
static Vert mesh[(NU+1)*(NV+1)];
static Screen verts[(NU+1)*(NV+1)];
static float ctu[NU+1], stu[NU+1], ctv[NV+1], stv[NV+1];
#if DREAM_BG_FAST
static float bg_c[DREAM_BG_SLICES+1], bg_s[DREAM_BG_SLICES+1];
#endif
static float waves[256];
static uint16_t palettes[256] __attribute__((aligned(16)));
#if !DREAM_ART
static uint32_t rngstate=0x41c6ce57u;
#endif
static uint32_t tick_draw_acc, tick_nca_acc, samples;
static uint32_t tick_cpu_mesh_acc, tick_fb_wait_acc, tick_rdp_record_acc, tick_detach_acc;
static uint32_t tick_rsp_wait_acc;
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
#if DREAM_ANCHOR_Q8 > 0
    ++neural_updates;
    if(neural_updates==20) {
        /* 8KiB checkpoint generated locally by trained integer NCA;
           first 20 updates render normally with zero anchoring overhead. */
        memcpy(anchor_state,cells[buffer_id],sizeof(anchor_state));
    } else if(neural_updates>20) {
        const float alpha=(float)DREAM_ANCHOR_Q8/256.f;
        Cell *cur=cells[buffer_id];
        for(int i=0;i<W*H;i++) {
            cur[i].a=bounded(cur[i].a*(1.f-alpha)+anchor_state[i].a*alpha);
            cur[i].b=bounded(cur[i].b*(1.f-alpha)+anchor_state[i].b*alpha);
        }
    }
#endif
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
    for(int y=0;y<TH;y++) {
        uint8_t *line=dst+y*tex.stride;
        for(int x=0;x<TW;x++) {
#if DREAM_UPSCALE
            /* 2x bilinear RDRAM texture reconstruction from 32x32 neural grid.
               No extra ML cells, weights or inference; repeats wrap toroidally.
               64x64 CI4 = 2048 bytes fits RDP TMEM alongside a TLUT. */
            int gx=x>>1, gy=y>>1;
            float fx=(x&1)*.5f, fy=(y&1)*.5f;
            float p00=cur[cell_index(gx,gy)].b;
            float p10=cur[cell_index(gx+1,gy)].b;
            float p01=cur[cell_index(gx,gy+1)].b;
            float p11=cur[cell_index(gx+1,gy+1)].b;
            float neural=(p00*(1.f-fx)+p10*fx)*(1.f-fy)+
                         (p01*(1.f-fx)+p11*fx)*fy;
            int idx=(int)(255.f*bounded(neural));
#else
#if DREAM_ART
            int idx=(int)(255.f*bounded(cur[y*W+x].b));
#else
            int idx=lum_index(cur[y*W+x].a,cur[y*W+x].b,x,y,frame);
#endif
#endif
#if DREAM_CI4
            uint8_t color=(uint8_t)(idx>>4);
            if((x&1)==0) line[x>>1]=(uint8_t)(color<<4);
            else line[x>>1]|=color;
#else
            line[x]=(uint8_t)idx;
#endif
        }
    }
    data_cache_hit_writeback(tex.buffer,tex.stride*TH);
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
    /* Palette program styles share the learned CI indices and RDP render
       path. The 4-node gradients loop at 256 phases, with integer lerp. */
    static const uint8_t anchors[3][4][3]={
       {{20,5,54},{138,24,238},{3,229,245},{251,48,188}},     /* UV */
       {{1,19,40},{7,177,177},{255,224,127},{255,43,91}},    /* bio */
       {{13,4,38},{193,30,67},{255,170,30},{99,22,182}},     /* lava */
    };
    int count=DREAM_CI4?16:256;
    for(int i=0;i<count;i++) {
        int phase=(i*(DREAM_CI4?17:(DREAM_PALETTE_STYLE?1:2)) + (int)(f*2))&255;
        int r,g,b;
#if DREAM_PALETTE_STYLE != 0
        const uint8_t (*key)[3]=anchors[(DREAM_PALETTE_STYLE-1)%3];
        int a=phase>>6, bidx=(a+1)&3, frac=phase&63;
        r=(key[a][0]*(64-frac)+key[bidx][0]*frac)>>6;
        g=(key[a][1]*(64-frac)+key[bidx][1]*frac)>>6;
        b=(key[a][2]*(64-frac)+key[bidx][2]*frac)>>6;
#else
        r=channel(phase+0);
        g=channel(phase+85);
        b=channel(phase+171);
#endif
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
#if DREAM_BG_FAST
    for(int k=0;k<=DREAM_BG_SLICES;k++) {
        float a=2.f*PI*k/DREAM_BG_SLICES;
        bg_c[k]=cosf(a);bg_s[k]=sinf(a);
    }
#endif
}
static void build_mesh(unsigned f) {
    const Cell *c=cells[buffer_id];
    float ry=.0060f*f, rx=.0040f*f;
    float cy=cosf(ry), sy=sinf(ry), cx=cosf(rx), sx=sinf(rx);
    float wobble=.14f*waves[(f*2)&255];
    for(int i=0;i<=NU;i++) for(int j=0;j<=NV;j++) {
        int k=i*(NV+1)+j;
        float cellb=c[cell_index((i*W)/NU,(j*H)/NV)].b;
        /* Neural displacement plus a gentle trefoil/flower geometry morph. */
        float flower=.18f*waves[(int)((i*3.f/NU+j*2.f/NV)*255.f + f)&255];
        float minor=.65f + wobble + .18f*(cellb-.28f)+flower;
        float radial=1.55f+minor*ctv[j];
        float x=radial*ctu[i], y=radial*stu[i], z=minor*stv[j];
        float ty=y*cx-z*sx, tz=y*sx+z*cx;
        float tx=x*cy+tz*sy, tz2=-x*sy+tz*cy;
        float camera_z=5.7f+tz2;
        float perspective=240.f/camera_z;
        float u=(float)TW*i/NU, v=(float)TH*j/NV;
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
    for(int k=0;k<DREAM_BG_SLICES;k++) {
        float a=spin+2.f*PI*k/DREAM_BG_SLICES, b=spin+2.f*PI*(k+1)/DREAM_BG_SLICES;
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
#if DREAM_BG_FAST
    /* One cos/sin pair per frame, rather than ~144 calls across 24 wedges.
       Addition formulas reproduce the original angles within FP32 roundoff. */
    float cs=cosf(spin), ss=sinf(spin);
    float ct=cosf(scroll), st=sinf(scroll);
    float uv_c[4]={ct,-st,-ct,st};
    float uv_s[4]={st,ct,-st,-ct};
#endif
    for(int k=0;k<DREAM_BG_SLICES;k++) {
#if DREAM_BG_FAST
        float sa=bg_c[k]*cs-bg_s[k]*ss;
        float ta=bg_s[k]*cs+bg_c[k]*ss;
        float sb=bg_c[k+1]*cs-bg_s[k+1]*ss;
        float tb=bg_s[k+1]*cs+bg_c[k+1]*ss;
#else
        float a=2.f*PI*k/DREAM_BG_SLICES+spin;
        float b=2.f*PI*(k+1)/DREAM_BG_SLICES+spin;
        float sa=cosf(a), ta=sinf(a), sb=cosf(b), tb=sinf(b);
#endif
        float radial=226.f;
        int pos=k%4,next=(k+1)%4;
        float rr=(float)TW*.47f;
#if DREAM_BG_FAST
        float ua=(float)TW*.5f+rr*uv_c[pos];
        float va=(float)TH*.5f+rr*uv_s[pos];
        float ub=(float)TW*.5f+rr*uv_c[next];
        float vb=(float)TH*.5f+rr*uv_s[next];
#else
        float ua=(float)TW*.5f+rr*cosf(PI*.5f*pos+scroll);
        float va=(float)TH*.5f+rr*sinf(PI*.5f*pos+scroll);
        float ub=(float)TW*.5f+rr*cosf(PI*.5f*next+scroll);
        float vb=(float)TH*.5f+rr*sinf(PI*.5f*next+scroll);
#endif
        float mirror=(k&1)?-1.f:1.f;
        float center[5]={cx,cy,(float)TW*.5f+mirror*waves[(f*2)&255]*5.f,(float)TH*.5f,1.f};
        float edge1[5]={cx+radial*sa,cy+radial*ta,ua,va,1.f};
        float edge2[5]={cx+radial*sb,cy+radial*tb,ub,vb,1.f};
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
    tex=surface_alloc(DREAM_CI4?FMT_CI4:FMT_CI8,TW,TH);
    depth=surface_alloc(FMT_RGBA16,320,240);
    debugf("DREAM,START,version=2,ci=%u,art=%u,fixed=%u,hidden=%u,neural_weights=%u,mesh_triangles=%u\n",
           DREAM_CI4?4:8,DREAM_ART,DREAM_FIXED,NCA_HIDDEN,DREAM_ART?144:72,
           DREAM_SCENE==1?0:NU*NV*2);
    for(;;frame++) {
        uint32_t start=TICKS_READ();
#if DREAM_NCA_ENABLE
        if((frame%DREAM_NCA_PERIOD)==0) { inject_life(frame); neural_step(); }
#endif
        if((frame%DREAM_TEX_PERIOD)==0) update_texture();
        uint32_t model_ticks=TICKS_SINCE(start);
        update_palette(DREAM_PALETTE_CYCLE?frame:0);
#if DREAM_SCENE != 1
        build_mesh(frame);
#endif
        uint32_t cpu_mesh_ticks=TICKS_SINCE(start)-model_ticks;
        uint32_t wait_begin=TICKS_READ();
        surface_t *fb=display_get();
        uint32_t fb_wait_ticks=TICKS_SINCE(wait_begin);
        uint32_t record_begin=TICKS_READ();
        rdpq_attach_clear(fb,&depth);
#if !DREAM_BG_TEX && DREAM_SCENE != 2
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
#if DREAM_BG_TEX && DREAM_SCENE != 2
        draw_background_tex(frame);
        rdpq_mode_zbuf(true,true);
        rdpq_mode_persp(true);
        rdpq_mode_combiner(RDPQ_COMBINER_TEX_SHADE);
#endif
#if DREAM_SCENE != 1
        draw_mesh();
#endif
        uint32_t record_ticks=TICKS_SINCE(record_begin);
        uint32_t rsp_wait_ticks=0;
#if DREAM_STAGED_FENCE
        /* RSP has consumed the queued RDPQ commands, but the RDP can still
           rasterize after this point. The upcoming detach_wait completes it.
           These are blocking critical-path tails, not isolated total work. */
        rspq_syncpoint_t rsp_done=rspq_syncpoint_new();
        rspq_flush();
        uint32_t rsp_begin=TICKS_READ();
        rspq_syncpoint_wait(rsp_done);
        rsp_wait_ticks=TICKS_SINCE(rsp_begin);
#endif
        uint32_t detach_begin=TICKS_READ();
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
#if DREAM_SYNC_FENCE
        rdpq_detach_wait();
        display_show(fb);
#else
        rdpq_detach_show();
#endif
#endif
        uint32_t detach_ticks=TICKS_SINCE(detach_begin);
        uint32_t draw_ticks=TICKS_SINCE(start);
        tick_nca_acc+=model_ticks;
        tick_draw_acc+=draw_ticks;
        tick_cpu_mesh_acc+=cpu_mesh_ticks;
        tick_fb_wait_acc+=fb_wait_ticks;
        tick_rdp_record_acc+=record_ticks;
        tick_detach_acc+=detach_ticks;
        tick_rsp_wait_acc+=rsp_wait_ticks;
        samples++;
        if((frame%120)==119) {
            debugf("DREAM,FRAME,frames=%u,ci=%u,nca_us=%lu,submit_us=%lu,triangle_count=%u\n",
                  frame+1,DREAM_CI4?4:8,
                  (unsigned long)TICKS_TO_US(tick_nca_acc/samples),
                  (unsigned long)TICKS_TO_US(tick_draw_acc/samples),
                  DREAM_SCENE==1?0:NU*NV*2);
            debugf("DREAM,PROFILE,frames=%u,scene=%u,family=%u,upscale=%u,bgtex=%u,nca=%u,palette=%u,fence=%u,staged=%u,palette_style=%u,nca_period=%u,tex_period=%u,bg_fast=%u,anchor_q8=%u,model_us=%lu,cpu_mesh_us=%lu,fb_wait_us=%lu,rdpq_record_us=%lu,rsp_tail_us=%lu,detach_us=%lu,frame_us=%lu\n",
                   frame+1,DREAM_SCENE,DREAM_FAMILY,DREAM_UPSCALE,DREAM_BG_TEX,DREAM_NCA_ENABLE,DREAM_PALETTE_CYCLE,DREAM_SYNC_FENCE,DREAM_STAGED_FENCE,
                   DREAM_PALETTE_STYLE,DREAM_NCA_PERIOD,DREAM_TEX_PERIOD,DREAM_BG_FAST,DREAM_ANCHOR_Q8,
                   (unsigned long)TICKS_TO_US(tick_nca_acc/samples),
                   (unsigned long)TICKS_TO_US(tick_cpu_mesh_acc/samples),
                   (unsigned long)TICKS_TO_US(tick_fb_wait_acc/samples),
                   (unsigned long)TICKS_TO_US(tick_rdp_record_acc/samples),
                   (unsigned long)TICKS_TO_US(tick_rsp_wait_acc/samples),
                   (unsigned long)TICKS_TO_US(tick_detach_acc/samples),
                   (unsigned long)TICKS_TO_US(tick_draw_acc/samples));
            tick_nca_acc=0;tick_draw_acc=0;tick_cpu_mesh_acc=0;tick_fb_wait_acc=0;
            tick_rdp_record_acc=0;tick_detach_acc=0;tick_rsp_wait_acc=0;samples=0;
        }
    }
}
