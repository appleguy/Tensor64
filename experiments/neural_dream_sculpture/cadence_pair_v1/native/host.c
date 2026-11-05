/* CPU preview adapter. Shared model/palette/geometry code is generated verbatim
 * from ../main.c. This is a host illustration, never an RDP/VI capture. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef struct { void *buffer; int stride; } surface_t;
enum { FMT_CI8, FMT_CI4, FMT_RGBA16, RDPQ_COMBINER_FLAT,
       RDPQ_COMBINER_TEX_FLAT, RDPQ_COMBINER_TEX_SHADE };
static int TRIFMT_TEX, TRIFMT_FILL, TRIFMT_ZBUF_SHADE_TEX;
static void data_cache_hit_writeback(void *p, int n) { (void)p; (void)n; }
static void rdpq_set_mode_standard(void) {}
static void rdpq_mode_zbuf(bool a,bool b) { (void)a; (void)b; }
static void rdpq_mode_persp(bool a) { (void)a; }
static int combiner;
static void rdpq_mode_combiner(int a) { combiner=a; }
static uint32_t primitive;
#define RGBA32(r,g,b,a) (((uint32_t)(r)<<24)|((g)<<16)|((b)<<8)|(a))
static void rdpq_set_prim_color(uint32_t a) { primitive=a; }
static void rdpq_triangle(const int*,const float*,const float*,const float*);
#include "host_shared.inc"

static unsigned char image[320*240*3], previous[320*240*3];
static uint16_t previous_palette[256];
static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static void rgb(uint16_t p, double c[3]) {
    c[0]=((p>>11)&31)*255./31; c[1]=((p>>6)&31)*255./31; c[2]=((p>>1)&31)*255./31;
}
static void sample(float u,float v,double c[3]) {
    /* Host bilinear approximation, not the RDP's three-point filter. */
    int x=(int)floorf(u), y=(int)floorf(v); float fx=u-floorf(u),fy=v-floorf(v);
    c[0]=c[1]=c[2]=0;
    for(int j=0;j<2;j++) for(int i=0;i<2;i++) {
        int xx=(x+i)&31, yy=(y+j)&31;
        unsigned char q=((unsigned char*)tex.buffer)[yy*tex.stride+xx];
        double s[3]; rgb(palettes[q],s);
        float w=(i?fx:1-fx)*(j?fy:1-fy);
        for(int k=0;k<3;k++) c[k]+=s[k]*w;
    }
}
static float edge(const float*a,const float*b,float x,float y) { return (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]); }
static void rdpq_triangle(const int*fmt,const float*a,const float*b,const float*c) {
    float area=edge(a,b,c[0],c[1]); if(fabsf(area)<1e-5f) return;
    int x0=fmaxf(0,floorf(fminf(a[0],fminf(b[0],c[0])))),x1=fminf(319,ceilf(fmaxf(a[0],fmaxf(b[0],c[0]))));
    int y0=fmaxf(0,floorf(fminf(a[1],fminf(b[1],c[1])))),y1=fminf(239,ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))));
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++) {
        float wa=edge(b,c,x+.5f,y+.5f)/area,wb=edge(c,a,x+.5f,y+.5f)/area,wc=1-wa-wb;
        if(wa<0||wb<0||wc<0) continue;
        double color[3];
        if(fmt==&TRIFMT_FILL || combiner==RDPQ_COMBINER_FLAT) {
            color[0]=primitive>>24; color[1]=(primitive>>16)&255; color[2]=(primitive>>8)&255;
        } else {
            sample(wa*a[2]+wb*b[2]+wc*c[2],wa*a[3]+wb*b[3]+wc*c[3],color);
            for(int k=0;k<3;k++) color[k]*=(double)((primitive>>(24-k*8))&255)/255.;
        }
        for(int k=0;k<3;k++) image[(y*320+x)*3+k]=(unsigned char)color[k];
    }
}
static double dssim(void) {
    /* Mean 1-SSIM over 8x8 luma windows; population moments, C1/C2 from 255. */
    double total=0;
    for(int y=0;y<240;y+=8) for(int x=0;x<320;x+=8) {
        double a=0,b=0,aa=0,bb=0,ab=0;
        for(int j=0;j<8;j++) for(int i=0;i<8;i++) {
            int p=((y+j)*320+x+i)*3;
            double u=.2126*image[p]+.7152*image[p+1]+.0722*image[p+2];
            double v=.2126*previous[p]+.7152*previous[p+1]+.0722*previous[p+2];
            a+=u;b+=v;aa+=u*u;bb+=v*v;ab+=u*v;
        }
        a/=64;b/=64;aa=aa/64-a*a;bb=bb/64-b*b;ab=ab/64-a*b;
        total+=1-((2*a*b+6.5025)*(2*ab+58.5225))/((a*a+b*b+6.5025)*(aa+bb+58.5225));
    }
    return total/1200;
}
int main(int argc,char**argv) {
    if(argc!=3) return 2;
    FILE *csv=fopen(argv[1],"w"),*video=fopen(argv[2],"wb"); if(!csv||!video) return 3;
    tex.buffer=calloc(1024,1);tex.stride=32;
    init_trig();seed_cells();init_fixed();
    fprintf(csv,"frame,model_us,texture_build_us,host_frame_us,one_minus_ssim,rgb_mae,palette_energy,texture_changed\n");
    unsigned char oldtex[1024]={0};
    for(frame=0;frame<256;frame++) {
        double begin=seconds();
        if(DREAM_NCA_ENABLE && frame%DREAM_NCA_PERIOD==0) {inject_life(frame);neural_step();}
        double model=seconds();
        if(frame==0 || (!DREAM_TEXTURE_DISABLED && frame%DREAM_TEX_PERIOD==0)) update_texture();
        double texture_end=seconds();
        update_palette(DREAM_PALETTE_CYCLE?frame:0);
        memset(image,0,sizeof(image));draw_background_tex(frame);
        double end=seconds(),mae=0,energy=0;
        int changed=memcmp(oldtex,tex.buffer,1024)!=0;
        if(frame) {
            for(unsigned i=0;i<sizeof(image);i++) mae+=abs((int)image[i]-(int)previous[i]);
            for(int i=0;i<1024;i++) {
                unsigned idx=((unsigned char*)tex.buffer)[i]; double a[3],b[3];
                rgb(palettes[idx],a);rgb(previous_palette[idx],b);
                for(int k=0;k<3;k++) energy+=(a[k]-b[k])*(a[k]-b[k]);
            }
        }
        fprintf(csv,"%u,%.6f,%.6f,%.6f,%.9f,%.9f,%.9f,%d\n",frame,(model-begin)*1e6,(texture_end-model)*1e6,(end-begin)*1e6,
            frame?dssim():0,mae/(sizeof(image)*255.),energy/(1024*3*255.*255.),changed);
        if(fwrite(image,1,sizeof(image),video)!=sizeof(image)) return 4;
        memcpy(previous,image,sizeof(image));memcpy(previous_palette,palettes,sizeof(palettes));memcpy(oldtex,tex.buffer,1024);
    }
    free(tex.buffer);return fclose(csv)||fclose(video);
}
