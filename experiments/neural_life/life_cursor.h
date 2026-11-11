/* Tiny cached VI cursor overlay for the owner-qualified single framebuffer.
 * Exact 256x240 scanout, 128x120 internal texture. No RDP/second FB.
 * Caller flushes touched rows after this CPU cached write.
 */
#ifndef T64_LIFE_CURSOR_H
#define T64_LIFE_CURSOR_H
#include <stdint.h>
#include <stddef.h>
#include "life_controls.h"
#include "life_downsample.h"
#if LIFE_VIDEO_DOWNSAMPLE
#define LIFE_CUR_SCREEN_W 256
#elif LIFE_FINE_WIDE
#define LIFE_CUR_SCREEN_W 512
#else
#define LIFE_CUR_SCREEN_W 256
#endif
#define LIFE_CUR_SCREEN_H (LIFE_VIDEO_480I?480:240)
#if LIFE_VIDEO_DOWNSAMPLE
#define LIFE_CUR_XS 1
static inline int life_cursor_display_x(int x){return x/2;}
static inline int life_cursor_radius_px(int r){return (r+1)/2+1;}
#else
#define LIFE_CUR_XS (LIFE_CUR_SCREEN_W/LIFE_CTL_W)
static inline int life_cursor_display_x(int x){return x*LIFE_CUR_XS+LIFE_CUR_XS/2;}
static inline int life_cursor_radius_px(int r){return r*LIFE_CUR_XS;}
#endif
#define LIFE_CUR_YS (LIFE_CUR_SCREEN_H/LIFE_CTL_H)
static inline int life_cursor_min(int a,int b){return a<b?a:b;}
static inline int life_cursor_max(int a,int b){return a>b?a:b;}
static inline void life_cursor_restore(uint16_t *fb,size_t stride,
      const uint8_t *tex,size_t tex_stride,const uint16_t *palette,
      const uint8_t *badge,int cx,int cy,int radius){
    int r=life_cursor_radius_px(radius)+4;
    int xcen=life_cursor_display_x(cx);
    int left=life_cursor_max(0,xcen-r),right=life_cursor_min(LIFE_CUR_SCREEN_W-1,xcen+r);
    int top=life_cursor_max(0,cy*LIFE_CUR_YS+LIFE_CUR_YS/2-r),bottom=life_cursor_min(LIFE_CUR_SCREEN_H-1,cy*LIFE_CUR_YS+LIFE_CUR_YS/2+r);
    for(int y=top;y<=bottom;y++){
        int fy=y/LIFE_CUR_YS;
        for(int x=left;x<=right;x++){
#if LIFE_VIDEO_DOWNSAMPLE
            /* Restore identical two-cell filtered color as painter. */
            int k=fy*(int)tex_stride+x*2;
            int j=fy*LIFE_CTL_W+x*2;
            unsigned b0=badge?badge[j]:0,b1=badge?badge[j+1]:0;
            fb[(size_t)y*stride+x]=(b0||b1)?
                (uint16_t)((b0==2||b1==2)?0xd6ff:0x0843):
                life_rgba16_box2(palette[tex[k]],palette[tex[k+1]]);
#else
            int fx=x/LIFE_CUR_XS;
            int b=badge?badge[fy*LIFE_CTL_W+fx]:0;
            fb[(size_t)y*stride+x]=b?(uint16_t)(b==2?0xd6ff:0x0843):
                palette[tex[(size_t)fy*tex_stride+fx]];
#endif
        }
    }
}
static inline void life_cursor_draw(uint16_t *fb,size_t stride,
                                    const life_controls_t *ctl){
    int cx=life_cursor_display_x(ctl->x),cy=ctl->y*LIFE_CUR_YS+LIFE_CUR_YS/2;
    int radius=life_cursor_radius_px(ctl->radius)+1,rr=radius*radius;
    uint16_t ink=ctl->paused?0xf83f:
        (ctl->action==LIFE_CTL_PLANT?0x4fff:
         (ctl->action==LIFE_CTL_CLEAR?0xf801:
          (ctl->pulse_age>=0?0xffc1:0xd6ff)));
    for(int dy=-radius-1;dy<=radius+1;dy++){
        int y=cy+dy;if(y<0||y>=LIFE_CUR_SCREEN_H)continue;
        for(int dx=-radius-1;dx<=radius+1;dx++){
            int x=cx+dx;if(x<0||x>=LIFE_CUR_SCREEN_W)continue;
            int dd=dx*dx+dy*dy;
            int ring=(dd>=rr-2*radius && dd<=rr+2*radius);
            /* Four cardinal gaps make a reticle, not a closed hard-edged
               texture seam; center point marks exact active stamp cell. */
            if((dx==0&&dy==0) ||
               (ring && ((dx< -2||dx>2)&&(dy< -2||dy>2))))
                fb[(size_t)y*stride+x]=ink;
        }
    }
}
#endif
