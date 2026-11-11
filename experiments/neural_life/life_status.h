/* CPU-only persistent VI status. No heap, no RDP, no RSP, no second FB.
 * All pixels RGB5551. Caller owns the framebuffer + KSEG0 writeback.
 * This is a static fallback display for early initialization and stalls.
 */
#ifndef T64_LIFE_STATUS_H
#define T64_LIFE_STATUS_H
#include <stdint.h>
#include <stddef.h>

enum { LIFE_STATUS_OK=0, LIFE_STATUS_BOOT=1, LIFE_STATUS_ERR=2 };
static inline const uint8_t *life_status_glyph(char c) {
    static const uint8_t glyphs[][7]={
      {14,17,17,17,17,17,14}, /* 0 */
      {4,12,4,4,4,4,14},      /* 1 */
      {14,17,1,2,4,8,31},     /* 2 */
      {30,1,1,14,1,1,30},     /* 3 */
      {2,6,10,18,31,2,2},    /* 4 */
      {31,16,16,30,1,1,30},  /* 5 */
      {14,16,16,30,17,17,14},/* 6 */
      {31,1,2,4,8,8,8},       /* 7 */
      {14,17,17,14,17,17,14},/* 8 */
      {14,17,17,15,1,1,14},  /* 9 */
      {14,17,17,31,17,17,17},/* A */
      {30,17,17,30,17,17,30},/* B */
      {15,16,16,16,16,16,15},/* C */
      {30,17,17,17,17,17,30},/* D */
      {31,16,16,30,16,16,31},/* E */
      {31,16,16,30,16,16,16},/* F */
      {15,16,16,23,17,17,15},/* G */
      {17,17,17,31,17,17,17},/* H */
      {14,4,4,4,4,4,14},     /* I */
      {7,2,2,2,18,18,12},    /* J */
      {17,18,20,24,20,18,17},/* K */
      {16,16,16,16,16,16,31},/* L */
      {17,27,21,21,17,17,17},/* M */
      {17,25,21,19,17,17,17},/* N */
      {14,17,17,17,17,17,14},/* O */
      {30,17,17,30,16,16,16},/* P */
      {14,17,17,17,21,18,13},/* Q */
      {30,17,17,30,20,18,17},/* R */
      {15,16,16,14,1,1,30}, /* S */
      {31,4,4,4,4,4,4},      /* T */
      {17,17,17,17,17,17,14},/* U */
      {17,17,17,17,17,10,4},/* V */
      {17,17,17,21,21,21,10},/* W */
      {17,17,10,4,10,17,17},/* X */
      {17,17,10,4,4,4,4},   /* Y */
      {31,1,2,4,8,16,31},   /* Z */
      {0,0,0,31,0,0,0},     /* - */
      {0,4,0,0,4,0,0},     /* : */
      {0,0,0,0,0,0,0},     /* space */
    };
    unsigned idx=38;
    if(c>='0' && c<='9')idx=(unsigned)(c-'0');
    else if(c>='A' && c<='Z')idx=(unsigned)(c-'A'+10);
    else if(c=='-')idx=36;
    else if(c==':')idx=37;
    return glyphs[idx];
}
static inline void life_status_text(uint16_t *fb,int width,int height,
              int stride,int x,int y,const char *msg,uint16_t color){
    for(;*msg;msg++,x+=6){
        if(x+4>=width)break;
        if(x<0||y<0||y+6>=height)continue;
        const uint8_t *g=life_status_glyph(*msg);
        for(int row=0;row<7;row++)
            for(int col=0;col<5;col++)
                if(g[row]&(16>>col))
                    fb[(size_t)(y+row)*stride+x+col]=color;
    }
}
static inline void life_status_line(uint16_t *fb,int width,int height,
           int stride,const char *mode,unsigned frame,int state){
    if(height<16 || width<160)return;
    uint16_t bg=0x0843,ink=state==LIFE_STATUS_ERR?0xf801:
                         state==LIFE_STATUS_BOOT?0xffc1:0x07c1;
    for(int y=0;y<13;y++)
        for(int x=0;x<width;x++)
            fb[(size_t)y*stride+x]=bg;
    life_status_text(fb,width,height,stride,4,3,mode,ink);
    if(state==LIFE_STATUS_OK){
        char digits[7];
        digits[6]=0;
        for(int i=5;i>=0;i--){digits[i]=(char)('0'+frame%10);frame/=10;}
        life_status_text(fb,width,height,stride,width-44,3,digits,0xffff);
    }
}
static inline void life_status_boot(uint16_t *fb,int width,int height,
       int stride,const char *mode){
    for(int y=0;y<height;y++)
        for(int x=0;x<width;x++)
            fb[(size_t)y*stride+x]=0x0843;
    life_status_text(fb,width,height,stride,
            width/2-54,height/2-18,"NEURAL LIFE",0xffff);
    life_status_text(fb,width,height,stride,
            width/2-63,height/2+3,"VIDEO STARTING",0xffc1);
    /* Low-cost independent RGB markers, intentionally not a debug bar. */
    int mid=height/2+28;
    if(mid+4<height)for(int j=0;j<3;j++)
        for(int y=mid;y<mid+4;y++)for(int x=width/2-18+j*12;x<width/2-10+j*12;x++)
            fb[(size_t)y*stride+x]=(uint16_t[]){0xf801,0x07c1,0x003f}[j];
    life_status_line(fb,width,height,stride,mode,0,LIFE_STATUS_BOOT);
}
#endif
