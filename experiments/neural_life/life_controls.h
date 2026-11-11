/* Tensor64 Neural Life: portable, deterministic N64 living-brush controller.
 * No libdragon dependency: host tests use exactly the guest behavior.
 * N64 controller aim: analog stick/D-pad. A plant, B clear, Z pulse.
 * C-up/down brush size; C-left pause; C-right reset brush to medium.
 * L/R change biome WITHOUT destroying the current colony; START resets.
 */
#ifndef T64_NEURAL_LIFE_CONTROLS_H
#define T64_NEURAL_LIFE_CONTROLS_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#include "fine_world.h"
#define LIFE_CTL_W LIFE_FINE_W
#define LIFE_CTL_H LIFE_FINE_H
#define LIFE_CTL_CELLS (LIFE_CTL_W*LIFE_CTL_H)
enum { LIFE_CTL_NONE=0,LIFE_CTL_PLANT=1,LIFE_CTL_CLEAR=2,
       LIFE_CTL_PULSE=3,LIFE_CTL_HEAT=4 };
typedef struct {
    int8_t stick_x,stick_y;
    uint8_t d_left,d_right,d_up,d_down;
    uint8_t a,b,z,l,r,start,c_up,c_down,c_left,c_right;
} life_controls_input_t;
typedef struct {
    int x,y;                    /* intrinsic tissue cell coords */
    int radius;                 /* 1..6 fine cells, visibly adjustable */
    int mode;                   /* 0 coral, 1 bloom, 2 aurora */
    bool paused;
    int pulse_x,pulse_y,pulse_age; /* 0..20, -1 means none */
    int action;                 /* active stroke or one-shot impulse */
    unsigned frame;
    int repeat_x,repeat_y;      /* D-pad repeat counters */
} life_controls_t;

static inline int life_ctl_wrap(int x,int size){
    x%=size; return x<0?x+size:x;
}
static inline void life_controls_init(life_controls_t *s,int mode){
    *s=(life_controls_t){.x=LIFE_CTL_W/2,.y=LIFE_CTL_H/2,.radius=3,.mode=mode,.pulse_age=-1};
}
static inline int life_ctl_axis(int axis){
    if(axis>70)return 2;
    if(axis>22)return 1;
    if(axis< -70)return -2;
    if(axis< -22)return -1;
    return 0; /* calibrated deadzone on worn OEM sticks */
}
static inline int life_ctl_dpad(int neg,int pos,int *repeat){
    int dir=(pos!=0)-(neg!=0);
    if(!dir){*repeat=0;return 0;}
    /* immediate press, ~6-frame delay, then ~3-frame repeat */
    int move=(*repeat==0 || (*repeat>=6 && ((*repeat-6)%3)==0));
    (*repeat)++;
    if(*repeat>500)*repeat=6;
    return move?dir:0;
}
static inline void life_controls_step(life_controls_t *s,
       life_controls_input_t held,life_controls_input_t pressed){
    s->frame++;
    if(pressed.start){
        int mode=s->mode;
        life_controls_init(s,mode);
        s->action=LIFE_CTL_NONE; return;
    }
    if(pressed.l)s->mode=(s->mode+2)%3;
    if(pressed.r)s->mode=(s->mode+1)%3;
    if(pressed.c_up && s->radius<6)s->radius++;
    if(pressed.c_down && s->radius>1)s->radius--;
    if(pressed.c_right)s->radius=3;
    if(pressed.c_left)s->paused=!s->paused;
    int dx=life_ctl_axis(held.stick_x);
    int dy=life_ctl_axis(held.stick_y);
    /* D-pad is precise when the stick is neutral on that axis. */
    int dpx=life_ctl_dpad(held.d_left,held.d_right,&s->repeat_x);
    int dpy=life_ctl_dpad(held.d_down,held.d_up,&s->repeat_y);
    if(!dx)dx=dpx;
    if(!dy)dy=dpy;
    s->x=life_ctl_wrap(s->x+dx,LIFE_CTL_W);
    s->y=life_ctl_wrap(s->y-dy,LIFE_CTL_H);
    s->action=LIFE_CTL_NONE;
    if(pressed.z){
        s->pulse_x=s->x;s->pulse_y=s->y;s->pulse_age=0;
        s->action=LIFE_CTL_PULSE;
    }else if(held.a && !held.b){
        s->action=LIFE_CTL_PLANT;
    }else if(held.b && !held.a){
        s->action=LIFE_CTL_CLEAR;
    }
}
/* Brushing affects both old and new phase planes, so partial-band step
 * swaps cannot resurrect erased cells or delete newly planted ones. */
static inline void life_controls_brush(life_controls_t *s,
       uint8_t *phase0,uint8_t *phase1,uint8_t *energy){
    if(s->action!=LIFE_CTL_PLANT && s->action!=LIFE_CTL_CLEAR)return;
    const int r=s->radius;
    for(int dy=-r;dy<=r;dy++)for(int dx=-r;dx<=r;dx++){
        if(dx*dx+dy*dy>r*r)continue;
        int x=life_ctl_wrap(s->x+dx,LIFE_CTL_W);
        int y=life_ctl_wrap(s->y+dy,LIFE_CTL_H);
        int idx=y*LIFE_CTL_W+x;
        if(s->action==LIFE_CTL_PLANT){
            /* Structured phase gradient causes traveling waves without
               random edge sparkle. Bright afterglow makes impact immediate. */
            uint8_t phase=(uint8_t)((s->frame/3u+(unsigned)(dx+dy+16))&15u);
            phase0[idx]=phase;phase1[idx]=phase;
            if(energy[idx]<224)energy[idx]=224;
        }else{
            phase0[idx]=phase1[idx]=0;
            energy[idx]=0;
        }
    }
}
/* Traveling shockwave is applied after a fine band has been computed.
 * Age advances once per completed full tissue generation, never per
 * painted band. Geometry depends only on center/age so band order is exact.
 */
static inline void life_controls_pulse_band(const life_controls_t *s,
       uint8_t *newphase,uint8_t *energy,int first,int count){
    if(s->pulse_age<0 || s->pulse_age>20)return;
    int radius=s->pulse_age*3+2;
    int rmin=radius-2,rmax=radius+2;
    int lo=first<0?0:first,hi=first+count>LIFE_CTL_H?LIFE_CTL_H:first+count;
    for(int y=lo;y<hi;y++){
        int dy=y-s->pulse_y;
        if(dy> LIFE_CTL_H/2)dy-=LIFE_CTL_H;
        if(dy< -LIFE_CTL_H/2)dy+=LIFE_CTL_H;
        if(dy>rmax || dy< -rmax)continue;
        for(int x=0;x<LIFE_CTL_W;x++){
            int dx=x-s->pulse_x;
            if(dx> LIFE_CTL_W/2)dx-=LIFE_CTL_W;
            if(dx< -LIFE_CTL_W/2)dx+=LIFE_CTL_W;
            int d2=dx*dx+dy*dy;
            if(d2>=rmin*rmin && d2<=rmax*rmax){
                int i=y*LIFE_CTL_W+x;
                newphase[i]=(uint8_t)((newphase[i]+1)&15);
                if(energy[i]<192)energy[i]=192;
            }
        }
    }
}
static inline void life_controls_complete_generation(life_controls_t *s){
    if(s->pulse_age>=0){s->pulse_age++;if(s->pulse_age>20)s->pulse_age=-1;}
}
/* Cursor restoration and redraw are deliberately external to this header.
 * Video integration can update only a tiny rectangle, preserving VI bands. */
#endif
