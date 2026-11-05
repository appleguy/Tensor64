/* Experiment-only instrumentation, included after the unchanged art renderer.
 * Never linked into, or written over, the accepted V16 ROM.
 */
#ifndef PAIR_HOOKS_H
#define PAIR_HOOKS_H
#include <stdio.h>
#ifndef PAIR_SEED
#define PAIR_SEED 0x41c6ce57u
#endif
static uint32_t pair_start_tick,pair_next_metric,pair_next_pixel;
static unsigned pair_events,pair_samples,pair_seam_errors;
static uint8_t pair_previous[1024],pair_previous_boundary[1024];
static uint8_t pair_mask[TEX_CELLS],pair_seen[TEX_CELLS];
static uint16_t pair_queue[TEX_CELLS];
static uint32_t pair_ms(void){return (uint32_t)((uint64_t)(uint32_t)(TICKS_READ()-pair_start_tick)*1000u/46875000u);}
static uint32_t pair_hash(const void *p,size_t n){
    const uint8_t *b=p;uint32_t h=2166136261u;
    for(size_t i=0;i<n;i++)h=(h^b[i])*16777619u;
    return h;
}
static void pair_start(void){
    pair_start_tick=TICKS_READ();
    debugf("PAIR,START,v=%d,seed=%lu,clock_hz=46875000,capture_hz=5,instrumented=1\n",LIFE_VERSION_TAG,(unsigned long)PAIR_SEED);
}
static void pair_controls(void){
    uint32_t ms=pair_ms();
    static const unsigned times[6]={2000,6000,12000,18000,24000,30000};
    static const char *names[6]={"DPAD_RIGHT","A_NUTRIENT","B_DAMAGE","Z_HEAT","R_FAMILY","START"};
    for(unsigned i=0;i<6;i++)if(ms>=times[i] && !(pair_events&(1u<<i))){
        uint32_t before=pair_hash(state[current],sizeof(state[0]));
        int oldx=cursor_x,oldmode=mode;
        if(i==0)cursor_x=(cursor_x+1)&31;
        if(i==1)disturbance(1,cursor_x,cursor_y,3);
        if(i==2)disturbance(0,cursor_x,cursor_y,3);
        if(i==3)disturbance(2,cursor_x,cursor_y,3);
        if(i==4){mode=(mode+1)%3;reset_world();}
        if(i==5)reset_world();
        debugf("PAIR,EVENT,name=%s,target_ms=%u,actual_ms=%lu,frame=%lu,before=%08lx,after=%08lx,cursor_before=%d,cursor_after=%d,mode_before=%d,mode_after=%d\n",names[i],times[i],(unsigned long)ms,(unsigned long)frame,(unsigned long)before,(unsigned long)pair_hash(state[current],sizeof(state[0])),oldx,cursor_x,oldmode,mode);
        pair_events|=1u<<i;
    }
    if(ms>=6000 && ms<7000)disturbance(1,cursor_x,cursor_y,3);
    if(ms>=12000 && ms<13000)disturbance(0,cursor_x,cursor_y,3);
    if(ms>=18000 && ms<19000)disturbance(2,cursor_x,cursor_y,3);
}
static unsigned pair_components(int w,int h,unsigned *longest){
    memset(pair_seen,0,(size_t)(w*h));unsigned count=0;*longest=0;
    for(int i=0;i<w*h;i++)if(pair_mask[i]&&!pair_seen[i]){
        unsigned head=0,tail=0;pair_queue[tail++]=(uint16_t)i;pair_seen[i]=1;
        while(head<tail){
            int q=pair_queue[head++],x=q%w,y=q/w;
            int next[4]={y*w+(x+w-1)%w,y*w+(x+1)%w,((y+h-1)%h)*w+x,((y+1)%h)*w+x};
            for(int j=0;j<4;j++)if(pair_mask[next[j]]&&!pair_seen[next[j]]){pair_seen[next[j]]=1;pair_queue[tail++]=(uint16_t)next[j];}
        }
        count++;if(tail>*longest)*longest=tail;
    }
    return count;
}
static void pair_metric(void){
    uint8_t macro[1024],boundary[1024];unsigned area=0,turnover=0,motion=0,maxcolony=0;
    for(int i=0;i<1024;i++)macro[i]=state[current][i].a[1]>.16f;
    for(int y=0;y<32;y++)for(int x=0;x<32;x++){
        int i=y*32+x;
        boundary[i]=macro[i]&&(macro[index_of(x-1,y)]!=macro[i]||macro[index_of(x+1,y)]!=macro[i]||macro[index_of(x,y-1)]!=macro[i]||macro[index_of(x,y+1)]!=macro[i]);
        area+=macro[i];turnover+=macro[i]!=pair_previous[i];motion+=boundary[i]!=pair_previous_boundary[i];
    }
    memcpy(pair_mask,macro,1024);
    unsigned colonies=pair_components(32,32,&maxcolony);
    const uint8_t *p=micro_phase[micro_current];unsigned thin=0,active=0,longest=0;
    for(int i=0;i<TEX_CELLS;i++)pair_mask[i]=(p[i]&15u)<2u;
    for(int y=0;y<TEX_H;y++)for(int x=0;x<TEX_W;x++){
        int i=y*TEX_W+x;
        if(pair_mask[i]){
            int neighbours=pair_mask[y*TEX_W+(x+TEX_W-1)%TEX_W]+pair_mask[y*TEX_W+(x+1)%TEX_W]+pair_mask[((y+TEX_H-1)%TEX_H)*TEX_W+x]+pair_mask[((y+1)%TEX_H)*TEX_W+x];
            active++;thin+=neighbours<=2;
        }
    }
    unsigned fine_components=pair_components(TEX_W,TEX_H,&longest);
    debugf("PAIR,METRIC,ms=%lu,frame=%lu,steps=%lu,colonies=%u,area=%u,turnover=%u,boundary_motion=%u,fine_active=%u,fine_thin=%u,fine_components=%u,fine_largest=%u,state_hash=%08lx,phase_hash=%08lx,seam_errors=%u\n",(unsigned long)pair_ms(),(unsigned long)frame,(unsigned long)life_steps,colonies,area,pair_samples?turnover:0,pair_samples?motion:0,active,thin,fine_components,longest,(unsigned long)pair_hash(state[current],sizeof(state[0])),(unsigned long)pair_hash(p,TEX_CELLS),pair_seam_errors);
    memcpy(pair_previous,macro,1024);memcpy(pair_previous_boundary,boundary,1024);pair_samples++;
}
static void pair_pixels(surface_t *fb){
    const uint16_t *p=fb->buffer;int stride=fb->stride/2,sx=256/TEX_W,sy=240/TEX_H;
    debugf("PAIR,PIX_BEGIN,ms=%lu,frame=%lu,w=%d,h=%d,sx=%d,sy=%d\n",(unsigned long)pair_ms(),(unsigned long)frame,TEX_W,TEX_H,sx,sy);
    static const char hex[]="0123456789abcdef";
    char row[TEX_W*4+1];
    for(int y=0;y<TEX_H;y++){
        for(int x=0;x<TEX_W;x++){
            unsigned c=p[y*sy*stride+x*sx];
            for(int yy=0;yy<sy;yy++)for(int xx=0;xx<sx;xx++)pair_seam_errors+=p[(y*sy+yy)*stride+x*sx+xx]!=c;
            for(int k=0;k<4;k++)row[x*4+k]=hex[(c>>(12-k*4))&15u];
        }
        row[TEX_W*4]=0;debugf("PAIR,PIX,row=%d,data=%s\n",y,row);
    }
    debugf("PAIR,PIX_END,seam_errors=%u\n",pair_seam_errors);
}
static void pair_sample(surface_t *fb){
    uint32_t ms=pair_ms();
    if(ms>=pair_next_pixel){pair_pixels(fb);pair_next_pixel=ms+200;}
    if(ms>=pair_next_metric){pair_metric();pair_next_metric=ms+1000;}
}
#endif
