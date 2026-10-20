/* Single-buffer diagnostic display. All timings include VI traffic and timer IRQs. */
#ifndef SOL5_VIDEO_H
#define SOL5_VIDEO_H

/* On-screen title names the real build (owner 2026-10-20 14:2x). */
#ifndef T64_SCREEN_TITLE
#ifdef SOL6_GEMV
#define T64_SCREEN_TITLE "Tensor64 SOL6 GEMV A/B"
#else
#define T64_SCREEN_TITLE "Tensor64 SOL5 benchmark"
#endif
#endif
#include <libdragon.h>
#include <stdint.h>
#include <stdio.h>
static surface_t *sol5_screen;
static volatile unsigned sol5_beats,sol5_irq_ticks;
static void sol5_video_tick(int overflow) {
    (void)overflow;uint32_t start=TICKS_READ();unsigned beat=++sol5_beats;
    volatile uint16_t *pixels=UncachedAddr(sol5_screen->buffer);
    unsigned stride=sol5_screen->stride/2;
    /* '+' and '-' alternate. Direct stores avoid allocator/graphics calls in IRQ. */
    for(unsigned y=0;y<8;y++)for(unsigned x=0;x<8;x++)
        pixels[(72+y)*stride+168+x]=(y==3||(beat&1u&&x==3))?0xffff:0x0001;
    sol5_irq_ticks+=(uint32_t)(TICKS_READ()-start);
}
static void sol5_video_init(void) {
    display_init(RESOLUTION_256x240,DEPTH_16_BPP,1,GAMMA_NONE,FILTERS_RESAMPLE);
    sol5_screen=display_get();graphics_fill_screen(sol5_screen,0x000000ff);
    graphics_set_default_font();
    graphics_set_color(0xffffffff,0x000000ff);
    graphics_draw_text(sol5_screen,16,24,T64_SCREEN_TITLE);
    graphics_draw_text(sol5_screen,16,48,"Loading / checking kernels");
    graphics_draw_text(sol5_screen,16,72,"CPU IRQ alive (1s):");
    graphics_draw_text(sol5_screen,16,104,"Progress below must advance");
    display_show(sol5_screen);timer_init();
    new_timer(TIMER_TICKS(1000000),TF_CONTINUOUS,sol5_video_tick);
}
static void sol5_video_progress(unsigned prompt,unsigned step,unsigned total) {
    char text[29];snprintf(text,sizeof(text),"Case %u step %u/%u      ",prompt%1000,step%1000,total%1000);
    graphics_draw_text(sol5_screen,16,128,text);
}
static void sol5_video_finish(bool passed) {
    graphics_draw_text(sol5_screen,16,48,passed?"COMPLETE - verification next":"FAILED - evidence preserved ");
}
static void sol5_video_log(void) {
    t64_hwtelemetry_logf("T64BENCH,SOL5_VIDEO,hz=1,width=256,height=240,framebuffer_bytes=122880,beats=%u,irq_ticks=%u\n",sol5_beats,sol5_irq_ticks);
}
#endif
