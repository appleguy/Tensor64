#include <libdragon.h>
#include <stdio.h>
#include <string.h>
#include "crash_recovery.h"
#include "sc64aux.h"
#include "demo.h"
#include "assets.h"

/* Stable observation only: Ares reads this after each displayed frame. */
volatile uint32_t demo_probe[10];
static demo shell;
static surface_t *screen;
static uint32_t count_read(void) { return TICKS_READ(); }
/* Existing libdragon graphics_draw_text path, same as sol5_video.h. Single
 * framebuffer. No new glyph rasterizer, font assets or RDP renderer. */
static void text(unsigned row,const char *s) {
    graphics_draw_text(screen,8,8+row*8,s);
}
static unsigned paragraph(unsigned row,unsigned max_rows,const char *s) {
    char line[31]; unsigned col=0,start=row;
    while(*s && row<start+max_rows) {
        unsigned char c=(unsigned char)*s++;
        if(c=='\n' || col==30) {
            line[col]=0; text(row++,line); col=0;
            if(c=='\n') continue;
            if(row>=start+max_rows) break;
        }
        line[col++]=(c>=32 && c<127)?c:'?';
    }
    if(col && row<start+max_rows) { line[col]=0; text(row++,line); }
    return row;
}
static const char *tail_lines(const char *s,unsigned max_chars) {
    size_t n=strlen(s); return n>max_chars?s+n-max_chars:s;
}
static void draw(void) {
    graphics_fill_screen(screen,graphics_make_color(16,24,40,255));
    text(0,"ULTRA / Tensor64"); text(2,demo_state_name(shell.state));
    char line[64];
    switch(shell.state) {
    case DEMO_TITLE:
        paragraph(6,7,"A language model on Nintendo 64");
        paragraph(15,5,"Press any button for questions"); break;
    case DEMO_INTRO:
        paragraph(5,9,shell.assets->intro); text(18,"[scripted]"); break;
    case DEMO_REPLAY: {
        const demo_replay *r=&shell.assets->replays[shell.replay];
        snprintf(line,sizeof line,"Recorded %u.%03u tok/s",r->milli_tok_s/1000,r->milli_tok_s%1000);
        text(4,line); text(5,"Nominal Count; decode-only");
        paragraph(7,4,r->question); paragraph(12,13,tail_lines(shell.answer,360));
        break;
    }
    case DEMO_MENU: {
        paragraph(4,3,shell.assets->pick_question);
        unsigned base=(shell.selected/4)*4;
        for(unsigned i=base;i<base+4 && i<shell.assets->menu_count;i++) {
            snprintf(line,sizeof line,"%c %s [scripted]",i==shell.selected?'>':' ',shell.assets->menu[i].id);
            text(8+(i-base)*4,line); paragraph(9+(i-base)*4,3,shell.assets->menu[i].text);
        }
        text(26,"D-pad: choose A: ask B: idle"); break;
    }
    case DEMO_LIVE:
    case DEMO_RETURN:
        paragraph(4,4,shell.question);
        paragraph(9,12,tail_lines(shell.answer,330));
        if(shell.backend && shell.backend->next && shell.live_ticks) {
            unsigned rate=(unsigned)((uint64_t)shell.committed*TICKS_PER_SECOND*1000/shell.live_ticks);
            snprintf(line,sizeof line,"Token %u/%u %u.%03u tok/s",shell.committed,shell.cap,rate/1000,rate%1000);
            text(23,line);
        } else text(23,"No live tokens committed");
        paragraph(25,3,shell.result); break;
    }
    if(shell.state!=DEMO_MENU) text(28,"Controller mode / keyboard off");
    demo_probe[0]=0x5436444du; demo_probe[1]=shell.state;
    demo_probe[2]=shell.selected; demo_probe[3]=shell.committed;
    demo_probe[4]=PhysicalAddr(screen->buffer); demo_probe[5]=screen->stride;
    heap_stats_t heap; sys_get_heap_stats(&heap);
    uint32_t used=get_memory_size()-heap.total+heap.used;
    if(used>demo_probe[6]) demo_probe[6]=used;
    demo_probe[7]++;
    demo_probe[8]=(uint32_t)shell.now_ms; demo_probe[9]=shell.replay;
    data_cache_hit_writeback((void *)demo_probe,sizeof demo_probe);
}
int main(void) {
    t64_crash_recovery_install();
    sc64aux_init(NULL); joypad_init();
    display_init(RESOLUTION_256x240,DEPTH_16_BPP,1,GAMMA_NONE,FILTERS_RESAMPLE);
    graphics_set_default_font();
    graphics_set_color(graphics_make_color(255,255,255,255),graphics_make_color(16,24,40,255));
    demo_init(&shell,&convention_assets,&demo_backend); shell.clock=count_read;
    uint32_t previous=TICKS_READ(); uint64_t elapsed=0;
    unsigned shown_state=~0u,shown_selected=~0u,shown_committed=~0u,shown_replay=~0u;
    uint64_t shown_second=~(uint64_t)0;
    for(;;) {
        uint32_t count=TICKS_READ(); elapsed+=(uint32_t)(count-previous); previous=count;
        joypad_poll(); joypad_buttons_t b=joypad_get_buttons_pressed(JOYPAD_PORT_1);
        unsigned buttons=(b.raw?DEMO_ANY:0)|(b.a?DEMO_A:0)|(b.b?DEMO_B:0)|
            (b.d_up?DEMO_UP:0)|(b.d_down?DEMO_DOWN:0);
        demo_tick(&shell,elapsed*1000/TICKS_PER_SECOND,count,buttons);
        uint64_t second=shell.now_ms/1000;
        if(shown_state!=(unsigned)shell.state || shown_selected!=shell.selected ||
           shown_committed!=shell.committed || shown_replay!=shell.replay ||
           (shell.state==DEMO_LIVE && shown_second!=second)) {
            screen=display_get(); draw(); display_show(screen);
            shown_state=shell.state; shown_selected=shell.selected;
            shown_committed=shell.committed; shown_replay=shell.replay; shown_second=second;
        }
        /* Clock/heartbeat observation independent of redraws. */
        demo_probe[8]=(uint32_t)shell.now_ms;
        demo_probe[7]++;
        data_cache_hit_writeback((void *)demo_probe,sizeof demo_probe);
        sc64aux_poll(); wait_ms(16);
    }
}
