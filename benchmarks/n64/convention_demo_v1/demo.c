#include "demo.h"
#include <string.h>

static void enter(demo *d, demo_state state) {
    d->state=state; d->entered_ms=d->now_ms;
}
static void finish(demo *d, const char *why) {
    if(d->backend_active && d->backend->cancel) d->backend->cancel();
    d->backend_active=false; d->result=why; enter(d,DEMO_RETURN);
}
static bool append(demo *d, const char *text) {
    size_t used=strlen(d->answer), n=strlen(text);
    if(n>=sizeof(d->answer)-used) { d->truncated=true; return false; }
    memcpy(d->answer+used,text,n+1); return true;
}
void demo_init(demo *d,const demo_assets *a,const demo_backend_api *b) {
    memset(d,0,sizeof(*d)); d->assets=a; d->backend=b;
    d->result=""; d->state=DEMO_TITLE;
}
bool demo_submit(demo *d,const uint8_t *bytes,size_t n) {
    if(d->state!=DEMO_MENU || !n || n>DEMO_INPUT_MAX || memchr(bytes,0,n)) return false;
    memcpy(d->question,bytes,n); d->question[n]=0;
    d->answer[0]=0; d->committed=0; d->truncated=false; d->live_ticks=0;
    d->cap=d->assets->menu[d->selected].cap; d->idle_ms=d->now_ms;
    d->result=""; enter(d,DEMO_LIVE);
    /* begin is deferred until a subsequent tick so LIVE is visible first. */
    return true;
}
void demo_tick(demo *d,uint64_t ms,uint32_t count,unsigned buttons) {
    d->now_ms=ms;
    if(d->count_ready && d->state==DEMO_LIVE)
        d->live_ticks+=(uint32_t)(count-d->previous_count);
    d->count_ready=true; d->previous_count=count;
    if(buttons) d->idle_ms=ms;
    if((d->state==DEMO_TITLE || d->state==DEMO_INTRO || d->state==DEMO_REPLAY) && buttons) {
        enter(d,DEMO_MENU); return;
    }
    switch(d->state) {
    case DEMO_TITLE:
        if(ms-d->entered_ms>=4000) enter(d,DEMO_INTRO);
        break;
    case DEMO_INTRO:
        if(ms-d->entered_ms>=8000) { d->committed=0; d->answer[0]=0; enter(d,DEMO_REPLAY); }
        break;
    case DEMO_REPLAY: {
        if(!d->assets->replay_count) { enter(d,DEMO_TITLE); break; }
        const demo_replay *r=&d->assets->replays[d->replay];
        uint64_t elapsed=ms-d->entered_ms;
        while(d->committed<r->count && elapsed>=r->tokens[d->committed].end_ms) {
            const demo_recorded_token *t=&r->tokens[d->committed++];
            d->last_id=t->id; (void)append(d,t->text);
        }
        if(elapsed>=(r->count?r->tokens[r->count-1].end_ms:0)+5000u) {
            d->replay=(d->replay+1)%d->assets->replay_count;
            d->committed=0; d->answer[0]=0; d->truncated=false; enter(d,DEMO_TITLE);
        }
        break;
    }
    case DEMO_MENU:
        if(buttons&DEMO_UP) d->selected=(d->selected+d->assets->menu_count-1)%d->assets->menu_count;
        if(buttons&DEMO_DOWN) d->selected=(d->selected+1)%d->assets->menu_count;
        if(buttons&DEMO_B) { enter(d,DEMO_TITLE); break; }
        if(buttons&DEMO_A) {
            const char *q=d->assets->menu[d->selected].text;
            (void)demo_submit(d,(const uint8_t *)q,strlen(q));
        } else if(ms-d->idle_ms>=90000) enter(d,DEMO_TITLE);
        break;
    case DEMO_LIVE: {
        if(buttons&DEMO_B) { finish(d,"Cancelled"); break; }
        if(!d->backend_active) {
            if(!d->backend || !d->backend->begin || !d->backend->next) {
                finish(d,"LIVE UNAVAILABLE: G1 adapter unbound"); break;
            }
            if(!d->backend->begin((const uint8_t *)d->question,strlen(d->question),d->cap)) {
                finish(d,"Runtime rejected input / context"); break;
            }
            d->backend_active=true;
        }
        char piece[DEMO_PIECE_MAX]={0}; unsigned id=0;
        int rc=d->backend->next(&id,piece);
        if(d->clock) {
            uint32_t after=d->clock();
            d->live_ticks+=(uint32_t)(after-d->previous_count); d->previous_count=after;
        }
        piece[sizeof(piece)-1]=0;
        if(rc<0) finish(d,"Runtime error");
        else if(rc==2) finish(d,"EOS");
        else if(rc==1) {
            d->committed++; d->last_id=id;
            if(!append(d,piece)) finish(d,"Display buffer full");
            else if(d->committed>=d->cap) finish(d,"Token cap");
        }
        break;
    }
    case DEMO_RETURN:
        if(buttons || ms-d->entered_ms>=15000) { d->idle_ms=ms; enter(d,DEMO_MENU); }
        break;
    }
}
const char *demo_state_name(demo_state s) {
    static const char *names[]={"TITLE [scripted]","INTRO [scripted]","REPLAY - recorded physical",
        "MENU [scripted]","LIVE","RETURN"};
    return names[(unsigned)s<6?s:0];
}
