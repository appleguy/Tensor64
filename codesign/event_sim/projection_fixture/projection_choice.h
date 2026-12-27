/* Fold 4 / step 21. One prior-state selection, then a separate token lookup.
 * No PI, cart I/O, queue operations or target routes. Use static workspace.
 * jobs are (page_id << 6) | dynamic_slot, first missing then retained.
 * page_id = layer*48 + expert*2 + page. The test forces every retained
 * slot to refresh after the prior readers have all joined.
 */
#ifndef T64_PROJECTION_CHOICE_H
#define T64_PROJECTION_CHOICE_H
#include <stdint.h>
#include "projection_input.h"

#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9
#define PROJECTION_FN __attribute__((noipa,unused))
#else
#define PROJECTION_FN __attribute__((noinline,unused))
#endif

struct projection_state {
    uint16_t jobs[63];
    uint8_t post[8];
    uint16_t bucket[253], next[576], order[63];
    uint8_t warm[576], used[63];
};

/* Input tops are previous rank zeros at layers 2, 5, 8 and 11.
 * previous is the live-slot array in insertion order.
 * Returns number of misses, or -1 for an invalid selector or slot.
 */
static PROJECTION_FN int projection_choose(struct projection_state *s,
        const uint8_t tops[4], const uint16_t previous[63]) {
    const uint8_t *row[4];
    for (unsigned i=0;i<4;i++) {
        if (tops[i]>=24) return -1;
        row[i]=projection_blend[24*i+tops[i]];
    }
    for (unsigned i=0;i<576;i++) s->warm[i]=0;
    for (unsigned i=0;i<253;i++) s->bucket[i]=65535;
    for (unsigned i=0;i<63;i++) s->used[i]=0;
    for (unsigned i=0;i<6;i++) s->warm[projection_fixed[i]]=1;
    /* Push high IDs first so a tie emits the lowest page ID first. */
    for (int k=287;k>=0;k--) {
        unsigned a=row[0][k]+row[1][k]+row[2][k]+row[3][k];
        unsigned b=a*9/10;
        unsigned id=2*k;
        s->next[id+1]=s->bucket[b];
        s->bucket[b]=id+1;
        s->next[id]=s->bucket[a];
        s->bucket[a]=id;
    }
    unsigned count=0;
    for (int b=252;b>=0 && count<63;b--) {
        for (unsigned id=s->bucket[b];id!=65535 && count<63;id=s->next[id]) {
            if (s->warm[id]) continue;
            s->order[count++]=id;
            s->warm[id]=2;
        }
    }
    if (count!=63) return -1;
    unsigned kept=0;
    for (unsigned i=0;i<63;i++) {
        unsigned packed=previous[i], id=packed>>6, slot=packed&63;
        if (id>=576 || slot>=63) return -1;
        if (s->warm[id]!=2) continue;
        s->warm[id]=3;
        s->used[slot]=1;
        s->jobs[kept++]=packed;
    }
    /* Move the small retained list to the tail in the original order. */
    unsigned misses=63-kept;
    for (unsigned i=kept;i>0;i--) s->jobs[misses+i-1]=s->jobs[i-1];
    unsigned pos=0, slot=0;
    for (unsigned i=0;i<63;i++) {
        unsigned id=s->order[i];
        if (s->warm[id]!=2) continue;
        while (slot<63 && s->used[slot]) slot++;
        if (slot>=63 || pos>=misses) return -1;
        s->jobs[pos++]=(id<<6)|slot++;
    }
    return pos==misses ? (int)pos : -1;
}

/* Once per choice, after input confirmation and after observing any
 * previous TAIL. The matched no-list arm prepares its warm mask off-clock.
 * A miss in the sorted table consults past layer-zero routes then the prior.
 */
static PROJECTION_FN int projection_post(struct projection_state *s, uint16_t token) {
    if (token==65535) return -1;
    unsigned lo=0,hi=128,n=0;
    const uint8_t *row=projection_fallback;
    while (lo<hi) {
        unsigned m=(lo+hi)/2;
        if (projection_tags[m]==token) {
            row=projection_post_rows[m];
            break;
        }
        if (projection_tags[m]<token) lo=m+1;
        else hi=m;
    }
    if (lo==hi && projection_recent_tags[token&63]==token) {
        for (unsigned i=0;i<8;i++) {
            unsigned id=2*projection_recent[token&63][i/2]+(i&1);
            if (!s->warm[id]) {
                s->post[n++]=id;
                s->warm[id]=4;
            }
        }
    }
    for (unsigned i=0;i<48 && n<8;i++) {
        unsigned id=row[i];
        if (!s->warm[id]) {
            s->post[n++]=id;
            s->warm[id]=4;
        }
    }
    return n==8 ? 8 : -1;
}
#undef PROJECTION_FN
#endif
/* Author · tensor64-sim · Codex GPT-6.3 Astra Extra High · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.11.14.2 */
