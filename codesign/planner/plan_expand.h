#ifndef PLAN_EXPAND_H
#define PLAN_EXPAND_H
/* The rule of codesign/planner/program.py in C: turns the generated table (program.header, included first as `plan_*`)
 * into card reads and bus transfers, one at a time, with counts instead of times. No allocation, no clock, no I/O.
 *
 *   plan_begin(&p)                     start of a token
 *   plan_dense(&p,step,ram_out,&move)  true: one transfer. false: the block is used in place
 *   plan_unit(&p,wave,rank,unit,warm)  start one unit of a wave, then plan_band until it returns false
 *   plan_band(&p,&read,&move)          next band. read.bytes is nonzero when a card read must be queued before the move
 *
 * read: may be posted once `after` transfers have ended. move: may start once `sd` reads are complete and `need` are released.
 * Author: t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3 */
#include <stdbool.h>
#include <stdint.h>
struct plan_read { uint32_t lba,bytes,to,after; };
struct plan_move { uint32_t source,to,bytes,sd,need; };
enum { PLAN_LIVE=16 };
struct plan_state {
    uint32_t moves,reads,turn,last[plan_pages];         /* running counts; last transfer of each page's read */
    struct { uint32_t from,to,need; } live[PLAN_LIVE];  /* what lies in the landings and the transfer that put it there */
    unsigned lives;
    uint32_t wave,unit,band,end,from,at;                /* unit in progress: bands [band,end) lie at `from` */
    uint32_t home,keep;
    bool warm;
};
static inline void plan_begin(struct plan_state *p) { *p=(struct plan_state){0}; }

/* False: the bytes fit no landing, a planner error the guest must stop on. */
static inline bool plan_land(struct plan_state *p,uint32_t bytes,uint32_t *to,uint32_t *need)
{
    bool found=false;
    for (unsigned w=0;w<plan_landings;w++) {
        uint32_t a=plan_landing[w][0],end=a+plan_landing[w][1];
        for (unsigned i=0;i<=p->lives;i++) {
            uint32_t x=i ? p->live[i-1].to : a,n=0;
            if (i && (p->live[i-1].from<a || p->live[i-1].from>=end)) continue;
            if (x+bytes>end) continue;
            for (unsigned j=0;j<p->lives;j++)
                if (p->live[j].from<x+bytes && x<p->live[j].to && p->live[j].need>n) n=p->live[j].need;
            if (!found || n<*need || (n==*need && x<*to)) { *need=n; *to=x; found=true; }
        }
    }
    if (!found) return false;
    unsigned k=0;
    for (unsigned j=0;j<p->lives;j++)
        if (p->live[j].from>=*to+bytes || p->live[j].to<=*to) p->live[k++]=p->live[j];
    if (k==PLAN_LIVE) return false;
    p->live[k].from=*to; p->live[k].to=*to+((bytes+15u)&~15u); p->live[k].need=p->moves+1u;
    p->lives=k+1u;
    return true;
}
static inline bool plan_move(struct plan_state *p,uint32_t source,uint32_t bytes,uint32_t sd,struct plan_move *m)
{
    m->source=source; m->bytes=bytes; m->sd=sd;
    if (!plan_land(p,bytes,&m->to,&m->need)) return false;
    ++p->moves;
    return true;
}
static inline void plan_unit(struct plan_state *p,unsigned wave,unsigned rank,unsigned unit,bool warm)
{
    p->wave=wave; p->unit=unit; p->band=p->end=p->at=0; p->warm=warm;
    p->home=plan_home[wave][rank].at; p->keep=plan_home[wave][rank].keep;
}
/* 1: a band. 0: the unit is done. -1: planner error. */
static inline int plan_band(struct plan_state *p,struct plan_read *r,struct plan_move *m)
{
    const uint16_t *sectors=plan_sectors[plan_wave[p->wave][2]];
    r->bytes=0;
    if (p->band==plan_bands) return 0;
    uint32_t bytes=sectors[p->band]*512u,sd=0;
    if (p->band<p->keep && p->warm) p->from=p->home+p->at;
    else {
        if (p->band>=p->end) {
            bool fill=p->band<p->keep;
            uint32_t stop=fill ? p->keep : plan_bands;
            p->end=p->band+plan_join<stop ? p->band+plan_join : stop;
            for (uint32_t b=p->band;b<p->end;b++) r->bytes+=sectors[b]*512u;
            r->lba=plan_wave[p->wave][0]+p->unit*plan_wave[p->wave][1]+p->at/512u;
            r->after=0;
            if (fill) r->to=p->home+p->at;
            else {
                uint32_t page=p->turn++%plan_pages;
                if (r->bytes>plan_page_bytes) return -1;
                r->to=plan_page[page]; r->after=p->last[page];
                p->last[page]=p->moves+p->end-p->band;
            }
            p->from=r->to;
            ++p->reads;
        }
        sd=p->reads;
    }
    if (!plan_move(p,p->from,bytes,sd,m)) return -1;
    p->from+=bytes; p->at+=bytes; ++p->band;
    return 1;
}
#endif
