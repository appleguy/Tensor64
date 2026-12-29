#include "joint_guest_consumer.h"
#include "joint_actions.inc"
#include "joint_cases.inc"
#include "joint_move.inc"
#include "head_pi_policy.inc"
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define N(a) (sizeof(a)/sizeof((a)[0]))
/* An immutable fixture catalog index names the entire manifest record.
 * The ready receipt lives across calls. Request ordinals never do. */
struct band { unsigned image,expert,lba,padded,valid; };
static const struct band e1={1,1,101,512,448}, e2={1,2,102,512,448};
static const struct band *live[2], *receipt;
static void bind_prior(struct jg_cart *slot,unsigned n) {
    assert(slot->retained && slot->state==JG_READY && receipt);
    slot->request=JG_NONE;
    for (unsigned i=0;i<n;i++)
        if (receipt==live[i]) slot->request=i;
}
struct result { unsigned source[HP_COUNT], length[HP_COUNT], output[HP_COUNT]; };
struct probe {
    struct result r;
    unsigned count, sectors, issues, sd, releases, early, stop, calls;
    unsigned pending, landing[2], folded[2];
    bool pwd0, staged, pause;
};

static int step(void *ctx, const struct jg_action *a) {
    struct probe *p=ctx;
    unsigned i=a->request, d=a->ram;
    p->calls++;
    if (p->stop==a->opcode) return -9;
    switch (a->opcode) {
    case JG_SD_ISSUE:
        assert(!p->pwd0 && !p->staged && i==p->issues);
        p->early+=i>p->releases;
        p->sd++;
        p->staged=true;
        break;
    case JG_SD_READY:
        assert(p->staged && !p->pwd0 && p->releases==i);
        p->staged=false;
        break;
    case JG_PI_ISSUE:
        assert(!p->pwd0 && !p->staged && !p->landing[d] && i==p->issues);
        p->pwd0=true;
        p->pending=d;
        p->issues++;
        p->early+=i>p->releases;
        if (p->count==HP_COUNT) {
            p->r.source[i]=hp_cart(i);
            p->r.length[i]=hp_sectors(i)*512;
        } else if (live[0]) {
            p->r.source[i]=live[i]->lba;
            p->r.length[i]=live[i]->padded;
        } else if (p->count==2) {
            p->r.source[i]=jg_tail_desc[i][0];
            p->r.length[i]=jg_tail_desc[i][1];
        } else {
            p->r.source[i]=100+i*p->sectors;
            p->r.length[i]=p->sectors*512;
        }
        assert(p->r.length[i]<=65536);
        break;
    case JG_PI_JOIN_RESTORE:
        assert(p->pwd0 && p->pending==d);
        p->pwd0=false;
        p->landing[d]=p->r.source[i]+p->r.length[i];
        break;
    case JG_USE:
        if (!p->pause) { p->pause=true; return JG_PAUSE; }
        p->pause=false;
        assert(p->landing[d] && !p->folded[d] && p->releases==i);
        p->r.output[i]=p->landing[d]^i;
        p->folded[d]=i+1;
        break;
    case JG_RELEASE:
        assert(p->folded[d]==i+1);
        p->landing[d]=p->folded[d]=0;
        p->releases++;
        break;
    case JG_KEEP:
        assert(!p->pwd0 && !p->staged && !receipt);
        receipt=live[i];
        break;
    case JG_EVICT:
        assert(!p->pwd0 && !p->staged && receipt && receipt!=live[i]);
        receipt=NULL;
        break;
    default: return JG_BAD;
    }
    return JG_DONE;
}

static struct probe run(const struct jg_action *rows,size_t n,unsigned count,unsigned destinations,
                        unsigned sectors,struct jg_cart *cart,unsigned stop) {
    struct jg_cursor s;
    struct jg_ram ram[2];
    struct probe p={.count=count,.sectors=sectors,.stop=stop};
    jg_init(&s,count,cart,rows==jg_move ? 2 : 1,ram,destinations);
    int rc;
    do { rc=jg_run(&s,rows,n,step,&p); } while (rc==JG_PAUSE);
    if (stop) {
        unsigned calls=p.calls;
        assert(rc==(stop==255 ? JG_BAD : -9));
        assert(jg_run(&s,rows,n,step,&p)==rc && p.calls==calls);
        if (stop==JG_USE) assert(s.pi && p.pwd0 && ram[1].state==JG_BUSY && ram[0].state==JG_READY);
        if (stop==JG_SD_READY) assert(s.sd && cart->state==JG_BUSY);
        if (stop==JG_PI_JOIN_RESTORE) assert(s.pi && ram[0].state==JG_BUSY);
    } else assert(rc==JG_DONE && p.releases==count && p.issues==count);
    return p;
}
#define RUN(rows,...) run(rows,N(rows),__VA_ARGS__)
int main(void) {
    struct jg_cart catalog={.catalog=true}, scratch={0}, carry[2]={{0}};
    struct probe one=RUN(jg_head_one,HP_COUNT,1,0,&catalog,0);
    struct probe two=RUN(jg_head_two,HP_COUNT,2,0,&catalog,0);
    assert(!memcmp(&one.r,&two.r,sizeof(one.r)) && !one.early && two.early==307);
    assert(two.r.length[307]==45568 && !two.sd);
    assert(RUN(jg_gate,16,1,56,&scratch,0).early==15);
    assert(RUN(jg_down_q4,12,1,37,&scratch,0).early==11);
    assert(RUN(jg_down_half,12,1,53,&scratch,0).early==11);
    assert(RUN(jg_tail,2,1,1,&scratch,0).early==1);
    live[0]=&e1;
    assert(RUN(jg_keep,1,1,1,carry,0).sd==1 && receipt==&e1);
    bind_prior(carry,1);
    assert(!RUN(jg_hit,1,1,1,carry,0).sd && carry->retained);
    live[0]=&e2;
    live[1]=&e1;
    bind_prior(carry,2);
    assert(carry->request==1);
    struct probe moved=RUN(jg_move,2,1,1,carry,0);
    assert(moved.sd==1 && moved.r.source[1]==e1.lba && moved.r.source[0]==e2.lba);
    live[0]=&e1;
    bind_prior(carry,1);
    assert(carry->request==0 && !RUN(jg_hit,1,1,1,carry,0).sd);
    live[0]=&e2;
    bind_prior(carry,1);
    assert(carry->request==JG_NONE);
    assert(RUN(jg_replace,1,1,1,carry,0).sd==1 && receipt==&e2);
    live[0]=live[1]=NULL;
    RUN(jg_head_two,HP_COUNT,1,0,&catalog,255);
    RUN(jg_head_two,HP_COUNT,2,0,&catalog,JG_USE);
    RUN(jg_head_one,HP_COUNT,1,0,&catalog,JG_PI_JOIN_RESTORE);
    RUN(jg_gate,16,1,56,&scratch,JG_SD_READY);
    puts("matched 308 PI outputs, early 0/307, SD 15/11/11/1, carry and sticky failures passed");
}
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
