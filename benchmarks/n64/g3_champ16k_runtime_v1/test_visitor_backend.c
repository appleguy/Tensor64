#include "visitor_backend.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static int32_t q[VISITOR_VOCAB]; static unsigned steps, cancels, resets, pick, alternate; static int failstep;
static unsigned encode(const uint8_t *p,size_t n,unsigned *o,unsigned cap) { if(n>cap)return 0; for(size_t i=0;i<n;i++)o[i]=p[i]+16; return n; }
static bool reset(void *p) { (void)p; steps=0; resets++; return true; }
static bool step(void *p,const unsigned *h,unsigned pos,bool logits,const int32_t **out) {
    (void)p; assert(pos==steps++ && h[pos]<VISITOR_VOCAB); if(failstep)return false;
    if(logits) { memset(q,0,sizeof q); q[pick]=100; if(alternate) q[alternate]=90; *out=q; } return true;
}
static void cancel(void *p) { (void)p; cancels++; }
static size_t bytes(unsigned id,const uint8_t **p) { static const uint8_t text[]={'A',0,255}; (void)id; *p=text; return sizeof text; }
int main(void) {
    visitor_backend b={0}; visitor_controls c={0,1,2,3,4,5,6,7,8}; visitor_driver d={reset,step,cancel,bytes,0};
    unsigned id; char piece[VISITOR_PIECE_MAX]; const uint8_t text[]="hi";
    assert(visitor_backend_begin(&b,&d,&c,encode,0,0,text,2,3)); assert(steps==0);
    for(unsigned i=0;i<5;i++) assert(visitor_backend_next(&b,&id,piece)==0);
    pick='h'+16; alternate=99;
    assert(visitor_backend_next(&b,&id,piece)==1 && id==99 && !strcmp(piece,"A??"));
    alternate=0; pick=1; assert(visitor_backend_next(&b,&id,piece)==2 && id==1);
    unsigned eos_steps=steps; unsigned eos_emitted=b.emitted; t64_t75 eos_sampler=b.sampler;
    id=99; piece[0]='x'; assert(visitor_backend_next(&b,&id,piece)==2 && id==1 && !piece[0]);
    assert(steps==eos_steps && b.emitted==eos_emitted && !memcmp(&b.sampler,&eos_sampler,sizeof eos_sampler));
    visitor_backend_cancel(&b); assert(cancels==1);
    uint8_t longtext[252]; memset(longtext,'x',sizeof longtext);
    assert(visitor_backend_begin(&b,&d,&c,encode,0,0,longtext,sizeof longtext,3)); assert(steps==0);
    for(unsigned i=0;i<255;i++) assert(visitor_backend_next(&b,&id,piece)==0);
    pick=99; assert(visitor_backend_next(&b,&id,piece)==1); assert(visitor_backend_next(&b,&id,piece)==3); visitor_backend_cancel(&b);
    failstep=1; assert(visitor_backend_begin(&b,&d,&c,encode,0,0,text,2,3));
    assert(visitor_backend_next(&b,&id,piece)==-1); assert(!b.active && cancels==3 && resets==3);
    puts("visitor backend state PASS");
}
