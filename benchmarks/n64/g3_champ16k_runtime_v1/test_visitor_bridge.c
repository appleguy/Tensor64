#include "visitor_demo_bridge.h"
#include "demo.h"
#include <assert.h>
#include <string.h>
#include <stdio.h>
static int32_t q[VISITOR_VOCAB]; static unsigned steps, cancelled, pick;
static bool reset(void *p) { (void)p; steps=0; return true; }
static bool step(void *p,const unsigned *h,unsigned pos,bool logits,const int32_t **out) {
    (void)p; assert(pos==steps++ && h[pos]<VISITOR_VOCAB);
    if(logits) { memset(q,0,sizeof q); q[pick]=100; *out=q; } return true;
}
static void cancel(void *p) { (void)p; cancelled++; }
static size_t bytes(unsigned id,const uint8_t **p) { (void)id; *p=(const uint8_t *)"x"; return 1; }
static unsigned encode(const uint8_t *p,size_t n,unsigned *o,unsigned cap) {
    if(n>cap)return 0; for(size_t i=0;i<n;i++) o[i]=p[i]+16; return n;
}
int main(void) {
    visitor_controls controls={0,1,2,3,4,5,6,7,8}; visitor_driver driver={reset,step,cancel,bytes,0};
    demo_question menu[]={ {"x","x",64} }; demo_assets assets={menu,1,"","",0,0}; demo d;
    assert(visitor_demo_configure(&driver,&controls,encode,0,0)); demo_init(&d,&assets,&demo_backend);
    demo_tick(&d,4000,0,0); demo_tick(&d,12000,1,0);
    assert(d.state==DEMO_MENU); /* no replay data must not reach replay renderer */
    demo_init(&d,&assets,&demo_backend); demo_tick(&d,0,0,DEMO_ANY); uint8_t prompt[252]; memset(prompt,'x',sizeof prompt);
    assert(demo_submit(&d,prompt,sizeof prompt)); pick=99;
    for(unsigned i=0;i<255;i++) { demo_tick(&d,1+i,1+i,0); assert(d.committed==0); }
    demo_tick(&d,256,256,0); assert(d.committed==1 && !strcmp(d.answer,"x"));
    demo_tick(&d,257,257,0); assert(d.state==DEMO_RETURN && !strcmp(d.result,"Context limit") && cancelled==1);
    demo_tick(&d,258,258,DEMO_ANY); assert(demo_submit(&d,(const uint8_t*)"hi",2)); pick=1;
    for(unsigned i=0;i<5;i++) demo_tick(&d,259+i,259+i,0);
    demo_tick(&d,264,264,0); assert(d.state==DEMO_RETURN && !strcmp(d.result,"EOS") && cancelled==2);
    puts("visitor bridge EOS/context/reset PASS (mock decoder)");
}
