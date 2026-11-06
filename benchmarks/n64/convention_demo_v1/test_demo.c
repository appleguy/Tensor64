#include "demo.h"
#include "assets.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static unsigned emitted,limit;
static bool begin(const uint8_t *s,size_t n,unsigned cap) {
    assert(n && s[0]); assert(cap==64 || cap==96); emitted=0; return true;
}
static int next(unsigned *id,char piece[DEMO_PIECE_MAX]) {
    if(emitted==limit) return 2;
    *id=100+emitted++; strcpy(piece," test"); return 1;
}
static void cancel(void) {}
static const demo_backend_api fixture={begin,next,cancel,"TEST FIXTURE - no model"};
static uint32_t crc(const uint8_t *p,size_t n) {
    uint32_t c=~0u; while(n--) { c^=*p++; for(unsigned k=0;k<8;k++) c=(c>>1)^(0xedb88320u&-(c&1)); } return ~c;
}
static size_t frame(uint8_t *p,const uint8_t *s,size_t n) {
    memcpy(p,"T64K\1\1",6); p[6]=n>>8; p[7]=n; memcpy(p+8,s,n);
    uint32_t c=crc(p,n+8); for(unsigned i=0;i<4;i++) p[n+8+i]=c>>(24-8*i); return n+12;
}
int main(void) {
    demo d; demo_init(&d,&convention_assets,&fixture);
    assert(convention_assets.menu_count==24 && convention_assets.replay_count==5);
    demo_tick(&d,0,0,0); demo_tick(&d,4000,1,0); assert(d.state==DEMO_INTRO);
    demo_tick(&d,12000,2,0); assert(d.state==DEMO_REPLAY);
    demo_tick(&d,15000,3,DEMO_ANY); assert(d.state==DEMO_MENU);
    demo_tick(&d,15010,4,DEMO_UP); assert(d.selected==23);
    for(unsigned i=0;i<24;i++) { demo_tick(&d,15020+i,5+i,DEMO_DOWN); assert(d.selected==(i+24)%24); }
    limit=2; demo_tick(&d,16000,0xfffffff0u,DEMO_A); assert(d.state==DEMO_LIVE);
    demo_tick(&d,16010,16,0); assert(d.committed==1 && d.live_ticks==32);
    demo_tick(&d,16020,26,0); demo_tick(&d,16030,36,0);
    assert(d.state==DEMO_RETURN && d.committed==2 && !strcmp(d.result,"EOS"));
    demo_tick(&d,31030,40,0); assert(d.state==DEMO_MENU);
    uint8_t p[DEMO_INPUT_MAX+12]; const uint8_t unicode[]={0xe6,0x97,0xa5,0xe6,0x9c,0xac};
    size_t n=frame(p,unicode,sizeof unicode); assert(demo_relay_frame(&d,p,n));
    assert(!memcmp(d.question,unicode,sizeof unicode));
    assert(!demo_relay_frame(&d,p,n)); /* busy */
    demo_tick(&d,32000,50,DEMO_B); demo_tick(&d,32001,51,DEMO_A);
    p[n-1]^=1; assert(!demo_relay_frame(&d,p,n)); p[n-1]^=1;
    assert(!demo_relay_frame(&d,p,n-1)); p[6]=2; p[7]=1; assert(!demo_relay_frame(&d,p,n));
    const uint8_t zero[]={0}; n=frame(p,zero,1); assert(!demo_relay_frame(&d,p,n));
    uint8_t full[DEMO_INPUT_MAX]; memset(full,'x',sizeof full);
    n=frame(p,full,sizeof full); assert(demo_relay_frame(&d,p,n));
    limit=1000;
    for(unsigned i=0;i<65;i++) demo_tick(&d,33000+i,100+i,0);
    assert(d.state==DEMO_RETURN && d.committed==64 && !strcmp(d.result,"Token cap"));
    demo_tick(&d,34000,200,DEMO_A); demo_tick(&d,124000,201,0); assert(d.state==DEMO_TITLE);
    demo_init(&d,&convention_assets,0); demo_tick(&d,0,0,DEMO_ANY);
    demo_tick(&d,1,1,DEMO_A); assert(d.state==DEMO_LIVE);
    demo_tick(&d,2,2,0); assert(d.state==DEMO_RETURN && d.committed==0 && strstr(d.result,"UNAVAILABLE"));
    demo_init(&d,&convention_assets,&fixture);
    unsigned seen=0;
    for(uint64_t ms=0;ms<=1800000;ms+=16) { demo_tick(&d,ms,(uint32_t)(ms*46875),0); seen|=1u<<d.state; }
    assert((seen&7)==7 && !d.truncated); /* HOST simulated clock, not Ares soak. */
    printf("PASS HOST: menu24, states, EOS/cap/cancel, Count wrap, relay bounds/CRC/bytes, 30-minute simulated clock; demo_bytes=%zu\n",sizeof(d));
}
