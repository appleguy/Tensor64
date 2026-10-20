#include "e2e_core.h"
#include "moe_contract.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Host test of top-2 routing, slot assignment and the one-DMA-in-flight rule (no hardware). */
#define CHECK(cond) do { if(!(cond)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#cond); return 1; } } while(0)
static unsigned outstanding,waits,issues,max_outstanding;
static struct { unsigned layer,expert; void *dst; } log_issue[64];
static void issue(void *o,unsigned l,unsigned e,void *dst){(void)o;if(outstanding){fprintf(stderr,"issue with a DMA outstanding\n");exit(3);}log_issue[issues].layer=l;log_issue[issues].expert=e;log_issue[issues].dst=dst;issues++;outstanding++;if(outstanding>max_outstanding)max_outstanding=outstanding;}
static void wait_fn(void *o){(void)o;waits++;outstanding=0;}
static uint32_t clk(void *o){(void)o;static uint32_t t;return t+=3;}
static int8_t router[3*T64_MOE_EXPERTS*E_D];

static void set_row(unsigned l,unsigned e,int8_t v){for(unsigned d=0;d<E_D;d++)router[(l*T64_MOE_EXPERTS+e)*E_D+d]=v;}

int main(void){
    static t64_moe_context m; static e_state s; static float h[E_D];
    for(unsigned d=0;d<E_D;d++)h[d]=1.0f;
    memset(&m,0,sizeof m);m.experts=T64_MOE_EXPERTS;m.top_k=2;m.f_e=256;m.slot_bytes=t64_moe_bank_bytes(256);m.router=(const uint8_t*)router;
    CHECK(m.slot_bytes==208896u && t64_moe_bank_bytes(768)==626688u && t64_moe_bank_bytes(512)==417792u);
    unsigned pick[2];
    /* distinct scores: 5 > 2 > 7 */
    memset(router,0,sizeof router);set_row(0,5,3);set_row(0,2,2);set_row(0,7,1);
    t64_moe_route_topk(&m,0,h,pick);CHECK(pick[0]==5&&pick[1]==2);
    /* tie for best: lower index first, then the other */
    memset(router,0,sizeof router);set_row(0,6,4);set_row(0,3,4);set_row(0,1,1);
    t64_moe_route_topk(&m,0,h,pick);CHECK(pick[0]==3&&pick[1]==6);
    /* unique best, tie for second: lower index second */
    memset(router,0,sizeof router);set_row(0,4,4);set_row(0,7,2);set_row(0,2,2);
    t64_moe_route_topk(&m,0,h,pick);CHECK(pick[0]==4&&pick[1]==2);
    /* all equal: 0 then 1 (never expert 0 twice) */
    memset(router,0,sizeof router);t64_moe_route_topk(&m,0,h,pick);CHECK(pick[0]==0&&pick[1]==1);
    /* best is the last expert */
    memset(router,0,sizeof router);set_row(0,7,3);t64_moe_route_topk(&m,0,h,pick);CHECK(pick[0]==7&&pick[1]==0);
    /* top-1 writes only out[0] */
    m.top_k=1;pick[1]=99;set_row(0,2,4);t64_moe_route_topk(&m,0,h,pick);CHECK(pick[0]==2&&pick[1]==99);
    m.top_k=2;

    /* slot assignment: layer-end prefetch issues expert k into slots[l][k]; one DMA in flight; each issue fences the previous */
    memset(router,0,sizeof router);
    for(unsigned l=0;l<3;l++){set_row(l,(l+1)%8,4);set_row(l,(l+5)%8,2);}
    uint8_t *slots[3][2];for(unsigned l=0;l<3;l++)for(unsigned k=0;k<2;k++){slots[l][k]=malloc(m.slot_bytes);m.slots[l][k]=slots[l][k];}
    m.io=(t64_moe_io){issue,wait_fn,NULL,NULL,clk,&m};t64_moe_reset(&m);
    CHECK(m.top_k==2&&m.f_e==256&&m.slots[2][1]==slots[2][1]);
    for(unsigned d=0;d<E_D;d++)s.x[d]=1.0f;
    m.prefetch_next=true;
    for(unsigned l=0;l<3;l++){
        CHECK(t64_moe_after_layer(&m,NULL,&s,l,E_LOOPS-1));
        CHECK(issues==2*(l+1));
        CHECK(log_issue[2*l].layer==l&&log_issue[2*l+1].layer==l);
        CHECK(log_issue[2*l].expert==(l+1)%8&&log_issue[2*l+1].expert==(l+5)%8);
        CHECK(log_issue[2*l].dst==slots[l][0]&&log_issue[2*l+1].dst==slots[l][1]);
        CHECK(log_issue[2*l].dst!=log_issue[2*l+1].dst);
        CHECK(m.route_next[l][0]==(l+1)%8&&m.route_next[l][1]==(l+5)%8);
        CHECK(outstanding==1&&m.dma_pending&&m.dma_slot==1&&m.dma_layer==(int)l);
    }
    CHECK(waits==5&&max_outstanding==1&&m.max_inflight==1);
    CHECK(m.pi_fetches==6&&m.pi_bytes==6*208896u&&m.cum_fetches==6);
    /* layers 0 and 1 are fully loaded, layer 2 slot 1 is still pending until the fence */
    CHECK(m.loaded[0][0]&&m.loaded[0][1]&&m.loaded[1][0]&&m.loaded[1][1]&&m.loaded[2][0]&&!m.loaded[2][1]);
    CHECK(t64_moe_finish_pending(&m,&m.io)&&waits==6&&outstanding==0);
    CHECK(m.loaded[2][1]&&m.loaded_expert[2][1]==(2+5)%8&&m.loaded_expert[0][0]==1&&m.loaded_expert[0][1]==5);
    t64_moe_begin_token(&m);
    CHECK(m.decode_active&&m.route_cur[1][0]==2&&m.route_cur[1][1]==6&&m.current_token_fetches==6&&!m.current_from_first);
    /* a second prefetch with identical routing counts every pick as reusable */
    issues=0;m.prefetch_next=true;CHECK(t64_moe_after_layer(&m,NULL,&s,0,E_LOOPS-1));CHECK(m.reuse_saved==2);
    /* a non-final loop never routes or issues */
    unsigned before=issues;CHECK(t64_moe_after_layer(&m,NULL,&s,1,0));CHECK(issues==before);
    printf("slot_test OK issues=%u max_in_flight=%u\n",issues,m.max_inflight);
    return 0;
}
