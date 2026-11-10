#include "edge_ring.h"
#include <assert.h>
#include <stdio.h>
#include <limits.h>
int main(void) {
    g3_edge_ring r; g3_edge a[3], b[2], e; bool irq;
    g3_edge_init(&r,a,3,b,2);
    g3_edge_append(&r.main,UINT32_MAX-2,1,0x1234,7);
    g3_edge_append(&r.irq,UINT32_MAX,2,10,0);
    g3_edge_append(&r.main,1,3,11,0);
    g3_edge_append(&r.irq,2,4,12,0);
    g3_edge_append(&r.main,2,5,13,0);
    g3_edge_append(&r.main,3,6,14,0);
    assert(r.main.lost==1 && r.irq.lost==0);
    uint32_t m=0,i=0;
    assert(g3_edge_next(&r,&m,&i,&e,&irq) && e.event==1 && e.id==0x1234 && !irq);
    assert(g3_edge_next(&r,&m,&i,&e,&irq) && e.event==2 && irq);
    assert(g3_edge_next(&r,&m,&i,&e,&irq) && e.event==3 && !irq);
    assert(g3_edge_next(&r,&m,&i,&e,&irq) && e.event==5 && !irq);
    assert(g3_edge_next(&r,&m,&i,&e,&irq) && e.event==4 && irq);
    assert(!g3_edge_next(&r,&m,&i,&e,&irq));
    r.main.lost=UINT32_MAX; g3_edge_append(&r.main,4,6,0,0); assert(r.main.lost==UINT32_MAX);
    puts("edge ring: PASS");
}
