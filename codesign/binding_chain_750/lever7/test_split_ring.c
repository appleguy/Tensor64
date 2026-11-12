/* Host lease proof for 4 shared slots plus 2 independent expert slots. */
#define G3_RING_REGIONS 1
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "x5v6_ring_sched.h"

int main(void) {
    ring_sched r; ring_init(&r);
    assert(RING_SLOTS==4 && G3_EXPERT_SLOTS==2);
    assert(ring_may_issue(&r,0,20,false));
    assert(ring_may_issue(&r,3,20,false));
    assert(!ring_may_issue(&r,4,20,false));
    assert(!ring_slot_free(&r,2));
    r.prev_load=0; r.prev_valid=true; r.prev_last=false;
    ring_retire_shared(&r);
    assert(r.shared_finished[0]==-1);
    r.prev_last=true; ring_retire_shared(&r);
    assert(r.shared_finished[0]==0 && r.finished[0]==-1);
    assert(ring_may_issue(&r,4,20,false)); /* shared front reusable */
    assert(!ring_slot_free(&r,2));         /* expert rear still live */
    ring_retire_prev(&r);
    assert(r.finished[0]==0);
    assert(ring_slot_free(&r,2));          /* rear 2 only after full retire */
    assert(!ring_slot_free(&r,3));         /* expert 1 still live */
    assert(!ring_may_issue(&r,5,20,false)); /* shared 1 still live */
    r.prev_load=1; r.prev_valid=true; r.prev_last=true;
    ring_retire_shared(&r);
    assert(ring_may_issue(&r,5,20,false));
    ring_retire_prev(&r);
    assert(ring_slot_free(&r,3));
    assert(!ring_may_issue(&r,6,20,false)); /* shared slot 2 not yet retired */
    r.prev_load=2; r.prev_valid=true; r.prev_last=true;
    ring_retire_shared(&r); ring_retire_prev(&r);
    assert(ring_slot_free(&r,4));
    assert(ring_may_issue(&r,6,20,false));
    puts("split4x2 independent shared/expert lease gates: PASS");
    return 0;
}
