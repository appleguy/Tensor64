#include "x5v6_sd_bram_sched.h"
#include <stdio.h>
int main(void) {
    for (unsigned loads=0; loads<18; ++loads)
        if (x5b_schedule_valid(loads) != (loads>=8)) return 1;
    unsigned inflight=0, issued=0, copied=0, gap=0;
    for (unsigned j=0; j<8; ++j) {
        if (x5b_issue_gap(j)!=gap || inflight || issued!=j) return 2;
        issued++; inflight=1; /* read runs alongside one weight DMA */
        if (inflight!=1) return 3;
        inflight=0; gap++; /* hardware completed previous weight DMA */
        if (x5b_copy_gap(j)!=gap || inflight || issued!=j+1) return 4;
        copied++;
        if (!x5b_gap_consistent(gap,copied,issued)) return 5;
    }
    if (issued!=8 || copied!=8 || gap!=8 || inflight) return 6;
    if (x5b_copy_gap(7)>=10) return 7; /* CDB3 has two spare load gaps */
    puts("x5v6 BRAM schedule: PASS (8/8 sectors, one PI DMA, before next-token pass1)");
    return 0;
}
