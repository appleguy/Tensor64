#include <libdragon.h>

#include "../sc64aux.h"
#include "sol5_rope_rsp.h"

int main(void) {
    debug_init_usblog();
    sc64aux_init(NULL);
    rspq_init();
    sol5_rope_rsp_init();
    printf("T64_SOL5_ROPE_LINK_PROBE,algorithm_run=0,aux_ready=%d\n",
           sc64aux_ready());
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
