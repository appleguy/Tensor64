#include <libdragon.h>

#include "sol5_swiglu_rsp.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sol5_swiglu", "");
    debug_init_usblog();
    sc64aux_init(NULL);
    sol5_swiglu_rsp_init();
    debugf("SOL5,SWIGLU_BUILD_ONLY_LINK_PROBE,NOT_A_MEASUREMENT\n");
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
