#include <libdragon.h>
#include "sol5_normq_rsp.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"
int main(void){
    t64_crash_recovery_install();
    t64_status_init("sol5_vector_ops", T64_BUILD_SHA);
    debug_init_usblog();sc64aux_init(NULL);rspq_init();sol5_normq_rsp_init();rspq_wait();
    debugf("SOL5,BUILD_ONLY_LINK_PROBE,NOT_A_MEASUREMENT\n");
    for(;;){sc64aux_poll();wait_ms(10);}
}
