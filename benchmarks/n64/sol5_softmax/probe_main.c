#include <libdragon.h>
#include "sol5_softmax_rsp.h"
#include "../sc64aux.h"
int main(void){
    debug_init_usblog();sc64aux_init(NULL);
    if(sol5_softmax_rsp_init()==SOL5_STATUS_OK)sol5_softmax_rsp_close();
    debugf("SOL5,BUILD_ONLY_LINK_PROBE,NOT_A_MEASUREMENT\n");
    for(;;){sc64aux_poll();wait_ms(10);}
}
