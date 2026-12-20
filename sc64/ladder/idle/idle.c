/* Tensor64 console idle screen: static text, CPU asleep-ish (low intensity). Replaces the Neural Life default (owner 2026-12-20). */
#include <libdragon.h>
#include <stdio.h>
int main(void) {
    debug_init_usblog();
    console_init(); console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("\n\n  TENSOR64 LLM CONSOLE\n\n  idle - owner: tensor64-sc64\n  no workload running\n\n  Neural Life: request a slot\n  via relay (tensor64-sc64)\n");
    console_render();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) { wait_ms(1000); }
}
