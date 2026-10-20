#include <libdragon.h>
#include <stdint.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"

int main(void) {
    t64_crash_recovery_install();
    sc64aux_init(NULL);

    /* VI_STATUS/VI_CTRL is at KSEG1 0xA4400000; TYPE=0 disables scanout. */
    *(volatile uint32_t *)0xA4400000u = 0;

    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
