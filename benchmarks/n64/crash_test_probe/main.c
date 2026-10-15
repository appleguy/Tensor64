#include <libdragon.h>
#include <stdio.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"

int main(void)
{
    t64_crash_recovery_install();
    debug_init_usblog();
    wait_ms(1000);
    debugf("T64BENCH,CRASH_TEST_ARMED\n");
    fprintf(stderr, "T64BENCH,CRASH_TEST_ARMED\n");
    fflush(stderr);

    /* Intentionally trigger a CPU exception (break 0) */
    asm volatile("break 0");

    while (1) { }
    return 0;
}
