#include <libdragon.h>
#include <assert.h>
#include <stdio.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"

#ifndef CRASH_TEST_MODE_ID
#define CRASH_TEST_MODE_ID 0
#endif

int main(void)
{
    t64_crash_recovery_install();
    debug_init_usblog();
    wait_ms(1000);
    debugf("T64BENCH,CRASH_TEST_ARMED,mode=%d\n", CRASH_TEST_MODE_ID);
    fprintf(stderr, "T64BENCH,CRASH_TEST_ARMED,mode=%d\n", CRASH_TEST_MODE_ID);
    fflush(stderr);

#if CRASH_TEST_MODE_ID == 1
    /* Initialize libdragon's standard RSPQ ucode so the probe exercises its
     * crash_handler callback and the real __rsp_crash -> abort path. */
    rspq_init();
    debugf("T64BENCH,CRASH_TEST_TRIGGER,kind=rsp\n");
    fflush(stderr);
    rsp_crashf("intentional Tensor64 RSP recovery probe");
#elif CRASH_TEST_MODE_ID == 2
    volatile int probe_value = 0;
    debugf("T64BENCH,CRASH_TEST_TRIGGER,kind=assert\n");
    fflush(stderr);
    assert(probe_value == 1);
#else
    /* Intentionally trigger a CPU exception (break 0) */
    asm volatile("break 0");
#endif

    while (1) { }
    return 0;
}
