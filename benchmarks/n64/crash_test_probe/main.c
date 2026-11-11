#include <libdragon.h>
#include <assert.h>
#include <stdio.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

#ifndef CRASH_TEST_MODE_ID
#define CRASH_TEST_MODE_ID 0
#endif

#if CRASH_TEST_MODE_ID == 3
static void crash_test_syscall_handler(exception_t *ex, uint32_t code)
{
    (void)ex;
    (void)code;
}
#endif

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("crash_test_probe", T64_BUILD_SHA);
    debug_init_usblog();
    wait_ms(1000);
    debugf("T64BENCH,CRASH_TEST_ARMED,mode=%d,assertf_wrapped=%d\n",
        CRASH_TEST_MODE_ID, t64_crash_recovery_assertf_wrapped() ? 1 : 0);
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
#elif CRASH_TEST_MODE_ID == 3
    /* Trip an assertf() inside libdragon itself (exception.o): the inspector
     * already owns syscall codes 0x1-0x2, so this overlap always fails. */
    debugf("T64BENCH,CRASH_TEST_TRIGGER,kind=assertf\n");
    fflush(stderr);
    register_syscall_handler(crash_test_syscall_handler, 0x00001, 0x00001);
#else
    /* Intentionally trigger a CPU exception (break 0) */
    asm volatile("break 0");
#endif

    while (1) { }
    return 0;
}
