#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include <libdragon.h>

#include "crash_recovery.h"
#include "hardware_telemetry.h"
#include "sc64aux.h"

#define SC64_SCR 0x1FFF0000u
#define SC64_IRQ 0x1FFF0014u
#define SC64_AUX 0x1FFF0018u
#define SCR_AUX_IRQ_PENDING (1u << 23)
#define IRQ_AUX_CLEAR (1u << 28)
#define IRQ_AUX_IRQ_ENABLE (1u << 8)

static volatile uint32_t crash_depth;
extern void __debug_backtrace(FILE *out, bool skip_exception);

static void crash_poll_sc64_forever(void) __attribute__((noreturn));
static void crash_poll_sc64_forever(void)
{
    io_write(SC64_IRQ, IRQ_AUX_IRQ_ENABLE);
    for (;;) {
        if (!(io_read(SC64_SCR) & SCR_AUX_IRQ_PENDING))
            continue;
        uint32_t message = io_read(SC64_AUX);
        io_write(SC64_IRQ, IRQ_AUX_CLEAR);
        io_write(SC64_AUX, message);
        if (message == SC64_AUX_REBOOT)
            sc64aux_reboot();
    }
}

static void t64_exception_handler(exception_t *ex)
{
    ++crash_depth;
    if (crash_depth == 1u) {
        t64_hwtelemetry_crash_record(ex);
        console_clear();
        printf("TENSOR64 CPU EXCEPTION\n\n");
        if (ex && ex->info)
            printf("%s\n", ex->info);
        if (ex && ex->regs) {
            printf("code=%u  EPC=%08" PRIX32 "  cause=%08" PRIX32 "\n",
                (unsigned)ex->code, ex->regs->epc, ex->regs->cr);
            printf("BadVAddr=%08" PRIX32 "  FCR31=%08" PRIX32 "\n",
                (uint32_t)C0_BADVADDR(), (uint32_t)ex->regs->fc31);
            printf("SP=%08" PRIX32 " FP=%08" PRIX32 " RA=%08" PRIX32 "\n\n",
                (uint32_t)ex->regs->sp, (uint32_t)ex->regs->fp,
                (uint32_t)ex->regs->ra);
        }
        printf("Crash capsule saved to SRAM.\n");
        printf("SC64 serial HALT/PING/REBOOT remains active.\n\n");
        printf("Backtrace:\n");
        __debug_backtrace(stdout, true);
        console_render();
    }
    crash_poll_sc64_forever();
}

void t64_crash_recovery_install(void)
{
    register_exception_handler(t64_exception_handler);
}
