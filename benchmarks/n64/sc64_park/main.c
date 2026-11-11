#include <libdragon.h>
#include <stdint.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("T64 IDLE", "");
    sc64aux_init(NULL);
    const t64_status_data status = { .phase = "IDLE" };
    unsigned count = 0;
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
        if (++count == 100) {
            t64_status_update(&status);
            count = 0;
        }
    }
}
