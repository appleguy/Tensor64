#include <libdragon.h>
#include <stdint.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

/* Fixed-width fields patched in a temporary upload image by sc64_lock.py. */
static volatile struct {
    char magic[8];
    char time[16];
    char rom[16];
    char sha[9];
    char result[9];
} park_header = { "T64PARK1", "--", "--", "--", "UNKNOWN" };

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("T64 IDLE", "");
    sc64aux_init(NULL);
    t64_status_idle((const char *)park_header.time, (const char *)park_header.rom,
                    (const char *)park_header.sha, (const char *)park_header.result);
    unsigned count = 0;
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
        if (++count == 100) {
            t64_status_idle((const char *)park_header.time, (const char *)park_header.rom,
                            (const char *)park_header.sha, (const char *)park_header.result);
            count = 0;
        }
    }
}
