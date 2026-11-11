/* Graceful libcart shutdown of an orphaned N64 SD session.  No SD read/write.
 * Run only under sc64_session after the previous guest has stopped, then
 * establish the USB filesystem session before starting any SD-using guest. */
#include <libdragon.h>
#include <libcart/cart.h>
#include "crash_recovery.h"
#include "sc64aux.h"
#include "common/t64_status.h"

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("sd_release", T64_BUILD_SHA);
    t64_status_data status = {.phase="LOAD"};
    t64_status_update(&status);
    status.phase="VERIFY"; status.reason="CART"; t64_status_update(&status);
    int init = cart_init();
    int release = -1, reopen = -1;
    if (!init && cart_type == CART_SC) {
        release = cart_exit(); /* SC_SD_DEINIT through libcart, not force unlock */
        reopen = cart_init();  /* restore register access, NOT cart_card_init */
    }
    if (!debug_init_usblog()) { status.phase="FAILED"; status.reason="USB"; t64_status_update(&status); return 1; }
    wait_ms(2000);
    debugf("T64BENCH,G3_SD_RELEASE,init=%d,release=%d,reopen=%d,type=%d\n",init,release,reopen,cart_type);
    status.phase = !init && !release && !reopen ? "DONE" : "FAILED";
    status.reason = status.phase[0] == 'D' ? "" : "CART";
    t64_status_update(&status);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
