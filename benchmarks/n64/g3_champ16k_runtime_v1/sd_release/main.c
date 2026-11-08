/* Graceful libcart shutdown of an orphaned N64 SD session.  No SD read/write.
 * Run only under sc64_session after the previous guest has stopped, then
 * establish the USB filesystem session before starting any SD-using guest. */
#include <libdragon.h>
#include <libcart/cart.h>
#include "crash_recovery.h"
#include "sc64aux.h"

int main(void) {
    t64_crash_recovery_install();
    int init = cart_init();
    int release = -1, reopen = -1;
    if (!init && cart_type == CART_SC) {
        release = cart_exit(); /* SC_SD_DEINIT through libcart, not force unlock */
        reopen = cart_init();  /* restore register access, NOT cart_card_init */
    }
    if (!debug_init_usblog()) return 1;
    wait_ms(2000);
    debugf("T64BENCH,G3_SD_RELEASE,init=%d,release=%d,reopen=%d,type=%d\n",init,release,reopen,cart_type);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
