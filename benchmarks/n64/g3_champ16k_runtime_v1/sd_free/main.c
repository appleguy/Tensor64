/* Read-only FatFs free-space scan. Run only under sc64_session. */
#include <libdragon.h>
#include <libcart/cart.h>
#include <fatfs/ff.h>
#include "crash_recovery.h"
#include "sc64aux.h"
#include "common/t64_status.h"

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("sd_free", T64_BUILD_SHA);
    t64_status_data status = {.phase="LOAD"};
    t64_status_update(&status);
    if (!debug_init_usblog()) { status.phase="FAILED"; status.reason="USB"; t64_status_update(&status); return 1; }
    wait_ms(2000);
    bool mounted = debug_init_sdfs("sd:/", -1);
    DWORD free_clusters = 0;
    FATFS *fs = NULL;
    status.phase="VERIFY"; status.reason="FREE"; t64_status_update(&status);
    FRESULT rc = mounted ? f_getfree("", &free_clusters, &fs) : FR_NOT_READY;
    if (rc == FR_OK && fs) {
        /* FSINFO can be stale. Force a complete allocation bitmap/FAT scan. */
        fs->free_clst = 0xffffffff;
        rc = f_getfree("", &free_clusters, &fs);
    }
    if (rc == FR_OK && fs) {
        debugf("T64BENCH,G3_SD_FREE,rc=%d,fs_type=%u,free_clusters=%lu,sectors_per_cluster=%u,sector_bytes=512,total_clusters=%lu\n",
               rc, fs->fs_type, (unsigned long)free_clusters, fs->csize,
               (unsigned long)(fs->n_fatent - 2));
    } else {
        debugf("T64BENCH,G3_SD_FREE,rc=%d,mounted=%d\n", rc, mounted);
    }
    /* f_getfree may mark FSINFO dirty in memory. Unmount does not sync it. */
    if (mounted) debug_close_sdfs();
    int release = cart_exit();
    int reopen = cart_init(); /* register access only; do not initialize SD */
    debugf("T64BENCH,G3_SD_FREE_DONE,release=%d,reopen=%d\n", release, reopen);
    status.phase = rc == FR_OK && !release && !reopen ? "DONE" : "FAILED";
    status.reason = rc != FR_OK ? "SCAN" : (release || reopen) ? "CART" : "";
    t64_status_update(&status);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
