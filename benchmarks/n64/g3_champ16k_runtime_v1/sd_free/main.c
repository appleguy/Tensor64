/* Read-only FatFs free-space scan. Run only under sc64_session. */
#include <libdragon.h>
#include <libcart/cart.h>
#include <fatfs/ff.h>
#include "crash_recovery.h"
#include "sc64aux.h"

int main(void) {
    t64_crash_recovery_install();
    if (!debug_init_usblog()) return 1;
    wait_ms(2000);
    bool mounted = debug_init_sdfs("sd:/", -1);
    DWORD free_clusters = 0;
    FATFS *fs = NULL;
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
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
