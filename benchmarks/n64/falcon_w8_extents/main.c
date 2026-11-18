/* Read-only Falcon bank extent map: walk the FAT chain of sd:/t64/falcon-w8.bank through
 * libdragon's FatFs and print each physical fragment as first LBA + sector count. */
#include <libdragon.h>
#include <fatfs/ff.h>
#include <stdio.h>
#include <string.h>
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sc64aux.h"

#define BANK_PATH "/t64/falcon-w8.bank"
#define SECTOR_BYTES 512u

/* libdragon's debug_close_sdfs() never sends SC64 SD_CARD_OP DEINIT; without it the host
 * cannot open the card until the next park (copy of park_release_sd_card in t64_status.c). */
static void release_sd_card(void)
{
    io_write(0x1FFF0010u, 0x00000000u);
    io_write(0x1FFF0010u, 0x5F554E4Cu);
    io_write(0x1FFF0010u, 0x4F434B5Fu);
    io_write(0x1FFF0004u, 0);
    io_write(0x1FFF0008u, 0);
    io_write(0x1FFF0000u, 'i');
    for (uint32_t n = 1000000u; (io_read(0x1FFF0000u) & (1u << 31)) && n; n--) {}
}

static int fail(t64_status_data *status, const char *what, int rc)
{
    debugf("T64BENCH,FALCON_EXTENT_ERROR,stage=%s,rc=%d\n", what, rc);
    status->phase = "FAILED"; status->reason = what; t64_status_update(status);
    return 1;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("FALCON EXTENTS", T64_BUILD_SHA);
    t64_status_data status = {.phase = "LOAD"};
    t64_status_update(&status);
    if (!debug_init_usblog()) return fail(&status, "usb", 0);
    wait_ms(2000);
    debugf("T64BENCH,FALCON_EXTENT_START,build=%s,path=%s\n", T64_BUILD_SHA, BANK_PATH);
    if (!debug_init_sdfs("sd:/", -1)) return fail(&status, "sdfs", 0);

    FIL fp;
    FATFS *fs = NULL;
    DWORD free_clst = 0;
    int rc = f_open(&fp, BANK_PATH, FA_READ);
    if (rc) { release_sd_card(); return fail(&status, "open", rc); }
    fs = fp.obj.fs;
    uint32_t csize = fs->csize, bcs = csize * SECTOR_BYTES;
    uint32_t size = (uint32_t)f_size(&fp);
    uint32_t nclst = (size + bcs - 1u) / bcs;
    uint32_t file_sectors = (size + SECTOR_BYTES - 1u) / SECTOR_BYTES;
    rc = f_getfree("", &free_clst, &fs);
    debugf("T64BENCH,FALCON_EXTENT_VOLUME,fs_type=%u,csize=%u,database=%u,n_fatent=%u,free_clusters=%u,free_rc=%d\n",
           (unsigned)fs->fs_type, (unsigned)csize, (unsigned)fs->database, (unsigned)fs->n_fatent,
           (unsigned)free_clst, rc);
    debugf("T64BENCH,FALCON_EXTENT_FILE,bytes=%u,sectors=%u,clusters=%u,exfat_nofatchain=%d\n",
           (unsigned)size, (unsigned)file_sectors, (unsigned)nclst, (int)(fp.obj.stat == 2));
    status.phase = "MAP"; t64_status_update(&status);

    uint32_t idx = 0, first_lba = 0, run = 0, covered = 0, last_clst = 0;
    for (uint32_t k = 0; k < nclst; k++) {
        /* +1 keeps fp.clust on cluster k (at an exact boundary FatFs leaves it on k-1) */
        rc = f_lseek(&fp, (FSIZE_t)k * bcs + 1u);
        if (rc || fp.clust < 2u) { f_close(&fp); release_sd_card(); return fail(&status, "lseek", rc ? rc : -1); }
        uint32_t clst = fp.clust;
        uint32_t lba = (uint32_t)(fs->database + (LBA_t)(clst - 2u) * csize);
        if (k && clst == last_clst + 1u) {
            run += csize;
        } else {
            if (k) {
                debugf("T64BENCH,FALCON_SD_EXTENT,index=%u,lba=%u,sectors=%u\n", (unsigned)idx++, (unsigned)first_lba, (unsigned)run);
                covered += run;
            }
            first_lba = lba; run = csize;
        }
        last_clst = clst;
    }
    if (run) {
        if (covered + run > file_sectors) run = file_sectors - covered;
        debugf("T64BENCH,FALCON_SD_EXTENT,index=%u,lba=%u,sectors=%u\n", (unsigned)idx++, (unsigned)first_lba, (unsigned)run);
        covered += run;
    }
    /* Extents past the file end can only be the tail of the last cluster; clamp done above. */
    f_close(&fp);
    debug_close_sdfs();
    release_sd_card();
    bool ok = covered == file_sectors && idx > 0;
    debugf("T64BENCH,FALCON_EXTENT_DONE,extents=%u,sectors=%u,file_sectors=%u,ok=%d\n",
           (unsigned)idx, (unsigned)covered, (unsigned)file_sectors, ok);
    status.phase = ok ? "DONE" : "FAILED"; status.reason = ok ? "" : "coverage"; t64_status_update(&status);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
