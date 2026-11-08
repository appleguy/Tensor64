/* Read-only metadata and sector checksum for the explicitly uploaded bank. */
#include <libdragon.h>
#include <libcart/cart.h>
#include <fatfs/ff.h>
#include "sha256.h"
#include "crash_recovery.h"
#include "sc64aux.h"

#ifndef BANK_PATH
#define BANK_PATH "/tensor64/g3-sol11-synthetic-v2-f5e41166.bin"
#endif
#ifndef BANK_BYTES
#define BANK_BYTES 134227968u
#endif
_Static_assert(BANK_BYTES > 0 && BANK_BYTES % 512u == 0, "bank must contain whole sectors");
#define BANK_SECTORS (BANK_BYTES / 512u)
uint32_t extent_lba[32], extent_sectors[32], extent_count;
static uint8_t buf[8192] __attribute__((aligned(16)));

int main(void) {
    t64_crash_recovery_install();
    if (!debug_init_usblog()) return 1;
    wait_ms(2000);
    bool mounted = debug_init_sdfs("sd:/", -1);
    FIL file;
    FRESULT rc = mounted ? f_open(&file, BANK_PATH, FA_READ) : FR_NOT_READY;
    uint32_t base = 0;
    bool valid = false;
    if (rc == FR_OK) {
        FATFS *fs = file.obj.fs;
        uint64_t start = (uint64_t)fs->database + (uint64_t)(file.obj.sclust - 2) * fs->csize;
        uint64_t end = start + BANK_SECTORS - 1;
        valid = fs->fs_type == FS_EXFAT && ((file.obj.stat & 3) == 2 || (file.obj.stat & 3) == 0) &&
                file.obj.sclust >= 2 && file.obj.sclust < fs->n_fatent &&
                file.obj.objsize == BANK_BYTES && end <= 0xffffffffu &&
                (uint64_t)file.obj.sclust - 2 + (BANK_SECTORS + fs->csize - 1) / fs->csize <= fs->n_fatent - 2;
        uint32_t clusters = valid ? (BANK_SECTORS + fs->csize - 1) / fs->csize : 0;
        uint32_t checked = 0, extents = 0;
        /* Persist compact physical runs for the readback below. */
        extern uint32_t extent_lba[32], extent_sectors[32], extent_count;
        if (valid) {
            for (uint32_t i = 0; i < clusters; i++) {
                FSIZE_t pos = (FSIZE_t)i * fs->csize * 512u + 1;
                if (f_lseek(&file, pos) != FR_OK || file.clust < 2 || file.clust >= fs->n_fatent) { valid = false; break; }
                uint64_t lba64 = (uint64_t)fs->database + (uint64_t)(file.clust - 2) * fs->csize;
                if (lba64 > 0xffffffffu || lba64 + fs->csize - 1 > 0xffffffffu) { valid = false; break; }
                uint32_t lba = (uint32_t)lba64;
                uint32_t remaining = BANK_SECTORS - i * fs->csize;
                uint32_t n = remaining < fs->csize ? remaining : fs->csize;
                if (extents && extent_lba[extents-1] + extent_sectors[extents-1] == lba) extent_sectors[extents-1] += n;
                else if (extents == 32) { valid = false; break; }
                else { extent_lba[extents] = lba; extent_sectors[extents++] = n; }
                checked++;
            }
        }
        extent_count = valid ? extents : 0;
        if (valid) base = extent_lba[0];
        debugf("T64BENCH,G3_SD_FILE_CHAIN,clusters=%lu,checked=%lu,extents=%lu,valid=%d\n", (unsigned long)clusters, (unsigned long)checked, (unsigned long)extents, valid);
        for (uint32_t i=0; i<extent_count; i++) debugf("T64BENCH,G3_SD_EXTENT,index=%lu,lba=%lu,sectors=%lu\n",(unsigned long)i,(unsigned long)extent_lba[i],(unsigned long)extent_sectors[i]);
        debugf("T64BENCH,G3_SD_FILE,fs_type=%u,chain_status=%u,start_cluster=%lu,sectors_per_cluster=%u,base_lba=%lu,sectors=%u,valid=%d\n",
               fs->fs_type,file.obj.stat,(unsigned long)file.obj.sclust,fs->csize,(unsigned long)base,BANK_SECTORS,valid);
        f_close(&file);
    } else debugf("T64BENCH,G3_SD_FILE,open_rc=%d,mounted=%d\n",rc,mounted);
    if (mounted) debug_close_sdfs();
    if (valid) {
        nc_sha256_ctx sha; uint8_t digest[32]; char hex[65];
        nc_sha256_init(&sha);
        int err = 0;
        for (uint32_t e=0; e<extent_count && !err; e++) {
            for (uint32_t off=0; off<extent_sectors[e];) {
                uint32_t count = extent_sectors[e] - off < 16 ? extent_sectors[e] - off : 16;
                if ((err=cart_card_rd_dram(buf, extent_lba[e]+off, count))) break;
                nc_sha256_update(&sha,buf,count*512u);
                off += count;
            }
        }
        if (!err) { nc_sha256_final(&sha,digest); nc_sha256_hex(digest,hex); debugf("T64BENCH,G3_SD_FILE_SHA256,%s\n",hex); }
        else debugf("T64BENCH,G3_SD_FILE_READ_ERROR,%d\n",err);
    }
    int release=cart_exit(), reopen=cart_init();
    debugf("T64BENCH,G3_SD_FILE_DONE,release=%d,reopen=%d\n",release,reopen);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
