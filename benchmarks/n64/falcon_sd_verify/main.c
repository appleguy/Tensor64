/* Read-only Falcon raw-bank extent and SHA-256 precheck. */
#include <libdragon.h>
#include <libcart/cart.h>
#include <stdio.h>
#include <string.h>
#include "sha256.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sc64aux.h"

#ifndef BANK_LBA
#error BANK_LBA is required
#endif
#ifndef BANK_BYTES
#error BANK_BYTES is required
#endif
#ifndef BANK_SHA256
#error BANK_SHA256 is required
#endif
#define SECTOR_BYTES 512u
#define BANK_SECTORS ((BANK_BYTES + SECTOR_BYTES - 1u) / SECTOR_BYTES)
#define READ_SECTORS 16u
_Static_assert((BANK_BYTES % SECTOR_BYTES) == 0u, "verify hashes the whole padded bank");
_Static_assert((BANK_BYTES) > 0 && (uint64_t)(BANK_BYTES) <= UINT32_MAX, "bank bytes must fit uint32");
_Static_assert((BANK_LBA) > 0 && (uint64_t)(BANK_LBA) + (uint64_t)(BANK_BYTES) / SECTOR_BYTES <= UINT32_MAX,
               "bank sector traversal must fit uint32");
static uint8_t buf[SECTOR_BYTES * READ_SECTORS] __attribute__((aligned(16)));

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("FALCON SD", T64_BUILD_SHA);
    t64_status_data status = {.phase="LOAD"};
    t64_status_update(&status);
    if (!debug_init_usblog()) {
        status.phase = "FAILED"; status.reason = "USB"; t64_status_update(&status); return 1;
    }
    debugf("T64BENCH,FALCON_SD_VERIFY_START,build=%s,lba=%u,bytes=%u\n",
           T64_BUILD_SHA, (unsigned)BANK_LBA, (unsigned)BANK_BYTES);
    wait_ms(2000);
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    pi[5]=0x40u; pi[6]=0x12u; pi[7]=7u; pi[8]=3u;
    debugf("T64BENCH,FALCON_SD_VERIFY_STAGE,stage=card_init\n");
    int rc = cart_card_init();
    if (rc != 0 || cart_card_rd_dram(buf, 0u, 1u) != 0) {
        debugf("T64BENCH,FALCON_SD_VERIFY_ERROR,stage=init,rc=%d\n", rc);
        status.phase="FAILED"; status.reason="SD init"; t64_status_update(&status); return 1;
    }
    data_cache_hit_invalidate(buf, SECTOR_BYTES);
    pi[5]=5u; pi[6]=5u; pi[7]=15u; pi[8]=1u;
    disable_interrupts();
    uint32_t t0=TICKS_READ();
    while (pi[4] & 3u) {
        if ((uint32_t)(TICKS_READ()-t0) > (uint32_t)TICKS_PER_SECOND/2u) {
            enable_interrupts();
            debugf("T64BENCH,FALCON_SD_VERIFY_ERROR,stage=pi_busy\n");
            status.phase="FAILED"; status.reason="PI busy"; t64_status_update(&status); return 1;
        }
    }
    pi[5]=5u; pi[6]=4u; pi[7]=15u; pi[8]=0u;
    bool fast=pi[5]==5u && pi[6]==4u && pi[7]==15u && pi[8]==0u;
    enable_interrupts();
    if (!fast) {
        debugf("T64BENCH,FALCON_SD_VERIFY_ERROR,stage=fast_timing\n");
        status.phase="FAILED"; status.reason="PI timing"; t64_status_update(&status); return 1;
    }
    debugf("T64BENCH,FALCON_SD_EXTENT,index=0,lba=%u,sectors=%u\n", (unsigned)BANK_LBA, (unsigned)BANK_SECTORS);
    status.phase="VERIFY"; status.reason="SD bank SHA"; t64_status_update(&status);
    nc_sha256_ctx sha; uint8_t digest[32]; char hex[65];
    nc_sha256_init(&sha);
    uint32_t remaining=BANK_BYTES, lba=BANK_LBA, done=0;
    while (remaining) {
        uint32_t nsec=(remaining + SECTOR_BYTES - 1u)/SECTOR_BYTES;
        if (nsec > READ_SECTORS) nsec=READ_SECTORS;
        rc=cart_card_rd_dram(buf,lba,nsec);
        if (rc != 0) {
            debugf("T64BENCH,FALCON_SD_VERIFY_ERROR,stage=read,rc=%d,lba=%u\n",rc,(unsigned)lba);
            status.phase="FAILED"; status.reason="SD read"; t64_status_update(&status); return 1;
        }
        data_cache_hit_invalidate(buf,nsec*SECTOR_BYTES);
        uint32_t n=remaining < nsec*SECTOR_BYTES ? remaining : nsec*SECTOR_BYTES;
        nc_sha256_update(&sha,buf,n);
        remaining-=n; lba+=nsec; done+=nsec;
        status.token=done; status.tokens=BANK_SECTORS;
        if ((done & 4095u)==0u || done==BANK_SECTORS) t64_status_update(&status);
    }
    nc_sha256_final(&sha,digest); nc_sha256_hex(digest,hex);
    debugf("T64BENCH,FALCON_SD_SHA256,%s\n",hex);
    int release=cart_exit(), reopen=cart_init();
    bool ok=!strcmp(hex,BANK_SHA256) && release==0 && reopen==0;
    debugf("T64BENCH,FALCON_SD_DONE,sha_match=%d,release=%d,reopen=%d\n",!strcmp(hex,BANK_SHA256),release,reopen);
    status.phase=ok ? "DONE" : "FAILED"; status.reason=ok ? "" : "SHA/card";
    status.verification=ok ? "bank SHA256 match" : "mismatch"; t64_status_update(&status);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
