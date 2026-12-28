#include "policy.h"
#include "../tinybrain/sectors.h"

#include <assert.h>
#include <stdio.h>

static struct tb_disk disk;
static unsigned native_calls, fast_calls, native_sectors, fast_sectors;
static bool fail_fast;

static int classify(uint32_t lba, void *dst, uint32_t count)
{
    /* Simulate the policy for an N64 cache-line-aligned RDRAM landing. */
    assert(!((uintptr_t)dst & 15));
    const bool eligible=use_fast(true, dst != disk.bounce, 0x80100000u, lba, count);
    if (eligible) {
        ++fast_calls;
        fast_sectors += count;
        if (fail_fast)
            return -1;
    } else {
        ++native_calls;
        native_sectors += count;
    }
    memset(dst, 0xe3, count * SECTOR_BYTES);
    return 0;
}

int main(void)
{
    static _Alignas(16) uint8_t bytes[257 * SECTOR_BYTES + 16];
    disk = (struct tb_disk){.read=classify, .base=4096, .bytes=sizeof bytes};
    assert(!tb_disk_read(&disk, 0, bytes+1, 14 * SECTOR_BYTES)); /* native bounce */
    assert(!tb_disk_read(&disk, SECTOR_BYTES, bytes, SECTOR_BYTES)); /* native 1 */
    assert(!tb_disk_read(&disk, 0, bytes, 2 * SECTOR_BYTES));
    assert(!tb_disk_read(&disk, 0, bytes, 256 * SECTOR_BYTES));
    assert(!tb_disk_read(&disk, 0, bytes, 257 * SECTOR_BYTES)); /* native >256 */
    assert(native_calls==3 && native_sectors==272);
    assert(fast_calls==2 && fast_sectors==258);
    fail_fast=true;
    assert(tb_disk_read(&disk, 0, bytes, 2 * SECTOR_BYTES)==-1);
    assert(native_calls==3 && fast_calls==3); /* callback failure propagates */
    assert(!use_fast(false,true,0x80100000u,0,2));
    assert(!use_fast(true,true,0x80100008u,0,2));
    assert(!use_fast(true,true,0xa0100000u,0,2));
    assert(!use_fast(true,true,0x807ffe00u,0,2));
    assert(use_fast(true,true,0x807ffc00u,0,2));
    assert(!use_fast(true,true,0x80100000u,UINT32_MAX,2));
    assert(use_fast(true,true,0x80100000u,UINT32_MAX-1,2));
    puts("TBAF_HOST direct_range=pass bounce14=pass one_sector=pass large=pass fail_closed=pass");
}
