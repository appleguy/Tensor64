#include "v8_staged_file.h"

#include <string.h>

enum { SECTOR = 512 };
static struct v8_staged_file active;
static struct v8_staged_grant direct;
static bool bound, reading, failed;

static uint32_t sector_count(uint32_t bytes)
{
    return bytes / SECTOR + (bytes % SECTOR != 0);
}

int v8_staged_bind_direct(const struct v8_staged_file *file,
                          const struct v8_staged_grant *grant)
{
    if (bound || !file || !file->file_bytes || !file->extents ||
        !file->extent_count || !file->read_sectors || !file->scratch ||
        (uintptr_t)file->scratch % 16 || !file->max_sectors ||
        file->max_sectors > file->scratch_bytes / SECTOR ||
        file->scratch_bytes - 1 > UINTPTR_MAX - (uintptr_t)file->scratch)
        return -1;

    if (grant) {
        uintptr_t base = (uintptr_t)grant->base, scratch = (uintptr_t)file->scratch;
        if (!base || !grant->bytes || (base | grant->bytes) % 16 ||
            grant->bytes - 1 > UINTPTR_MAX - base ||
            (base <= scratch ? scratch - base < grant->bytes :
                               base - scratch < file->scratch_bytes))
            return -1;
    }

    uint32_t left = sector_count(file->file_bytes), next = 0;
    for (size_t i = 0; i < file->extent_count; ++i) {
        const struct v8_staged_extent *e = &file->extents[i];
        if (e->file_sector != next || !e->sectors || e->sectors > left ||
            e->sectors - 1 > UINT32_MAX - e->lba)
            return -1;
        left -= e->sectors;
        next += e->sectors;
    }
    if (left) return -1;

    active = *file;
    direct = grant ? *grant : (struct v8_staged_grant){0};
    bound = true;
    failed = false;
    return 0;
}

int v8_staged_bind(const struct v8_staged_file *file)
{
    return v8_staged_bind_direct(file, NULL);
}

static size_t find_extent(uint32_t sector)
{
    size_t lo = 0, hi = active.extent_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const struct v8_staged_extent *e = &active.extents[mid];
        if (e->file_sector + e->sectors <= sector) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

int v8_staged_read_at(uint32_t offset, void *dst, size_t size)
{
    if (!bound || reading || failed || offset > active.file_bytes ||
        size > active.file_bytes - offset)
        return -1;
    if (!size) return 0;
    const uintptr_t d = (uintptr_t)dst, s = (uintptr_t)active.scratch;
    if (!dst || size - 1 > UINTPTR_MAX - d ||
        (d <= s ? s - d < size : d - s < active.scratch_bytes))
        return -1;

    const uintptr_t base = (uintptr_t)direct.base;
    const bool whole_direct = base && d >= base && d - base < direct.bytes &&
        size <= direct.bytes - (d - base) && d % 16 == 0 &&
        offset % SECTOR == 0 && size % SECTOR == 0;

    reading = true;
    uint8_t *out = dst;
    size_t run = find_extent(offset / SECTOR);
    while (size) {
        const struct v8_staged_extent *e = &active.extents[run];
        uint32_t within = offset / SECTOR - e->file_sector;
        uint32_t skip = offset % SECTOR;
        uint32_t count = sector_count(skip + (uint32_t)size);
        if (count > e->sectors - within) count = e->sectors - within;
        if (count > active.max_sectors) count = active.max_sectors;
        void *landing = whole_direct ? out : active.scratch;
        if (active.read_sectors(active.context, e->lba + within, count, landing)) {
            failed = true;
            reading = false;
            return -1;
        }
        size_t copied = count * SECTOR - skip;
        if (copied > size) copied = size;
        if (whole_direct) {
            if (direct.direct_ready) direct.direct_ready(active.context, out, copied);
        } else {
            memcpy(out, (const uint8_t *)active.scratch + skip, copied);
            if (active.copied) active.copied(active.context, copied);
        }
        out += copied;
        offset += (uint32_t)copied;
        size -= copied;
        if (within + count == e->sectors) ++run;
    }
    reading = false;
    return 0;
}

int v8_staged_unbind(bool backend_quiesced)
{
    if (!bound || reading || !backend_quiesced) return -1;
    bound = false;
    return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
