#include "v8_staged_file.h"

#include <string.h>

enum { SECTOR = 512 };
static struct v8_staged_file native, packed;
static struct v8_staged_grant direct;
static bool bound, reading, failed;

static uint32_t sector_count(uint32_t bytes)
{
    return bytes / SECTOR + (bytes % SECTOR != 0);
}

static bool valid_file(const struct v8_staged_file *file)
{
    if (!file || !file->file_bytes || !file->extents ||
        !file->extent_count || !file->read_sectors || !file->scratch ||
        (uintptr_t)file->scratch % 16 || !file->max_sectors ||
        file->max_sectors > file->scratch_bytes / SECTOR ||
        file->scratch_bytes - 1 > UINTPTR_MAX - (uintptr_t)file->scratch)
        return false;

    uint32_t left = sector_count(file->file_bytes), next = 0;
    for (size_t i = 0; i < file->extent_count; ++i) {
        const struct v8_staged_extent *e = &file->extents[i];
        if (e->file_sector != next || !e->sectors || e->sectors > left ||
            e->sectors - 1 > UINT32_MAX - e->lba)
            return false;
        left -= e->sectors;
        next += e->sectors;
    }
    return left == 0;
}

static void bind_files(const struct v8_staged_file *file,
                       const struct v8_staged_file *second,
                       const struct v8_staged_grant *grant)
{
    native = *file;
    packed = second ? *second : (struct v8_staged_file){0};
    direct = grant ? *grant : (struct v8_staged_grant){0};
    bound = true;
    failed = false;
}

static bool valid_grant(const struct v8_staged_file *file,
                        const struct v8_staged_grant *grant)
{
    uintptr_t base = (uintptr_t)grant->base, scratch = (uintptr_t)file->scratch;
    return base && grant->bytes && (base | grant->bytes) % 16 == 0 &&
           grant->bytes - 1 <= UINTPTR_MAX - base &&
           (base <= scratch ? scratch - base >= grant->bytes :
                              base - scratch >= file->scratch_bytes);
}

int v8_staged_bind_direct(const struct v8_staged_file *file,
                          const struct v8_staged_grant *grant)
{
    if (bound || !valid_file(file) || (grant && !valid_grant(file, grant))) return -1;
    bind_files(file, NULL, grant);
    return 0;
}

int v8_staged_bind(const struct v8_staged_file *file)
{
    return v8_staged_bind_direct(file, NULL);
}

static int bind_pair(const struct v8_staged_file *file,
                     const struct v8_staged_file *second,
                     const struct v8_staged_grant *grant)
{
    if (bound || !valid_file(file) || !valid_file(second) || file == second ||
        file->scratch != second->scratch || file->scratch_bytes != second->scratch_bytes ||
        file->context != second->context || file->read_sectors != second->read_sectors ||
        (grant && !valid_grant(second, grant)))
        return -1;
    bind_files(file, second, grant);
    return 0;
}

int v8_staged_bind_pair(const struct v8_staged_file *file,
                        const struct v8_staged_file *second)
{
    return bind_pair(file, second, NULL);
}

int v8_staged_bind_pair_direct(const struct v8_staged_file *file,
                               const struct v8_staged_file *second,
                               const struct v8_staged_grant *grant)
{
    return grant ? bind_pair(file, second, grant) : -1;
}

static size_t find_extent(const struct v8_staged_file *file, uint32_t sector)
{
    size_t lo = 0, hi = file->extent_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const struct v8_staged_extent *e = &file->extents[mid];
        if (e->file_sector + e->sectors <= sector) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static int read_file(const struct v8_staged_file *file,
                     uint32_t offset, void *dst, size_t size,
                     const struct v8_staged_grant *grant)
{
    if (!bound || reading || failed || !file->file_bytes ||
        offset > file->file_bytes || size > file->file_bytes - offset)
        return -1;
    if (!size) return 0;
    const uintptr_t d = (uintptr_t)dst, s = (uintptr_t)file->scratch;
    if (!dst || size - 1 > UINTPTR_MAX - d ||
        (d <= s ? s - d < size : d - s < file->scratch_bytes))
        return -1;

    const uintptr_t base = grant ? (uintptr_t)grant->base : 0;
    const bool whole_direct = base && d >= base && d - base < grant->bytes &&
        size <= grant->bytes - (d - base) && d % 16 == 0 &&
        offset % SECTOR == 0 && size % SECTOR == 0;

    reading = true;
    uint8_t *out = dst;
    size_t run = find_extent(file, offset / SECTOR);
    while (size) {
        const struct v8_staged_extent *e = &file->extents[run];
        uint32_t within = offset / SECTOR - e->file_sector;
        uint32_t skip = offset % SECTOR;
        uint32_t count = sector_count(skip + (uint32_t)size);
        if (count > e->sectors - within) count = e->sectors - within;
        if (count > file->max_sectors) count = file->max_sectors;
        void *landing = whole_direct ? out : file->scratch;
        if (file->read_sectors(file->context, e->lba + within, count, landing)) {
            failed = true;
            reading = false;
            return -1;
        }
        size_t copied = count * SECTOR - skip;
        if (copied > size) copied = size;
        if (whole_direct) {
            if (grant->direct_ready) grant->direct_ready(file->context, out, copied);
        } else {
            memcpy(out, (const uint8_t *)file->scratch + skip, copied);
            if (file->copied) file->copied(file->context, copied);
        }
        out += copied;
        offset += (uint32_t)copied;
        size -= copied;
        if (within + count == e->sectors) ++run;
    }
    reading = false;
    return 0;
}

int v8_staged_read_at(uint32_t offset, void *dst, size_t size)
{
    return read_file(&native, offset, dst, size, packed.file_bytes ? NULL : &direct);
}

int v8_staged_read_packed_at(uint32_t offset, void *dst, size_t size)
{
    return read_file(&packed, offset, dst, size, &direct);
}

int v8_staged_read_native_view(uint32_t offset, size_t size,
                               const struct v8_staged_grant *grant,
                               const void **view)
{
    if (!bound || reading || failed || !grant || !view || !size ||
        offset > native.file_bytes || size > native.file_bytes - offset ||
        !valid_grant(&native, grant))
        return -1;

    const struct v8_staged_grant landing = *grant;
    const uint32_t skip = offset % SECTOR;
    const uint32_t start = offset - skip;
    const uint32_t sectors = sector_count(skip + (uint32_t)size);
    if (sectors > (native.file_bytes - start) / SECTOR ||
        sectors > landing.bytes / SECTOR)
        return -1;

    if (read_file(&native, start, landing.base, sectors * SECTOR, &landing))
        return -1;
    *view = (const uint8_t *)landing.base + skip;
    return 0;
}

int v8_staged_unbind(bool backend_quiesced)
{
    if (!bound || reading || !backend_quiesced) return -1;
    bound = false;
    return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
