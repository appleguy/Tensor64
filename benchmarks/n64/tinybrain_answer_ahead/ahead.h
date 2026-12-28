#ifndef TB_ANSWER_AHEAD_H
#define TB_ANSWER_AHEAD_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ahead_request {
    void *dst;
    uint32_t lba, count;
};

struct ahead_slot {
    struct ahead_request owner;
    uint64_t issue_ticks;
    bool pending;
};

static inline bool ahead_map(uint32_t base, uint32_t bytes, uint32_t offset,
                             void *dst, size_t size, struct ahead_request *request)
{
    const unsigned sector = 512;
    if (!dst || (uintptr_t)dst % 16 || offset % sector || size % sector ||
        size < 2 * sector || size > 256 * sector ||
        offset > bytes || size > bytes - offset)
        return false;
    uint32_t start = offset / sector;
    uint32_t count = size / sector;
    if (start > UINT32_MAX - base || count - 1 > UINT32_MAX - base - start)
        return false;
    *request = (struct ahead_request){dst, base + start, count};
    return true;
}

static inline bool ahead_matches(const struct ahead_slot *slot, bool direct,
                                 void *dst, uint32_t lba, uint32_t count)
{
    return slot->pending && direct && slot->owner.dst == dst &&
        slot->owner.lba == lba && slot->owner.count == count;
}
#endif
