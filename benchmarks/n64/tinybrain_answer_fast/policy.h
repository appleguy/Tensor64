#ifndef TB_ANSWER_FAST_POLICY_H
#define TB_ANSWER_FAST_POLICY_H
#include <stdbool.h>
#include <stdint.h>

enum {
    CART_WORKSPACE = 0x02000000, CART = 0x10000000 + CART_WORKSPACE,
    SD_SECTOR = 512, STAGE_LIMIT = 256, STAGE_SPAN = SD_SECTOR * STAGE_LIMIT,
};
_Static_assert(CART % STAGE_SPAN == 0, "one 128 KiB PI page");

static inline bool use_fast(bool available, bool direct, uintptr_t dst,
                            uint32_t lba, uint32_t count)
{
    return available && direct && count >= 2 && count <= STAGE_LIMIT &&
        count - 1 <= UINT32_MAX - lba && !(dst & 15) && dst >= 0x80000000u &&
        dst <= 0x80800000u - count * SD_SECTOR;
}
#endif
