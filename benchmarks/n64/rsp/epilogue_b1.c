#include "epilogue_b1.h"

DEFINE_RSP_UCODE(rsp_epilogue_b1);

static uint32_t epilogue_b1_id = 0;

void epilogue_b1_init(void)
{
    if (!epilogue_b1_id) {
        epilogue_b1_id = rspq_overlay_register(&rsp_epilogue_b1);
    }
}

void epilogue_b1_submit(const void *dots_rdram, const void *meta_rdram,
                        const void *gsum_rdram, void *out_rdram,
                        uint32_t rows, uint32_t groups)
{
    rspq_write(epilogue_b1_id, 0,
               (uint32_t)dots_rdram,
               (uint32_t)meta_rdram,
               (uint32_t)gsum_rdram,
               (uint32_t)out_rdram,
               rows,
               groups);
}
