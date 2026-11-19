#include <libdragon.h>
#include <stdbool.h>

#include "gemv_w8.h"

DEFINE_RSP_UCODE(rsp_gemv_w8);

static uint32_t gemv_w8_id;
static bool gemv_w8_registered;

void gemv_w8_init(void)
{
    if (!gemv_w8_registered) {
        gemv_w8_id = rspq_overlay_register(&rsp_gemv_w8);
        gemv_w8_registered = true;
    }
}

void gemv_w8_submit(const uint8_t *weights, const int16_t *act, int32_t *out, uint32_t rows)
{
    rspq_write(gemv_w8_id, 0,
        PhysicalAddr(weights) & 0xFFFFFF,
        PhysicalAddr(act) & 0xFFFFFF,
        PhysicalAddr(out) & 0xFFFFFF,
        rows);
}
