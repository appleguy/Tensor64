#include <stddef.h>
static _Alignas(8192) struct {
    uint8_t low[0x940];
    float lookup[256];
    uint8_t middle[0x1a00 - 0xd40];
    float out[ROWS];
    uint8_t high[0x1d00 - 0x1b00];
    float x[COLS];
    uint8_t guard[64];
} vmap;
_Static_assert(offsetof(__typeof__(vmap),lookup) == 0x940 &&
               offsetof(__typeof__(vmap),out) == 0x1a00 &&
               offsetof(__typeof__(vmap),x) == 0x1d00, "V6VB D-cache colors");
#define byte_float vmap.lookup
