#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

enum {
    RAM_END = 0x800000, HEAP_CAP = 0x600000, STACK_FLOOR = 0x7f0000,
    PARITY_STRIDE = 0x20000, GUARD = 64, ROW_BYTES = 630, PAYLOAD = 128*ROW_BYTES,
    SLOT_BYTES = PAYLOAD+2*GUARD, HEAD_BYTES = 104*ROW_BYTES,
    PI_PAGE = 0x20000, ASSET = 0x81000,
    DONOR_BREAK = 0x2a2228, FRAME_BYTES = 640*240*2,
    KV_BYTES = 2*12*4*128*64*2, TILE_BYTES = 32*22560,
    PREP_BYTES = 2*32*828, SCORE_BYTES = 3*128*4, BAND_BYTES = 104960,
    OTHER_BYTES = DONOR_BREAK-KV_BYTES-TILE_BYTES-PREP_BYTES-SCORE_BYTES-BAND_BYTES,
};
enum workspace_role { WS_CONSTANTS, ROWS, V8_INPUTS, PI_SECOND, REPACK, ACTIVATIONS, RESULTS, REGIONS };

static unsigned round64(unsigned bytes) { return (bytes+63u)&~63u; }
static unsigned slot_start(unsigned parity) { return HEAP_CAP+parity*PARITY_STRIDE; }
static unsigned target(unsigned parity) { return slot_start(parity)+GUARD; }

static void workspace(unsigned rows, unsigned size[REGIONS])
{
    assert(rows == 32 || rows == 43);
    size[WS_CONSTANTS] = 961536;
    size[ROWS] = (rows-32)*22560;
    size[V8_INPUTS] = (rows-32)*2*828;
    size[PI_SECOND] = BAND_BYTES;
    size[REPACK] = PAYLOAD;
    size[ACTIVATIONS] = rows*(1600+1072);
    size[RESULTS] = 48*96+128*4;
    for (unsigned i = 0; i < REGIONS; ++i)
        size[i] = round64(size[i]);
}

static unsigned workspace_total(const unsigned size[REGIONS])
{
    unsigned sum = 0;
    for (unsigned i = 0; i < REGIONS; ++i)
        sum += size[i];
    return sum;
}

_Static_assert(KV_BYTES == 1572864 && TILE_BYTES == 721920 && PREP_BYTES == 52992,
               "linked V8 declarations");
_Static_assert(SLOT_BYTES == 80768 && HEAD_BYTES == 65520 &&
               HEAP_CAP+PARITY_STRIDE+SLOT_BYTES == 0x633b80 &&
               HEAP_CAP+PARITY_STRIDE+SLOT_BYTES < STACK_FLOOR, "RDRAM geometry");
_Static_assert(ASSET%PI_PAGE+HEAD_BYTES <= PI_PAGE &&
               ((ASSET|HEAD_BYTES|PAYLOAD|GUARD)&15) == 0, "PI and cache geometry");
