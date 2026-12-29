/* CPU half of a paired low-IMEM tile choice. Only change the selector
 * between drained invocations. No strip ever accepts reordered Q6 input. */
unsigned tbqt_new, tbqt_audit;

static inline void tbqt_permute(int8_t *restrict dst, const int8_t *restrict src)
{
    for (unsigned i = 0; i < 256; i += 16) {
        for (unsigned j = 0; j < 8; ++j) {
            dst[i+j] = src[i+2*j];
            dst[i+j+8] = src[i+2*j+1];
        }
    }
}

#ifndef TB_PK_HOST_TEST
enum { TBQT_Q4 = 21, TBQT_Q6 = 22 };
extern const uint8_t qt4_start[], qt4_end[], qt6_start[], qt6_end[];
extern const uint8_t qt_ap_start[], qt_ap_end[];
/* Solver ABI. Replace the same DMEM bytes at 0xfa0 as the stock
 * 16/32-byte tables. Neither table extends into commands at 0xfc0. */
static const _Alignas(16) uint16_t qt4_k[8] = {0x0780,8192,256};
static const _Alignas(16) uint16_t qt6_k[16] = {
    0x0780,0x1800,0x0600,0x0300,0,0,0,0,
    128,2048,0xff80,512,0xfe00,8192,16384,0xff00
};
#endif
