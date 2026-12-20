/* Incremental, host-testable greedy reduction over f32be logits in vocabulary order.
 * A DMA fence and cache invalidation must precede each completed band. No kernel
 * schedule, sampling policy, or CRC throughput is assumed here. */
#ifndef T64_N1_BANDS_TBL_H
#define T64_N1_BANDS_TBL_H
#include <stdint.h>
#include <stddef.h>

static uint32_t n1_crc_tab[256];
static void n1_crc_init(void){for(uint32_t i=0;i<256;i++){uint32_t c=i;for(int b=0;b<8;b++)c=(c>>1)^(0xedb88320u&(0u-(c&1u)));n1_crc_tab[i]=c;}}
typedef struct {
    uint32_t crc, best_key;
    unsigned next, token;
    int invalid;
} n1_bandt;

static inline void n1_bandt_reset(n1_bandt *s) {
    *s = (n1_bandt){.crc = UINT32_C(0xffffffff)};
}

static inline int n1_bandt_add(n1_bandt *s, unsigned first, const uint8_t *raw, size_t bytes) {
    if (s->invalid || !raw || first != s->next || first >= 2048 || bytes == 0 ||
        bytes % 4 != 0 || bytes / 4 > 2048 - first) {
        s->invalid = 1;
        return -1;
    }
    for (size_t i = 0; i < bytes; i += 4) {
        const uint8_t *b = raw + i;
        uint32_t word = ((uint32_t)b[0]<<24) | ((uint32_t)b[1]<<16) |
                        ((uint32_t)b[2]<<8) | b[3];
        if ((word & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
            s->invalid = 1;
            return -1;
        }
        /* Use a monotonic unsigned key, comparing both signs of zero equally.
         * Keep the original byte representation for the independent CRC. */
        if ((word << 1) == 0) word = 0;
        uint32_t key = word >> 31 ? ~word : word ^ UINT32_C(0x80000000);
        if (!s->next || key > s->best_key) {
            s->token = s->next;
            s->best_key = key;
        }
        ++s->next;
        for (unsigned j = 0; j < 4; ++j) s->crc = (s->crc >> 8) ^ n1_crc_tab[(s->crc ^ b[j]) & 0xff];
    }
    return 0;
}

static inline int n1_bandt_finish(const n1_bandt *s, unsigned *token, uint32_t *crc) {
    if (s->invalid || s->next != 2048 || !token || !crc) return -1;
    *token = s->token;
    *crc = ~s->crc;
    return 0;
}
#endif
