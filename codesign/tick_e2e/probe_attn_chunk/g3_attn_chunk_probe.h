/* Sparse RSP DP_CLOCK sampling of one Key and one Value chunk per token.
 * The RSP writes four 32-bit words into each 64-byte-isolated RDRAM mailbox
 * only after the result DMA. Mailboxes are read outside the timed token.
 * No trace buffer is allocated in DMEM: KW0 is reused only after its last bank
 * is consumed, when there is no outstanding prefetch DMA.
 */
#ifndef G3_ATTN_CHUNK_PROBE_H
#define G3_ATTN_CHUNK_PROBE_H
#include <stdint.h>
#include <string.h>

#define G3_AC_TOKENS 128u
#define G3_AC_MAGIC_K 0x5436344bu
#define G3_AC_MAGIC_V 0x54363456u
#define G3_AC_CLOCK_MASK 0x00ffffffu
static unsigned g3_ac_token = G3_AC_TOKENS;
static uint32_t g3_ac_mailbox[2][16] __attribute__((aligned(64)));
static uint32_t g3_ac_results[G3_AC_TOKENS][2][4];

static inline unsigned g3_ac_layer(unsigned tok) { return tok % E_LAYERS; }
static inline unsigned g3_ac_head(unsigned tok) { return (tok / E_LAYERS) % E_NH; }
static inline unsigned g3_ac_half(unsigned tok) { return (tok / (E_LAYERS * E_NH)) % 2u; }
static inline unsigned g3_ac_chunk(unsigned tok, unsigned kind) {
    return (tok + kind * 3u) % (kind ? 8u : 16u);
}
static inline uint32_t g3_ac_arg(unsigned kind, unsigned layer, unsigned head, unsigned half) {
    unsigned tok = g3_ac_token;
    if (tok >= G3_AC_TOKENS || kind > 1u ||
        layer != g3_ac_layer(tok) || head != g3_ac_head(tok) ||
        half != g3_ac_half(tok)) return 128u;
    return ((g3_ac_chunk(tok, kind) + 1u) << 24) | w7_phys24(g3_ac_mailbox[kind]);
}
static inline void g3_ac_begin(unsigned pos) {
    g3_ac_token = pos >= 127u ? pos - 127u : G3_AC_TOKENS;
    if (g3_ac_token < G3_AC_TOKENS) {
        memset(g3_ac_mailbox, 0, sizeof(g3_ac_mailbox));
        kernel_cache_wbi(g3_ac_mailbox, sizeof(g3_ac_mailbox));
    }
}
static inline void g3_ac_end(unsigned pos) {
    if (pos < 127u) return;
    unsigned tok = pos - 127u;
    kernel_cache_inv(g3_ac_mailbox, sizeof(g3_ac_mailbox));
    for (unsigned kind = 0; kind < 2; ++kind)
        memcpy(g3_ac_results[tok][kind], g3_ac_mailbox[kind], 4 * sizeof(uint32_t));
}
static void g3_ac_dump(void) {
    for (unsigned tok = 0; tok < G3_AC_TOKENS; ++tok) {
        for (unsigned kind = 0; kind < 2; ++kind) {
            const uint32_t *r = g3_ac_results[tok][kind];
            unsigned chunk = g3_ac_chunk(tok, kind);
            unsigned expect = kind ? G3_AC_MAGIC_V : G3_AC_MAGIC_K;
            unsigned target = ((chunk + 1u) << 24) | w7_phys24(g3_ac_mailbox[kind]);
            if (r[0] != expect || r[1] != target) {
                debugf("T64ATTN,ERROR,tok=%u,kind=%c,reason=mailbox_or_arg,magic=%08x,arg=%08x,expected=%08x\n",
                       tok, kind ? 'V' : 'K', (unsigned)r[0], (unsigned)r[1], target);
                continue;
            }
            unsigned begin = r[2] & G3_AC_CLOCK_MASK, end = r[3] & G3_AC_CLOCK_MASK;
            unsigned delta = (end - begin) & G3_AC_CLOCK_MASK;
            debugf("T64ATTN,SAMPLE,tok=%u,kind=%c,layer=%u,head=%u,half=%u,chunk=%u,begin=%u,end=%u,delta=%u,clock=dp24\n",
                   tok, kind ? 'V' : 'K', g3_ac_layer(tok), g3_ac_head(tok),
                   g3_ac_half(tok), chunk, begin, end, delta);
        }
    }
}
#endif
