/* Live RSP oracle for the tile tails and signed V ACC48 extraction. */
#include <libdragon.h>
#include <stdint.h>
#include <string.h>

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);

enum { CTX = 256, DIM = 64, GUARD = 0x6a09 };

static int32_t unpack(const uint16_t *raw, unsigned index)
{
    unsigned lane = ((index & ~7u) * 2u) + (index & 7u);
    return (int32_t)(((uint32_t)raw[lane + 8] << 16) | raw[lane]);
}

static void submit(uint32_t overlay, unsigned cmd, const void *bank, const void *coeff,
                   uint16_t *raw, unsigned span)
{
    rspq_write(overlay, cmd, PhysicalAddr(bank), PhysicalAddr(coeff), PhysicalAddr(raw), span);
    rspq_wait();
}

static void fail(unsigned pat, unsigned span, unsigned key, unsigned index)
{
    debugf("ERROR,C2K_ATTN_PARITY,pattern=%u,span=%u,key=%u,index=%u\n", pat, span, key, index);
    for (;;) {}
}

int main(void)
{
    debug_init_emulog();
    debugf("T64BENCH,C2K_ATTN_PARITY_BUILD,%s\n", T64_ROM_BUILD_ID);
    rspq_init();
    const uint32_t stock = rspq_overlay_register(&rsp_attention_kv);
    const uint32_t dual = rspq_overlay_register(&rsp_scaled_i4);
    int8_t *k = malloc_uncached(CTX * DIM), *v = malloc_uncached(CTX * DIM);
    int16_t *q = malloc_uncached(DIM * 2), *w = malloc_uncached(CTX * 2);
    uint16_t *a = malloc_uncached(CTX * 4 + 16), *b = malloc_uncached(CTX * 4 + 16);
    if (!k || !v || !q || !w || !a || !b)
        fail(0, 0, 0, 0);
    const unsigned spans[] = {1, 7, 8, 9, 15, 16, 17, 127, 128, 129, 255, 256};
    unsigned tested = 0;
    for (unsigned pat = 0; pat < 3; ++pat) {
        for (unsigned s = 0; s < sizeof(spans) / sizeof(spans[0]); ++s) {
            unsigned n = spans[s];
            memset(k, 0, CTX * DIM);
            memset(v, 0, CTX * DIM);
            memset(w, 0, CTX * 2);
            for (unsigned t = 0; t < n; ++t) {
                w[t] = pat < 2 ? 32767 : (t * 5531 + 23) & 32767;
                for (unsigned d = 0; d < DIM; ++d) {
                    k[(t / 8) * DIM * 8 + 8 * d + t % 8] = pat == 0 ? -128 : pat == 1 ? 127 :
                        (int)((t * 31 + d * 57) & 255) - 128;
                    v[t * DIM + d] = pat == 0 ? -128 : pat == 1 ? 127 :
                        (int)((t * 43 + d * 17) & 255) - 128;
                }
            }
            for (unsigned d = 0; d < DIM; ++d)
                q[d] = pat < 2 ? 8191 : (int)((d * 3451 + 47) % 16383) - 8191;
            for (unsigned i = 0; i < CTX * 2 + 8; ++i)
                a[i] = b[i] = GUARD;
            submit(stock, 0, k, q, a, CTX);
            submit(dual, 1, k, q, b, n);
            const unsigned rounded = (n + 7) & ~7u;
            for (unsigned t = 0; t < CTX; ++t) {
                int32_t ref = 0;
                for (unsigned d = 0; d < DIM; ++d)
                    ref += q[d] * k[(t / 8) * DIM * 8 + 8 * d + t % 8];
                if (unpack(a, t) != ref || (t < rounded && unpack(b, t) != ref))
                    fail(pat, n, 1, t);
            }
            for (unsigned i = 2 * rounded; i < CTX * 2 + 8; ++i)
                if (b[i] != GUARD)
                    fail(pat, n, 1, i);
            for (unsigned i = 0; i < CTX * 2 + 8; ++i)
                a[i] = b[i] = GUARD;
            submit(stock, 1, v, w, a, CTX);
            submit(dual, 2, v, w, b, n);
            for (unsigned d = 0; d < DIM; ++d) {
                int32_t ref = 0;
                for (unsigned t = 0; t < n; ++t)
                    ref += w[t] * v[t * DIM + d];
                if (unpack(a, d) != ref || unpack(b, d) != ref)
                    fail(pat, n, 0, d);
            }
            for (unsigned i = DIM * 2; i < CTX * 2 + 8; ++i)
                if (a[i] != GUARD || b[i] != GUARD)
                    fail(pat, n, 0, i);
            ++tested;
        }
    }
    debugf("T64BENCH,C2K_ATTN_PARITY,passed=%u\n", tested);
    debugf("STATUS,heldout_x5_v6,passed\n");
    for (;;) {}
}
