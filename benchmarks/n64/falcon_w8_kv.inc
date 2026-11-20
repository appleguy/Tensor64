/* Included by falcon_decoder.c after sd_kv_idx. FP16 K/V, FP32 attention. */
static void sd_kv_store(const sd_t *s, uint32_t layer, uint32_t which,
                        uint32_t pos, const float *x)
{
    uint16_t *dst = (uint16_t *)s->kv + sd_kv_idx(layer, which, pos) * SD_KVW;
    for (uint32_t i = 0; i < SD_KVW; ++i) {
        if ((i & 63u) == 0u) sd_stage_pump(); /* CPU fp16 KV conversion */
        dst[i] = falcon_w8_f32_to_f16(x[i]);
    }
}

static void sd_attention_fn(sd_t *s, uint32_t layer, uint32_t P, uint32_t pos0)
{
    uint32_t t0 = TICKS_READ();
    float scores[T64_SMOL_MAX_CTX];
    const float scale = sd_div_rne(1.0f, sqrtf((float)SD_HD));
    for (uint32_t p = 0; p < P; ++p) {
        uint32_t n = pos0 + p + 1u;
        for (uint32_t head = 0; head < SD_QH; ++head) {
            sd_stage_pump(); /* keep the SD stream chaining through the CPU-only attention (b-5fbif.26) */
            uint32_t kvh = head / (SD_QH / SD_KVH);
            float *q = s->q + (size_t)p * SD_HID + head * SD_HD;
            float maximum = -INFINITY;
            for (uint32_t j = 0; j < n; ++j) {
                if ((j & 7u) == 0u) sd_stage_pump(); /* long-context K scan */
                const uint16_t *k = (const uint16_t *)s->kv +
                    sd_kv_idx(layer, 0, j) * SD_KVW + kvh * SD_HD;
                float dot = 0.0f;
                for (uint32_t i = 0; i < SD_HD; ++i) dot += q[i] * falcon_w8_f16_to_f32(k[i]);
                scores[j] = dot * scale;
                if (scores[j] > maximum) maximum = scores[j];
            }
            float denom = 0.0f;
            for (uint32_t j = 0; j < n; ++j) {
                scores[j] = T64_FALCON_EXPF(scores[j] - maximum);
                denom += scores[j];
            }
            float inv = sd_div_rne(1.0f, denom);
            float ctx[SD_HD] = {0};
            for (uint32_t j = 0; j < n; ++j) {
                if ((j & 7u) == 0u) sd_stage_pump(); /* long-context V reduction */
                const uint16_t *v = (const uint16_t *)s->kv +
                    sd_kv_idx(layer, 1, j) * SD_KVW + kvh * SD_HD;
                float w = scores[j] * inv;
                for (uint32_t i = 0; i < SD_HD; ++i) ctx[i] += w * falcon_w8_f16_to_f32(v[i]);
            }
            for (uint32_t i = 0; i < SD_HD; ++i) q[i] = ctx[i];
        }
    }
    s->prof.attn += TICKS_READ() - t0;
}
