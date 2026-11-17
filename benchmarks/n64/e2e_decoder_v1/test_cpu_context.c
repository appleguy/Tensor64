/* Host-only differential checks for both compile-time CPU attention capacities. */
#include "e2e_core.c"
#include <assert.h>
#include <stdlib.h>

/* Model the address partition required to invoke the fixed 128-position RSP
 * commands twice. This is a scalar host oracle, not an RSP execution test. */
static void check_split_128(e_state *s) {
    for (unsigned bank = 0; bank < E_NKV; bank++)
        for (unsigned t = 0; t < E_CTX; t++)
            for (unsigned d = 0; d < E_HD; d++) {
                s->kc[0][bank][((t >> 3) * E_HD + d) * 8 + (t & 7)] =
                    (int8_t)((int)((t * 3 + d * 5 + bank) % 256) - 128);
                s->vc[0][bank][t * E_HD + d] =
                    (int8_t)((int)((t * 7 + d * 11 + bank) % 256) - 128);
            }
    for (unsigned h = 0; h < E_NH; h++) {
        for (unsigned d = 0; d < E_HD; d++)
            s->qcodes[h * E_HD + d] = (int16_t)((d & 1) ? -8191 : 8191);
        for (unsigned t = 0; t < E_CTX; t++)
            s->wcodes[h * E_CTX + t] = (int16_t)((t & 1) ? 32767 : 0);
    }
    assert(cpu_key(s, 0, s->qcodes, s->kdots));
    assert(cpu_val(s, 0, s->wcodes, s->vdots));
    for (unsigned h = 0; h < E_NH; h++) {
        for (unsigned part = 0; part < E_CTX / 128; part++) {
            const int8_t *k = s->kc[0][h / (E_NH / E_NKV)] + part * 128 * E_HD;
            for (unsigned t = 0; t < 128; t++) {
                int64_t sum = 0;
                for (unsigned d = 0; d < E_HD; d++)
                    sum += (int64_t)k[((t >> 3) * E_HD + d) * 8 + (t & 7)] * s->qcodes[h * E_HD + d];
                assert(sum == s->kdots[h * E_CTX + part * 128 + t]);
            }
        }
        for (unsigned d = 0; d < E_HD; d++) {
            int64_t combined = 0;
            for (unsigned part = 0; part < E_CTX / 128; part++) {
                const int8_t *v = s->vc[0][h / (E_NH / E_NKV)] + part * 128 * E_HD;
                const int16_t *w = s->wcodes + h * E_CTX + part * 128;
                int64_t partial = 0;
                for (unsigned t = 0; t < 128; t++) partial += (int64_t)v[t * E_HD + d] * w[t];
                assert(partial >= INT32_MIN && partial <= INT32_MAX);
                combined += partial;
            }
            assert(combined == s->vdots[h * E_HD + d]);
        }
    }
}

int main(void) {
    uint8_t gemv_codes[256], gemv_scales[16];
    int16_t gemv_act[64];
    int32_t gemv_out[8];
    memset(gemv_codes, 0x99, sizeof gemv_codes);
    for (unsigned i = 0; i < sizeof gemv_scales; i += 2) {
        gemv_scales[i] = 0x40;
        gemv_scales[i + 1] = 0x00;
    }
    for (unsigned i = 0; i < 64; ++i) gemv_act[i] = 1;
    e_mat gemv_mat = {8, 64, gemv_codes, gemv_scales, 1};
    e_quant gemv_q = {0};
    memcpy(gemv_q.act, gemv_act, sizeof gemv_act);
    gemv_q.sums[0] = 64;
    gemv_q.scale = 1.0f;
    assert(e_cpu_backend.gemv(NULL, &gemv_mat, &gemv_q, gemv_out));
    for (unsigned i = 0; i < 8; ++i) assert(gemv_out[i] == 4096);
    int16_t doubled_act[64]; int32_t doubled_sums[1];
    const int16_t *rsp_act; const int32_t *rsp_sums;
    assert(e_quant_exp_inputs(&gemv_q, 64, 1, doubled_act, doubled_sums, &rsp_act, &rsp_sums));
    assert(rsp_act == doubled_act && rsp_sums == doubled_sums && doubled_act[0] == 2 && doubled_sums[0] == 128);
    t64_quant rsp_q = {(int16_t *)rsp_act, (int32_t *)rsp_sums, 1.0f, 64};
    t64_mat rsp_mat = {gemv_mat.rows, gemv_mat.cols, gemv_mat.codes, gemv_mat.scales};
    int32_t rsp_out[8];
    assert(t64_gemv_i4_q6(&rsp_mat, &rsp_q, rsp_out));
    for (unsigned i = 0; i < 8; ++i) assert(rsp_out[i] == gemv_out[i]);

    e_model model = {0};
    assert(!e_model_set_rms_norm_eps(&model, 0.0f));
    assert(e_model_set_rms_norm_eps(&model, 1e-5f));
    assert(model.rms_norm_eps == 1e-5f);
    e_state *s = calloc(1, sizeof(*s));
    assert(s);
    for (unsigned bank = 0; bank < E_NKV; bank++) {
        for (unsigned t = 0; t < E_CTX; t++) {
            s->ks[0][bank][t] = 1.0f;
            s->vs[0][bank][t] = 1.0f;
            for (unsigned d = 0; d < E_HD; d++) {
                s->kc[0][bank][((t >> 3) * E_HD + d) * 8 + (t & 7)] = (int8_t)((int)((t + d + bank) % 11) - 5);
                s->vc[0][bank][t * E_HD + d] = (int8_t)(bank + 1 + (t >= 128));
            }
        }
    }
    for (unsigned h = 0; h < E_NH; h++)
        for (unsigned d = 0; d < E_HD; d++) s->qcodes[h * E_HD + d] = (int16_t)((int)d - 32);
    assert(cpu_key(s, 0, s->qcodes, s->kdots));
    for (unsigned h = 0; h < E_NH; h++) for (unsigned t = 0; t < E_CTX; t++) {
        int32_t expected = 0;
        for (unsigned d = 0; d < E_HD; d++)
            expected += ((int)((t + d + h / (E_NH / E_NKV)) % 11) - 5) * ((int)d - 32);
        assert(s->kdots[h * E_CTX + t] == expected);
    }
    for (unsigned h = 0; h < E_NH; h++) for (unsigned t = 0; t < E_CTX; t++)
        s->wcodes[h * E_CTX + t] = (int16_t)(t % 17);
    assert(cpu_val(s, 0, s->wcodes, s->vdots));
    for (unsigned h = 0; h < E_NH; h++) {
        int32_t expected = 0;
        for (unsigned t = 0; t < E_CTX; t++)
            expected += (int32_t)(h / (E_NH / E_NKV) + 1 + (t >= 128)) * (int32_t)(t % 17);
        for (unsigned d = 0; d < E_HD; d++) assert(s->vdots[h * E_HD + d] == expected);
    }
    const unsigned positions[] = {0, 127, E_CTX - 1};
    for (unsigned i = 0; i < sizeof(positions) / sizeof(positions[0]); i++) {
        unsigned p = positions[i];
        s->pos = p;
        assert(attention(s, &e_cpu_backend, 0)); /* zero queries give uniform weights */
        for (unsigned h = 0; h < E_NH; h++) for (unsigned d = 0; d < E_HD; d++) {
            float expected = (float)(h / (E_NH / E_NKV) + 1) + (p >= 128 ? (float)(p - 127) / (float)(p + 1) : 0.0f);
            assert(fabsf(s->a[h * E_HD + d] - expected) < 0.001f);
        }
        for (unsigned h = 0; h < E_NH; h++)
            for (unsigned t = p + 1; t < E_CTX; t++) assert(s->wcodes[h * E_CTX + t] == 0);
    }
#if E_CTX_CFG == 256
    s->pos = 128;
    assert(attention(s, &e_cpu_backend, 0));
    assert(s->a[0] > 1.0f && s->a[0] < 1.01f);
#endif
    check_split_128(s);
    free(s);
    return 0;
}
