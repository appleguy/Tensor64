/* Pebble operator bodies: Mamba2 step, GQA step with absolute RoPE, tied head.
 *
 * Semantics follow pebble_ref.py exactly (that file is the parity oracle):
 *   - Mamba2 ngroups=1, D_has_hdim=False, norm_before_gate=False:
 *       y = (state*exp(dt*A) + dt*B*x) contracted with C, plus D*x
 *       out = rmsnorm(y*siLU(z), norm_w, eps=1e-5) @ out_proj
 *   - attention: pre-norm q/k/v, absolute-position RoPE on q and k, causal
 *     softmax, then residual, then a separate pre-norm GELU(exact) MLP block.
 *   - final: rmsnorm(x, lnf, eps=1e-6) @ wte^T  (head is tied to wte) */

#include <libdragon.h>
#include <math.h>
#include <string.h>

#include "pebble_internal.h"
#include "pebble_rsp.h"

#define PB_EPS_NORM 1e-6f
#define PB_EPS_GATE 1e-5f

/* Mamba2 scan time (state update + C dot), reported per token. */
static uint64_t s_scan_ticks;
uint64_t pb_scan_ticks(void) { return s_scan_ticks; }

static float pb_silu(float v)
{
    /* Below -ln(FLT_MAX), expf(-v) overflows, which traps on the VR4300.
     * Return what IEEE v / (1 + inf) gives on the host: -0. */
    if (v < -0x1.62e42ep6f)
        return -0.0f;
    return v / (1.0f + expf(-v));
}

static float pb_softplus(float v)
{
    /* log1p(exp(v)) with the v>20 tail reduced to v (error < 2e-9). */
    return v > 20.0f ? v : log1pf(expf(v));
}

static float pb_gelu_exact(float v)
{
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

void pb_rmsnorm(const float *x, const float *w, float *out,
                       uint32_t n, float eps)
{
    float ss = 0.0f, inv;
    uint32_t i;
    for (i = 0; i < n; i++) {
        ss += x[i] * x[i];
        if ((i & 63u) == 63u)
            pb_stream_pump();
    }
    inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (i = 0; i < n; i++)
        out[i] = x[i] * inv * w[i];
}

/* ---------------------------------------------------------------- mamba2 */

bool pb_mamba_step(pb_model *m, uint32_t layer, uint32_t mi)
{
    const pb_header *h = &m->h;
    const uint32_t dm = h->d_model, inner = h->d_inner, n = h->d_state;
    const uint32_t conv_dim = pb_conv_dim(h), hd = h->mamba_headdim;
    const uint32_t heads = (uint32_t)m->heads;
    const float *ln = pb_resident(m, m->idx[layer][PB_SLOT_LN]);
    const float *gn = pb_resident(m, m->idx[layer][PB_SLOT_NORM]);
    const float *a_exp = m->a_exp + (size_t)mi * heads;
    const float *dskip = pb_resident(m, m->idx[layer][PB_SLOT_D]);
    const float *cb = pb_resident(m, m->idx[layer][PB_SLOT_CONV_B]);
    const float *cw = pb_resident(m, m->idx[layer][PB_SLOT_CONV_W]);
    const float *dtb = pb_resident(m, m->idx[layer][PB_SLOT_DT]);
    float *conv_state = m->conv_state + (size_t)mi * conv_dim * h->d_conv;
    float *ssm = m->ssm_state + (size_t)mi * heads * hd * n;
    float *x = m->w.x;
    float *mix = m->w.mix, *feat = m->w.feat, *y = m->w.y, *z = m->w.z;
    float *raw, *dt0;
    uint32_t d, hh, p, j, cpos, rj;

    if (!ln || !gn || !a_exp || !dskip || !cb || !cw || !dtb)
        return false;

    pb_rmsnorm(x, ln, m->w.norm, dm, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_IN]], m->w.norm, mix))
        return false;

    /* in_proj order is [z, x, B, C, dt] */
    memcpy(z, mix, inner * sizeof(float));
    raw = mix + inner;
    dt0 = mix + 2u * inner + 2u * n;

    /* Ring buffer: the newest sample lands at position % d_conv, and the
     * convolution reads oldest-to-newest from there. Same summation order as
     * the old shift, so the result is bit-identical; no memmove. */
    cpos = m->position % h->d_conv;
    for (d = 0; d < conv_dim; d++) {
        float acc = cb[d];
        float *row = conv_state + (size_t)d * h->d_conv;
        pb_stream_pump();
        row[cpos] = raw[d];
        rj = cpos + 1u;
        if (rj == h->d_conv)
            rj = 0;
        for (j = 0; j < h->d_conv; j++) {
            acc += row[rj] * cw[d * h->d_conv + j];
            if (++rj == h->d_conv)
                rj = 0;
        }
        feat[d] = pb_silu(acc);
    }

    {
    const uint32_t scan_t0 = TICKS_READ();
    for (hh = 0; hh < heads; hh++) {
        float dt = pb_softplus(dt0[hh] + dtb[hh]);
        float dA = expf(dt * -a_exp[hh]);
        const float *B = feat + inner;
        const float *C = feat + inner + n;
        for (p = 0; p < hd; p++) {
            float xv = feat[hh * hd + p];
            float *sp = ssm + ((size_t)hh * hd + p) * n;
            float wx = dt * xv;
            float acc = 0.0f;
            pb_stream_pump();
            for (j = 0; j < n; j++) {
                sp[j] = sp[j] * dA + wx * B[j];
                acc += sp[j] * C[j];
            }
            y[hh * hd + p] = acc + dskip[hh] * xv;
        }
    }
    s_scan_ticks += TICKS_READ() - scan_t0;
    }

    for (j = 0; j < inner; j++) {
        z[j] = y[j] * pb_silu(z[j]);
        if ((j & 63u) == 63u)
            pb_stream_pump();
    }
    pb_rmsnorm(z, gn, m->w.gate, inner, PB_EPS_GATE);

    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_OUT]], m->w.gate,
                   m->w.attn_out))
        return false;
    for (j = 0; j < dm; j++)
        x[j] += m->w.attn_out[j];
    return true;
}

/* -------------------------------------------------------------- attention */

static void pb_rope_inv_freq(float *out, uint32_t half, float theta)
{
    uint32_t i;
    for (i = 0; i < half; i++)
        out[i] = 1.0f / powf(theta, (float)(2u * i) / (float)(2u * half));
}

bool pb_attn_step(pb_model *m, uint32_t layer, uint32_t ai)
{
    const pb_header *h = &m->h;
    const uint32_t dm = h->d_model, heads = h->attn_heads;
    const uint32_t hd = pb_head_dim(h), half = hd / 2u;
    const uint32_t ctx = m->ctx;
    const float *ln1 = pb_resident(m, m->idx[layer][PB_SLOT_LN1]);
    const float *ln2 = pb_resident(m, m->idx[layer][PB_SLOT_LN2]);
#ifdef PB_KV_INT8
    int8_t *kvq = m->kvq + (size_t)ai * 2u * heads * ctx * hd;
    int8_t *kcacheq = kvq, *vcacheq = kvq + (size_t)heads * ctx * hd;
    float *ksall = m->kvscale + (size_t)ai * 2u * heads * ctx;
    float *kscache = ksall, *vscache = ksall + (size_t)heads * ctx;
#else
    float *kv = m->kv + (size_t)ai * 2u * heads * ctx * hd;
    float *kcache = kv, *vcache = kv + (size_t)heads * ctx * hd;
#endif
    float *x = m->w.x, *qkv = m->w.qkv, *out = m->w.attn_out, *mix = m->w.mix;
    float invfreq[64], qh[128];
    uint32_t len = m->kv_len[ai], t, hh, p, i;

    if (!ln1 || !ln2 || half > 64u || len >= ctx)
        return false;

    pb_rope_inv_freq(invfreq, half, 10000.0f);

    pb_rmsnorm(x, ln1, m->w.norm, dm, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_WQKV]], m->w.norm, qkv))
        return false;

    for (hh = 0; hh < heads; hh++) {
        float *q = qkv + hh * hd;
        float *k = qkv + dm + hh * hd;
        float *v = qkv + 2u * dm + hh * hd;
        for (i = 0; i < half; i++) {
            float ang = (float)m->position * invfreq[i];
            float c = cosf(ang), s = sinf(ang);
            float a = q[i], b = q[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (i = 0; i < half; i++) {
            float ang = (float)m->position * invfreq[i];
            float c = cosf(ang), s = sinf(ang);
            float a = k[i], b = k[i + half];
            k[i] = a * c - b * s;
            k[i + half] = a * s + b * c;
        }
#ifdef PB_KV_INT8
        {
            int8_t *kc = kcacheq + ((size_t)hh * ctx + len) * hd;
            int8_t *vc = vcacheq + ((size_t)hh * ctx + len) * hd;
            float kamax = 0.0f, vamax = 0.0f, ks, vs;
            for (p = 0; p < hd; p++) {
                float ak = fabsf(k[p]), av = fabsf(v[p]);
                if (ak > kamax) kamax = ak;
                if (av > vamax) vamax = av;
            }
            ks = kamax > 0.0f ? kamax / 127.0f : 1.0f;
            vs = vamax > 0.0f ? vamax / 127.0f : 1.0f;
            kscache[(size_t)hh * ctx + len] = ks;
            vscache[(size_t)hh * ctx + len] = vs;
            for (p = 0; p < hd; p++) {
                float qk = k[p] / ks, qv = v[p] / vs;
                kc[p] = (int8_t)(qk >= 0.0f ? (int32_t)(qk + 0.5f) : (int32_t)(qk - 0.5f));
                vc[p] = (int8_t)(qv >= 0.0f ? (int32_t)(qv + 0.5f) : (int32_t)(qv - 0.5f));
            }
        }
#else
        memcpy(kcache + ((size_t)hh * ctx + len) * hd, k, hd * sizeof(float));
        memcpy(vcache + ((size_t)hh * ctx + len) * hd, v, hd * sizeof(float));
#endif
        for (p = 0; p < hd; p++)
            q[p] = qh[p];
    }

    for (hh = 0; hh < heads; hh++) {
        const float *q = qkv + hh * hd;
#ifdef PB_KV_INT8
        const int8_t *kbase = kcacheq + (size_t)hh * ctx * hd;
        const int8_t *vbase = vcacheq + (size_t)hh * ctx * hd;
        const float *ksb = kscache + (size_t)hh * ctx;
        const float *vsb = vscache + (size_t)hh * ctx;
#else
        const float *kbase = kcache + (size_t)hh * ctx * hd;
        const float *vbase = vcache + (size_t)hh * ctx * hd;
#endif
        float *w = mix;   /* scores scratch; mix holds >= 3*d_model >= ctx */
        float maxv = -1e30f, sum = 0.0f, scale = 1.0f / sqrtf((float)hd);
        for (t = 0; t <= len; t++) {
#ifdef PB_KV_INT8
            const int8_t *kt = kbase + (size_t)t * hd;
            float acc = 0.0f;
            for (p = 0; p < hd; p++)
                acc += q[p] * (float)kt[p];
            w[t] = acc * ksb[t] * scale;
#else
            const float *kt = kbase + (size_t)t * hd;
            float acc = 0.0f;
            for (p = 0; p < hd; p++)
                acc += q[p] * kt[p];
            w[t] = acc * scale;
#endif
            if (w[t] > maxv) maxv = w[t];
            pb_stream_pump();
        }
        for (t = 0; t <= len; t++) {
            w[t] = expf(w[t] - maxv);
            sum += w[t];
        }
        sum = 1.0f / sum;
        for (t = 0; t <= len; t++)
            w[t] *= sum;
        for (p = 0; p < hd; p++) {
            float acc = 0.0f;
            pb_stream_pump();
#ifdef PB_KV_INT8
            for (t = 0; t <= len; t++)
                acc += w[t] * vsb[t] * (float)vbase[(size_t)t * hd + p];
#else
            for (t = 0; t <= len; t++)
                acc += w[t] * vbase[(size_t)t * hd + p];
#endif
            out[hh * hd + p] = acc;
        }
    }
    m->kv_len[ai] = len + 1u;

    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_WO]], out, mix))
        return false;
    for (i = 0; i < dm; i++)
        x[i] += mix[i];

    /* MLP block: pre-norm, exact GELU, residual. */
    pb_rmsnorm(x, ln2, m->w.norm, dm, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_FC1]], m->w.norm,
                   m->w.mlp))
        return false;
    for (i = 0; i < h->mlp_hidden; i++) {
        m->w.mlp[i] = pb_gelu_exact(m->w.mlp[i]);
        if ((i & 63u) == 63u)
            pb_stream_pump();
    }
    if (!pb_matvec(m, &m->tensors[m->idx[layer][PB_SLOT_FC2]], m->w.mlp, mix))
        return false;
    for (i = 0; i < dm; i++)
        x[i] += mix[i];
    return true;
}

/* ------------------------------------------------------------- one token */

bool pb_step(pb_model *m, uint16_t token)
{
    const pb_header *h = &m->h;
    const float *lnf;
    uint32_t l, mi = 0, ai = 0;

    if (token >= h->vocab)
        return false;
    if (!pb_row_decode(m, &m->tensors[m->idx_wte], token, m->w.x))
        return false;

    for (l = 0; l < h->n_layers; l++) {
        bool ok = pb_layer_is_attn(h, l) ? pb_attn_step(m, l, ai++)
                                       : pb_mamba_step(m, l, mi++);
        if (!ok)
            return false;
    }

    lnf = pb_resident(m, m->idx_lnf);
    if (!lnf)
        return false;
    pb_rmsnorm(m->w.x, lnf, m->w.norm, h->d_model, PB_EPS_NORM);
    if (!pb_matvec(m, &m->tensors[m->idx_wte], m->w.norm, m->w.logits))
        return false;
    m->position++;
    return true;
}
