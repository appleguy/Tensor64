/* Container reading, residency, streaming matvec. See pebble_core.h for the
 * evidence contract: parity here is HOST; physical numbers only from console. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef T64_GUEST
#include <libdragon.h>
#else
/* Host harness: same printf alias host_libdragon/libdragon.h provides. */
#include <stdarg.h>
static void debugf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}
#endif

#include "pebble_internal.h"
#include "pebble_rsp.h"

#define PB_ENTRY_BYTES (PB_NAME_MAX + 44u)

/* DMA destinations must be 16-byte aligned on the console: every buffer below is
 * written by the pack reader, so allocate them aligned and zero them by hand. */
#if defined(T64_GUEST)
#include <malloc.h>
static void *pb_zalloc(size_t n)
{
    void *p = memalign(16, n ? ((n + 15u) & ~(size_t)15u) : 16u);
    if (p)
        memset(p, 0, n);
    return p;
}
#else
static void *pb_zalloc(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 16u, n ? n : 1u) != 0)
        return NULL;
    memset(p, 0, n);
    return p;
}
#endif

uint32_t pb_conv_dim(const pb_header *h) { return h->d_inner + 2u * h->d_state; }

uint32_t pb_mamba_heads(const pb_header *h) { return h->d_inner / h->mamba_headdim; }

uint32_t pb_head_dim(const pb_header *h) { return h->d_model / h->attn_heads; }

uint32_t pb_in_proj_rows(const pb_header *h)
{
    return 2u * h->d_inner + 2u * h->d_state + pb_mamba_heads(h);
}

bool pb_layer_is_attn(const pb_header *h, uint32_t layer)
{
    return ((h->attn_mask >> layer) & 1u) != 0u;
}

static bool read_header(pb_model *m)
{
    uint8_t raw[80];
    pb_header *h = &m->h;
    if (!m->read(m->io, 0, raw, sizeof raw))
        return false;
    if (memcmp(raw, PB_MAGIC, 8) != 0 || pb_be32(raw + 8) != 1u)
        return false;
    h->d_model = pb_be32(raw + 12);
    h->d_inner = pb_be32(raw + 16);
    h->d_state = pb_be32(raw + 20);
    h->d_conv = pb_be32(raw + 24);
    h->mamba_headdim = pb_be32(raw + 28);
    h->attn_heads = pb_be32(raw + 32);
    h->mlp_hidden = pb_be32(raw + 36);
    h->vocab = pb_be32(raw + 40);
    h->n_layers = pb_be32(raw + 44);
    h->attn_mask = pb_be32(raw + 48);
    h->tensor_count = pb_be32(raw + 52);
    h->table_off = pb_be32(raw + 56);
    h->data_off = pb_be32(raw + 60);
    h->group = pb_be32(raw + 64);
    h->flags = pb_be32(raw + 68);

#if !PEBBLE_EXACT_FIT
    /* The exact-fit tail is 208 B/record; a build without the tail decode
     * would read it as a 400-byte T64TIL04 record. Refuse it up front. */
    if ((h->flags & PB_FLAG_EXACT_FIT) != 0u)
        return false;
#endif
#if PEBBLE_TIL06
    /* Mixed-width records carry their width per tensor; the build's RSP
     * overlay has a matching entry for both widths. */
    if ((h->flags & PB_FLAG_TIL06) == 0u)
        return false;
#else
    if ((h->flags & PB_FLAG_TIL06) != 0u)
        return false;
#endif
#if PEBBLE_SCALES_RESIDENT
    /* The scales live in a separate array this build preloads; a pack with
     * them interleaved would be read with the wrong record stride. */
    if ((h->flags & PB_FLAG_SCALES_RESIDENT) == 0u)
        return false;
#else
    if ((h->flags & PB_FLAG_SCALES_RESIDENT) != 0u)
        return false;
#endif

    return h->n_layers > 0u && h->n_layers <= PB_MAX_LAYERS &&
           h->tensor_count > 0u && h->tensor_count <= 96u &&
           h->group > 0u && h->d_model > 0u && h->attn_heads > 0u &&
           h->mamba_headdim > 0u && h->d_inner % h->mamba_headdim == 0u &&
           h->d_model % h->attn_heads == 0u;
}

static bool read_table(pb_model *m)
{
    uint8_t buf[PB_ENTRY_BYTES];
    const pb_header *h = &m->h;
    m->tensors = pb_zalloc(h->tensor_count * sizeof *m->tensors);
    if (!m->tensors)
        return false;
    for (uint32_t i = 0; i < h->tensor_count; i++) {
        pb_entry *e = &m->tensors[i];
        const uint8_t *p;
        if (!m->read(m->io, h->table_off + i * PB_ENTRY_BYTES, buf, sizeof buf))
            return false;
        memcpy(e->name, buf, PB_NAME_MAX);
        e->name[PB_NAME_MAX] = '\0';
        p = buf + PB_NAME_MAX;
        e->rows = pb_be32(p + 0);
        e->cols = pb_be32(p + 4);
        e->cols_padded = pb_be32(p + 8);
        e->kind = pb_be32(p + 12);
        e->code_off = pb_be32(p + 16);
        e->code_bytes = pb_be32(p + 20);
        e->scale_off = pb_be32(p + 24);
        e->scale_bytes = pb_be32(p + 28);
        e->f32_off = pb_be32(p + 32);
        e->f32_bytes = pb_be32(p + 36);
        e->bits = pb_be32(p + 40);
        if (e->kind == 0u && (e->rows == 0u || e->cols == 0u ||
                              e->cols_padded < e->cols ||
                              e->cols_padded > PB_MAX_COLS || e->bits == 0u))
            return false;
    }
    return true;
}

int32_t pb_find(const pb_model *m, const char *name)
{
    for (uint32_t i = 0; i < m->h.tensor_count; i++)
        if (strncmp(m->tensors[i].name, name, PB_NAME_MAX) == 0)
            return (int32_t)i;
    return -1;
}

static int32_t slot(pb_model *m, const char *fmt, uint32_t layer)
{
    char name[64];
    snprintf(name, sizeof name, fmt, (unsigned)layer);
    return pb_find(m, name);
}

static bool resolve(pb_model *m)
{
    for (int i = 0; i < PB_MAX_LAYERS; i++)
        for (int s = 0; s < 9; s++)
            m->idx[i][s] = -1;
    for (uint32_t i = 0; i < m->h.n_layers; i++) {
        bool attn = pb_layer_is_attn(&m->h, i);
        if (attn) {
            m->idx[i][PB_SLOT_FC1]  = slot(m, "blocks.%u.fc1.weight", i);
            m->idx[i][PB_SLOT_FC2]  = slot(m, "blocks.%u.fc2.weight", i);
            m->idx[i][PB_SLOT_LN1]  = slot(m, "blocks.%u.ln1.weight", i);
            m->idx[i][PB_SLOT_LN2]  = slot(m, "blocks.%u.ln2.weight", i);
            m->idx[i][PB_SLOT_WO]   = slot(m, "blocks.%u.wo.weight", i);
            m->idx[i][PB_SLOT_WQKV] = slot(m, "blocks.%u.wqkv.weight", i);
            for (int s = PB_SLOT_FC1; s <= PB_SLOT_WQKV; s++)
                if (m->idx[i][s] < 0)
                    return false;
        } else {
            m->idx[i][PB_SLOT_LN]     = slot(m, "blocks.%u.ln.weight", i);
            m->idx[i][PB_SLOT_A_LOG]  = slot(m, "blocks.%u.mixer.A_log", i);
            m->idx[i][PB_SLOT_D]      = slot(m, "blocks.%u.mixer.D", i);
            m->idx[i][PB_SLOT_CONV_B] = slot(m, "blocks.%u.mixer.conv1d.bias", i);
            m->idx[i][PB_SLOT_CONV_W] = slot(m, "blocks.%u.mixer.conv1d.weight", i);
            m->idx[i][PB_SLOT_DT]     = slot(m, "blocks.%u.mixer.dt_bias", i);
            m->idx[i][PB_SLOT_IN]     = slot(m, "blocks.%u.mixer.in_proj.weight", i);
            m->idx[i][PB_SLOT_NORM]   = slot(m, "blocks.%u.mixer.norm.weight", i);
            m->idx[i][PB_SLOT_OUT]    = slot(m, "blocks.%u.mixer.out_proj.weight", i);
            for (int s = PB_SLOT_LN; s <= PB_SLOT_OUT; s++)
                if (m->idx[i][s] < 0)
                    return false;
        }
    }
    m->idx_wte = pb_find(m, "wte.weight");
    m->idx_lnf = pb_find(m, "lnf.weight");
    if (m->idx_wte < 0 || m->idx_lnf < 0)
        return false;
    return m->tensors[m->idx_wte].rows == m->h.vocab &&
           m->tensors[m->idx_wte].cols == m->h.d_model &&
           m->tensors[m->idx_lnf].cols == m->h.d_model;
}

/* Non-quantized payloads are small (234 KB at 25M) and constant across tokens:
 * hold them in RDRAM so the per-token stream is quantized weights only. */
static bool preload_resident(pb_model *m)
{
    uint32_t words = 0;
    for (uint32_t i = 0; i < m->h.tensor_count; i++) {
        const pb_entry *e = &m->tensors[i];
        m->r_off[i] = -1;
        if (e->kind == 1u) {
            if (e->f32_bytes % 4u || e->f32_bytes / 4u > 1u << 22)
                return false;
            m->r_off[i] = (int32_t)words;
            words += e->f32_bytes / 4u;
        }
    }
    m->r_const_words = words;
    if (words == 0u)
        return true;
    m->r_const = pb_zalloc(words * sizeof(float));
    if (!m->r_const)
        return false;
    for (uint32_t i = 0; i < m->h.tensor_count; i++) {
        const pb_entry *e = &m->tensors[i];
        uint32_t n = e->f32_bytes / 4u, k;
        uint8_t *raw;
        if (e->kind != 1u)
            continue;
        /* 16-byte aligned: this buffer is a PI DMA destination on the guest. */
        raw = pb_zalloc(e->f32_bytes ? e->f32_bytes : 1u);
        if (!raw)
            return false;
        if (!m->read(m->io, m->h.data_off + e->f32_off, raw, e->f32_bytes)) {
            free(raw);
            return false;
        }
        for (k = 0; k < n; k++)
            m->r_const[m->r_off[i] + k] = pb_f32_from_be(pb_be32(raw + 4u * k));
        free(raw);
    }
    return true;
}

const float *pb_resident(const pb_model *m, int32_t id)
{
    if (id < 0 || id >= (int32_t)m->h.tensor_count || m->r_off[id] < 0)
        return NULL;
    return m->r_const + m->r_off[id];
}

#if PEBBLE_SCALES_RESIDENT
/* Record scale arrays are identical on every token, so read them once and let
 * the recombine index them in RDRAM; the per-token stream is code only.  One
 * buffer covers the pack's whole scale section (16 B per record, 792 KB at
 * 25M), and each tensor's view is its pack scale_off minus the section base. */
static bool preload_scales(pb_model *m)
{
    uint32_t base = 0xFFFFFFFFu, end = 0;
    for (uint32_t i = 0; i < m->h.tensor_count; i++) {
        const pb_entry *e = &m->tensors[i];
        if (e->scale_bytes == 0u)
            continue;
        if (e->scale_off < base)
            base = e->scale_off;
        if (e->scale_off + e->scale_bytes > end)
            end = e->scale_off + e->scale_bytes;
    }
    if (end == 0u)
        return true;
    m->scale_res_base = base;
    m->scale_res_bytes = end - base;
    m->scale_res = pb_zalloc(m->scale_res_bytes);
    if (!m->scale_res)
        return false;
    for (uint32_t i = 0; i < m->h.tensor_count; i++) {
        const pb_entry *e = &m->tensors[i];
        if (e->scale_bytes == 0u)
            continue;
        if (!m->read(m->io, m->h.data_off + e->scale_off,
                     m->scale_res + (e->scale_off - base), e->scale_bytes))
            return false;
    }
    return true;
}
#else
static bool preload_scales(pb_model *m) { (void)m; return true; }
#endif

uint32_t pb_pack_bytes(const pb_model *m)
{
    uint32_t sum = 0;
    for (uint32_t i = 0; i < m->h.tensor_count; i++)
        sum += m->tensors[i].code_bytes + m->tensors[i].scale_bytes +
               m->tensors[i].f32_bytes;
    return sum;
}

bool pb_model_init(pb_model *m, void *io, pb_read_fn read, uint32_t ctx)
{
    const pb_header *h;
    uint32_t conv_dim, mix_rows, max_pad = 0, n_floats;
    float *p;

    memset(m, 0, sizeof *m);
    m->io = io;
    m->read = read;
    if (!read_header(m) || !read_table(m) || !resolve(m) || !preload_resident(m) ||
        !preload_scales(m))
        return false;
    h = &m->h;
    m->ctx = ctx ? ctx : 128u;

    for (uint32_t i = 0; i < h->n_layers; i++) {
        if (pb_layer_is_attn(h, i)) m->n_attn++;
        else m->n_mamba++;
    }
    m->heads = (int32_t)pb_mamba_heads(h);
    conv_dim = pb_conv_dim(h);

    /* exp(A_log) is constant per head: precompute it once instead of calling
     * expf on every token (hotspot fix 3). */
    m->a_exp = pb_zalloc((size_t)(m->n_mamba ? m->n_mamba : 1) *
                         (size_t)m->heads * sizeof(float));
    if (!m->a_exp)
        return false;
    {
        uint32_t mi = 0;
        for (uint32_t i = 0; i < h->n_layers; i++) {
            const float *a_log;
            if (pb_layer_is_attn(h, i))
                continue;
            a_log = pb_resident(m, m->idx[i][PB_SLOT_A_LOG]);
            if (!a_log)
                return false;
            for (uint32_t hh = 0; hh < (uint32_t)m->heads; hh++)
                m->a_exp[(size_t)mi * (size_t)m->heads + hh] = expf(a_log[hh]);
            mi++;
        }
    }

    mix_rows = pb_in_proj_rows(h);
    if (3u * h->d_model > mix_rows) mix_rows = 3u * h->d_model;
    if (h->d_model > mix_rows) mix_rows = h->d_model;

    n_floats = h->d_model * 3u + mix_rows + conv_dim * 2u + h->d_inner * 3u +
               h->mlp_hidden + h->vocab + 3u * h->d_model;

    m->w.arena = pb_zalloc((n_floats + 8u) * sizeof(float));
    if (!m->w.arena)
        return false;
    p = m->w.arena;
    m->w.x = p;        p += h->d_model;
    m->w.norm = p;     p += h->d_model;
    m->w.attn_out = p; p += h->d_model;
    m->w.mix = p;      p += mix_rows;
    m->w.conv = p;     p += conv_dim;
    m->w.feat = p;     p += conv_dim;
    m->w.y = p;        p += h->d_inner;
    m->w.z = p;        p += h->d_inner;
    m->w.gate = p;     p += h->d_inner;
    m->w.mlp = p;      p += h->mlp_hidden;
    m->w.logits = p;   p += h->vocab;
    m->w.qkv = p;      p += 3u * h->d_model;

    for (uint32_t i = 0; i < h->tensor_count; i++)
        if (m->tensors[i].kind == 0u && m->tensors[i].cols_padded > max_pad)
            max_pad = m->tensors[i].cols_padded;
    if (max_pad == 0u || max_pad > PB_MAX_COLS)
        return false;
    m->w.slab = pb_zalloc((size_t)PB_SLAB_ROWS * max_pad + 64u);
    m->w.scales = pb_zalloc((size_t)PB_SLAB_ROWS * (max_pad / 8u + 32u));
    m->slab = m->w.slab;
    if (!m->w.slab || !m->w.scales)
        return false;

    {
        size_t cs = (size_t)m->n_mamba * conv_dim * h->d_conv;
        size_t ss = (size_t)m->n_mamba * m->heads * h->mamba_headdim * h->d_state;
        size_t kv = (size_t)m->n_attn * 2u * h->attn_heads * m->ctx * pb_head_dim(h);
        m->conv_state = pb_zalloc((cs ? cs : 1u) * sizeof(float));
        m->ssm_state = pb_zalloc((ss ? ss : 1u) * sizeof(float));
#ifdef PB_KV_INT8
        m->kvq = pb_zalloc(kv ? kv : 1u);
        m->kvscale = pb_zalloc((kv / pb_head_dim(h) ? kv / pb_head_dim(h) : 1u) * sizeof(float));
        if (!m->conv_state || !m->ssm_state || !m->kvq || !m->kvscale)
            return false;
#else
        m->kv = pb_zalloc((kv ? kv : 1u) * sizeof(float));
        if (!m->conv_state || !m->ssm_state || !m->kv)
            return false;
#endif
        m->kv_len = pb_zalloc((size_t)(m->n_attn ? m->n_attn : 1) * sizeof(uint32_t));
        if (!m->kv_len)
            return false;
    }
    m->position = 0;
    m->bytes_read = 0;
    {
        uint32_t kvd = (uint32_t)((size_t)m->n_attn * 2u * h->attn_heads *
                                  m->ctx * pb_head_dim(h));
#ifdef PB_KV_INT8
        uint32_t kvb = kvd;
#else
        uint32_t kvb = kvd * (uint32_t)sizeof(float);
#endif
        debugf("T64BENCH,PEBBLE_ALLOC,r_const=%u,scale=%u,arena=%u,kv=%u,"
               "ssm=%u,conv=%u,slab=%u\n",
               (unsigned)(m->r_const_words * 4u),
               (unsigned)m->scale_res_bytes,
               (unsigned)((n_floats + 8u) * sizeof(float)), (unsigned)kvb,
               (unsigned)((size_t)(m->n_mamba ? m->n_mamba : 1u) *
                          (size_t)m->heads * h->mamba_headdim * h->d_state * 4u),
               (unsigned)((size_t)(m->n_mamba ? m->n_mamba : 1u) * conv_dim *
                          h->d_conv * 4u),
               (unsigned)((size_t)PB_SLAB_ROWS * max_pad + 64u));
    }
    return true;
}

void pb_model_free(pb_model *m)
{
    free(m->tensors);
    free(m->r_const);
    free(m->w.arena);
    free(m->w.slab);
    free(m->w.scales);
    free(m->conv_state);
    free(m->ssm_state);
    free(m->a_exp);
#ifdef PB_KV_INT8
    free(m->kvq);
    free(m->kvscale);
#else
    free(m->kv);
#endif
    free(m->kv_len);
    memset(m, 0, sizeof *m);
}

void pb_reset(pb_model *m)
{
    const pb_header *h = &m->h;
    uint32_t conv_dim = pb_conv_dim(h);
    size_t cs = (size_t)m->n_mamba * conv_dim * h->d_conv;
    size_t ss = (size_t)m->n_mamba * m->heads * h->mamba_headdim * h->d_state;
    size_t kv = (size_t)m->n_attn * 2u * h->attn_heads * m->ctx * pb_head_dim(h);
    memset(m->conv_state, 0, cs * sizeof(float));
    memset(m->ssm_state, 0, ss * sizeof(float));
#ifdef PB_KV_INT8
    memset(m->kvq, 0, kv);
    memset(m->kvscale, 0, (kv / pb_head_dim(h)) * sizeof(float));
#else
    memset(m->kv, 0, kv * sizeof(float));
#endif
    memset(m->kv_len, 0, (size_t)(m->n_attn ? m->n_attn : 1) * sizeof(uint32_t));
    m->position = 0;
}

bool pb_row_decode(pb_model *m, const pb_entry *e, uint32_t row, float *out)
{
    const uint32_t cols = e->cols, pad = e->cols_padded;
    const uint32_t group = m->h.group;
    const uint32_t groups = pad / group;
    const uint32_t row_codes = (pad * e->bits + 7u) / 8u;
    const uint8_t *cb = m->w.slab;
    const uint8_t *sc = m->w.scales;
    uint32_t g;

    if (e->kind != 0u || row >= e->rows || pad > PB_MAX_COLS)
        return false;
    if ((m->h.flags & PB_REC_FLAG) != 0u && pb_rec_width_ok(e) &&
        group == 64u) {
        /* Group-major record: this row lives in lane row & 7 of the record
         * for its 8-row block, with its own scale in the tail (FP32 in
         * TIL03, FP16 expanded exactly in TIL04).  An exact-fit pack's last
         * group is 208 B and carries only the 32 real columns. */
        const uint32_t nblocks = (e->rows + 7u) / 8u;
        const uint32_t lane = row & 7u;
        const int bias = e->bits == 4u ? 8 : PB_REC_BIAS;
        for (g = 0; g < groups; g++) {
            const uint8_t *rec = m->w.slab;
            uint8_t u[64];
            uint32_t base = g * group, i, take = cols - base;
            const bool tail = pb_exact_tail_group(m, e, g);
            const uint32_t rec_bytes = pb_rec_bytes(e, tail);
            memset(u, 0, sizeof u);
            if (!m->read(m->io, m->h.data_off + e->code_off +
                         (size_t)g * nblocks * pb_rec_bytes(e, false) +
                         (size_t)(row / 8u) * rec_bytes,
                         m->w.slab, rec_bytes))
                return false;
            m->bytes_read += rec_bytes;
            if (take > group) take = group;
            if (e->bits == 4u) {
                /* Nibble pairs: low nibble column p, high nibble p+32
                 * (p+16 in the 16-plane tail).  Stored u = code + 8. */
                const uint32_t planes = tail ? 16u : 32u;
                for (i = 0; i < planes; i++) {
                    const uint8_t v = rec[8u * i + lane];
                    u[i] = v & 0x0Fu;
                    u[i + planes] = v >> 4;
                }
            }
#if PEBBLE_W5
            else if (tail) {
                for (i = 0; i < 24u; i++)
                    u[i] = rec[8u * i + lane] & 0x1Fu;
                for (i = 0; i < 8u; i++)
                    u[24u + i] =
                        (uint8_t)((rec[8u * i + lane] >> 5) & 7u) |
                        (uint8_t)(((rec[8u * (8u + i) + lane] >> 5) & 3u) << 3);
            } else {
                for (i = 0; i < 40u; i++)
                    u[i] = rec[8u * i + lane] & 0x1Fu;
                for (i = 0; i < 24u; i++) {
                    const uint8_t d0 = (rec[8u * i + lane] >> 5) & 7u;
                    uint8_t d1;
                    if (i < 8u)
                        d1 = (rec[8u * (24u + i) + lane] >> 5) & 3u;
                    else if (i < 16u)
                        d1 = (rec[8u * (32u + i - 8u) + lane] >> 5) & 3u;
                    else
                        d1 = (uint8_t)((rec[8u * (24u + i - 16u) + lane] >> 7) & 1u)
                           | (uint8_t)(((rec[8u * (32u + i - 16u) + lane] >> 7) & 1u) << 1);
                    u[40u + i] = (uint8_t)(d0 | (d1 << 3));
                }
            }
#else
            else if (tail) {
                for (i = 0; i < 24u; i++) {
                    uint8_t v = rec[8u * i + lane];
                    u[i] = v & 0x3Fu;
                    u[24u + (i & 7u)] |=
                        (uint8_t)(((v >> 6) & 3u) << (2u * (i >> 3)));
                }
            } else {
                for (i = 0; i < 48u; i++) {
                    uint8_t v = rec[8u * i + lane];
                    u[i] = v & 0x3Fu;
                    u[48u + (i & 15u)] |=
                        (uint8_t)(((v >> 6) & 3u) << (2u * (i >> 4)));
                }
            }
#endif
            {
#if PEBBLE_SCALES_RESIDENT
                /* Scales sit in the preloaded array, 8 words per record. */
                const uint8_t *srec = m->scale_res +
                    (e->scale_off - m->scale_res_base) +
                    ((size_t)g * nblocks + row / 8u) * 16u;
                const float scale = pb_half_from_be(pb_be16(srec + 2u * lane)) *
                                    (1.0f / 1024.0f);
#elif PEBBLE_TIL04
                const float scale = pb_half_from_be(
                    pb_be16(rec + (tail ? PB_TIL04_TAIL_CODE : PB_TIL04_CODE) +
                            2u * lane)) * (1.0f / 1024.0f);
#else
                const float scale = pb_f32_from_be(
                    pb_be32(rec + PB_TIL03_CODE + 4u * lane)) * (1.0f / 1024.0f);
#endif
                for (i = 0; i < take; i++)
                    out[base + i] = (float)((int)u[i] - bias) * scale;
            }
        }
        return true;
    }
    if (!m->read(m->io, m->h.data_off + e->code_off + row * row_codes,
                 m->w.slab, row_codes))
        return false;
    if (!m->read(m->io, m->h.data_off + e->scale_off + row * (groups * 2u),
                 m->w.scales, groups * 2u))
        return false;
    m->bytes_read += row_codes + groups * 2u;
    for (g = 0; g < groups; g++) {
        float scale = pb_half_from_be(pb_be16(sc + 2u * g)) * (1.0f / 1024.0f);
        uint32_t base = g * group, i, take = cols - base;
        if (take > group) take = group;
        for (i = 0; i < take; i++)
            out[base + i] = (float)pb_code_at(cb, e->bits, base + i) * scale;
    }
    return true;
}

bool pb_matvec(pb_model *m, const pb_entry *e, const float *x, float *y)
{
    const uint32_t rows = e->rows, cols = e->cols, pad = e->cols_padded;
    const uint32_t group = m->h.group;
    const uint32_t groups = pad / group;
    const uint32_t row_codes = (pad * e->bits + 7u) / 8u;
    const uint32_t row_scales = groups * 2u;
    uint8_t *codes = m->w.slab;
    uint8_t *scales = m->w.scales;
    uint32_t done = 0;

    if (e->kind != 0u || e->bits == 0u || pad > PB_MAX_COLS)
        return false;
#if PEBBLE_RSP
    /* RSP tile GEMV v3: a TIL03/TIL04 pack's 6-bit group-64 tensors run on
     * the RSP (or the identical CPU reference on host builds). The CPU pack
     * has neither record flag and falls through to the CPU decode below. */
    if (m->h.group == 64u && (m->h.flags & PB_REC_FLAG) != 0u &&
        pb_rec_width_ok(e)) {
        bool okr = pb_rsp_matvec(m, e, x, y);
#if !defined(T64_GUEST)
        {
            static int tr = -1;
            if (tr < 0) tr = getenv("PEBBLE_MVTRACE") != NULL;
            if (tr) {
                double n2 = 0.0;
                uint32_t q;
                for (q = 0; q < rows; q++) n2 += (double)y[q] * y[q];
                debugf("T64TRACE,name=%s,bits=%u,rows=%u,ok=%d,y0=%.6f,"
                       "y1=%.6f,y2=%.6f,norm=%.6f\n", e->name, e->bits,
                       rows, (int)okr, (double)y[0], (double)y[1],
                       (double)y[2], n2);
            }
        }
#endif
        return okr;
    }
#endif
    while (done < rows) {
        uint32_t r, n = rows - done;
        if (n > PB_SLAB_ROWS) n = PB_SLAB_ROWS;
        if (!m->read(m->io, m->h.data_off + e->code_off + done * row_codes,
                     codes, n * row_codes))
            return false;
        if (!m->read(m->io, m->h.data_off + e->scale_off + done * row_scales,
                     scales, n * row_scales))
            return false;
        m->bytes_read += (uint64_t)n * (row_codes + row_scales);
        for (r = 0; r < n; r++) {
            const uint8_t *cb = codes + (size_t)r * row_codes;
            const uint8_t *sc = scales + (size_t)r * row_scales;
            float acc = 0.0f;
            uint32_t g;
            for (g = 0; g < groups; g++) {
                uint32_t base = g * group, i, take = cols - base;
                const float *xb = x + base;
                float sum = 0.0f;
                if (take > group) take = group;
                /* Bit-width-specialised inner loops: the generic pb_code_at()
                 * costs ~10 ops per element (byte loads, variable shifts, sign
                 * extend) and dominates a token. These decode the same codes in
                 * bulk (4 at a time for W6, 8 for W5, 2 for W4) with identical
                 * values; only the fp32 addition grouping differs, which host
                 * parity bounds. */
                if (e->bits == 8u) {
                    const uint8_t *cbr = cb + base;
                    for (i = 0; i + 3u < take; i += 4u) {
                        sum += (float)(int8_t)cbr[i] * xb[i]
                             + (float)(int8_t)cbr[i + 1u] * xb[i + 1u]
                             + (float)(int8_t)cbr[i + 2u] * xb[i + 2u]
                             + (float)(int8_t)cbr[i + 3u] * xb[i + 3u];
                    }
                    for (; i < take; i++)
                        sum += (float)(int8_t)cbr[i] * xb[i];
                } else if (e->bits == 6u) {
                    /* group is a multiple of 64, so base is always a multiple of
                     * 4 and the 4-codes-per-3-bytes packing stays aligned. */
                    const uint8_t *cbr = cb + (size_t)(base >> 2) * 3u;
                    for (i = 0; i + 3u < take; i += 4u) {
                        const uint8_t *q = cbr + (i >> 2) * 3u;
                        uint32_t v = (uint32_t)q[0] | ((uint32_t)q[1] << 8)
                                   | ((uint32_t)q[2] << 16);
                        sum += (float)((int32_t)(v << 26) >> 26) * xb[i]
                             + (float)((int32_t)(v << 20) >> 26) * xb[i + 1u]
                             + (float)((int32_t)(v << 14) >> 26) * xb[i + 2u]
                             + (float)((int32_t)(v << 8) >> 26) * xb[i + 3u];
                    }
                    for (; i < take; i++)
                        sum += (float)pb_code_at(cb, 6u, base + i) * xb[i];
                } else if (e->bits == 5u) {
                    /* 64 codes = 40 B, so base is byte-aligned. Decode 8 codes
                     * per 5-byte group with 32-bit ops only (the VR4300 has no
                     * cheap 64-bit variable shift): codes 0..5 live in w0,
                     * code 6 straddles w0/w1, code 7 is w1 bits 3..7. Each
                     * field is placed at bits 27..31, then the arithmetic
                     * shift sign-extends it. */
                    const uint8_t *cbr = cb + (size_t)(base >> 3) * 5u;
                    for (i = 0; i + 7u < take; i += 8u) {
                        const uint8_t *q = cbr + (i >> 3) * 5u;
                        uint32_t w0 = (uint32_t)q[0] | ((uint32_t)q[1] << 8)
                                    | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
                        uint32_t w1 = (uint32_t)q[4];
                        sum += (float)((int32_t)(w0 << 27) >> 27) * xb[i]
                             + (float)((int32_t)(w0 << 22) >> 27) * xb[i + 1u]
                             + (float)((int32_t)(w0 << 17) >> 27) * xb[i + 2u]
                             + (float)((int32_t)(w0 << 12) >> 27) * xb[i + 3u]
                             + (float)((int32_t)(w0 << 7) >> 27) * xb[i + 4u]
                             + (float)((int32_t)(w0 << 2) >> 27) * xb[i + 5u]
                             + (float)((int32_t)(((w0 >> 30) | (w1 << 2)) << 27) >> 27) * xb[i + 6u]
                             + (float)((int32_t)(w1 << 24) >> 27) * xb[i + 7u];
                    }
                    for (; i < take; i++)
                        sum += (float)pb_code_at(cb, 5u, base + i) * xb[i];
                } else if (e->bits == 4u) {
                    const uint8_t *cbr = cb + (base >> 1);
                    for (i = 0; i + 1u < take; i += 2u) {
                        uint32_t byte = cbr[i >> 1];
                        sum += (float)((int32_t)(byte << 28) >> 28) * xb[i]
                             + (float)((int32_t)(byte << 24) >> 28) * xb[i + 1u];
                    }
                    for (; i < take; i++)
                        sum += (float)pb_code_at(cb, 4u, base + i) * xb[i];
                } else {
                    for (i = 0; i < take; i++)
                        sum += (float)pb_code_at(cb, e->bits, base + i) * xb[i];
                }
                acc += sum * (pb_half_from_be(pb_be16(sc + 2u * g)) * (1.0f / 1024.0f));
            }
            y[done + r] = acc;
        }
        done += n;
    }
#if !defined(T64_GUEST)
    {
        static int tr = -1;
        if (tr < 0) tr = getenv("PEBBLE_MVTRACE") != NULL;
        if (tr) {
            double n2 = 0.0;
            uint32_t q;
            for (q = 0; q < rows; q++) n2 += (double)y[q] * y[q];
            debugf("T64TRACE,name=%s,bits=%u,rows=%u,ok=1,y0=%.6f,"
                   "y1=%.6f,y2=%.6f,norm=%.6f\n", e->name, e->bits,
                   rows, (double)y[0], (double)y[1], (double)y[2], n2);
        }
    }
#endif
    return true;
}

uint16_t pb_argmax(const float *logits, uint32_t n)
{
    uint32_t best = 0, i;
    for (i = 1; i < n; i++)
        if (logits[i] > logits[best])
            best = i;
    return (uint16_t)best;
}

/* ---- deterministic sampler (see pebble_core.h) ---- */

static uint32_t pb_xorshift32(uint32_t *x)
{
    uint32_t v = *x;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *x = v;
    return v;
}

/* exp(-i/16) in Q16 for i = 0..255, built by integer recurrence so every
 * platform gets the same table: K = round(exp(-1/16) * 2^30). */
#define PB_EXP_STEPS 256
static uint32_t pb_exp_q16[PB_EXP_STEPS];
static bool pb_exp_ready;

static void pb_exp_init(void)
{
    uint64_t w = (uint64_t)1 << 30;
    const uint64_t k = 1008690165ull;
    uint32_t i;
    for (i = 0; i < PB_EXP_STEPS; i++) {
        pb_exp_q16[i] = (uint32_t)(w >> 14);
        w = (w * k) >> 30;
    }
    pb_exp_ready = true;
}

void pb_sampler_init(pb_sampler *s, uint32_t seed, uint16_t top_k,
                     uint16_t temp_q8, uint16_t rep_q8, uint16_t window)
{
    memset(s, 0, sizeof *s);
    s->rng = seed ? seed : 0x2545F491u;
    s->top_k = top_k > PB_SAMPLE_MAX_K ? PB_SAMPLE_MAX_K : top_k;
    s->temp_q8 = temp_q8;
    s->rep_q8 = rep_q8 ? rep_q8 : 256u;
    s->window = window > PB_SAMPLE_WINDOW ? PB_SAMPLE_WINDOW : window;
    if (!pb_exp_ready)
        pb_exp_init();
}

void pb_sampler_clear(pb_sampler *s)
{
    s->n_recent = 0;
    s->head = 0;
}

void pb_sampler_push(pb_sampler *s, uint16_t token)
{
    if (!s->window)
        return;
    s->recent[s->head] = token;
    s->head = (uint16_t)((s->head + 1u) % s->window);
    if (s->n_recent < s->window)
        s->n_recent++;
}

uint16_t pb_sample(pb_sampler *s, float *logits, uint32_t n)
{
    uint32_t idx[PB_SAMPLE_MAX_K], wq[PB_SAMPLE_MAX_K];
    float val[PB_SAMPLE_MAX_K];
    uint32_t k, have = 0, i, j;

    /* 1. repetition penalty, once per distinct recent token (CTRL rule). */
    if (s->rep_q8 != 256u && s->n_recent) {
        const float pen = (float)s->rep_q8 * (1.0f / 256.0f);
        for (i = 0; i < s->n_recent; i++) {
            uint16_t t = s->recent[i];
            bool seen = false;
            for (j = 0; j < i; j++)
                if (s->recent[j] == t) { seen = true; break; }
            if (seen || t >= n)
                continue;
            logits[t] = logits[t] > 0.0f ? logits[t] / pen : logits[t] * pen;
        }
    }
    if (s->temp_q8 == 0u || s->top_k <= 1u)
        return pb_argmax(logits, n);

    /* 2. top-k by insertion, ties broken by lower index (stable, like argmax). */
    k = s->top_k;
    for (i = 0; i < n; i++) {
        float v = logits[i];
        if (have == k && !(v > val[have - 1u]))
            continue;
        j = have < k ? have++ : k - 1u;
        while (j > 0 && v > val[j - 1u]) {
            val[j] = val[j - 1u];
            idx[j] = idx[j - 1u];
            j--;
        }
        val[j] = v;
        idx[j] = i;
    }

    /* 3. temperature + integer exp table: weight = exp(-(max - v)/T). */
    {
        const float inv_t = 256.0f / (float)s->temp_q8;
        uint32_t total = 0, r;
        for (j = 0; j < have; j++) {
            float d = (val[0] - val[j]) * inv_t * 16.0f;   /* steps of 1/16 nat */
            uint32_t q = d >= (float)(PB_EXP_STEPS - 1) ? PB_EXP_STEPS - 1u
                                                       : (uint32_t)d;
            wq[j] = pb_exp_q16[q];
            total += wq[j];
        }
        /* Proportional draw (high word of rng * total): a tiny logit change
         * moves r by a tiny amount. `rng % total` re-rolled the pick whenever
         * total changed at all, so CPU and RSP text split on rounding. */
        r = (uint32_t)(((uint64_t)pb_xorshift32(&s->rng) * total) >> 32);
        for (j = 0; j < have; j++) {
            if (r < wq[j])
                return (uint16_t)idx[j];
            r -= wq[j];
        }
        return (uint16_t)idx[0];
    }
}
