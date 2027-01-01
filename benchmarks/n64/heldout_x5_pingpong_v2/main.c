#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <libcart/cart.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "e2e_core.h"
#include "hardware_telemetry.h"
#include "sc64aux.h"
#include "crash_recovery.h"
#include "../common/t64_status.h"
#include "sd_probe_geometry.h"
#include "sol5_video.h"
#include "heldout_x5_expected.h"

#ifndef T64_X5_REPS
#define T64_X5_REPS 3
#endif

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);

enum { DOT_BYTES = 65536, GUARD_BYTES = 64, X5_GROUPS = 2, LAYERS_PER_GROUP = 3,
       SD_READS_PER_TOKEN = 8, SD_LBA_MIN = 8192, SD_LBA_MAX = 524288,
       ROM_CART_BASE = 0x10000000u, ROM_CART_SIZE = 0x03fe0000u,
       SD_LBA_SPAN = SD_LBA_MAX - SD_LBA_MIN + 1 };
#define PI_REG_DOM1_LAT (*(volatile uint32_t *)0xA4600014u)
#define PI_REG_DOM1_PWD (*(volatile uint32_t *)0xA4600018u)
#define PI_REG_DOM1_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PI_REG_DOM1_RLS (*(volatile uint32_t *)0xA4600020u)

typedef struct {
    uint32_t rom_addr, file_bytes;
    uint32_t layer_off[LAYERS_PER_GROUP], layer_bytes[LAYERS_PER_GROUP], layer_buf_off[LAYERS_PER_GROUP];
} core_image;
typedef struct {
    e_model *model;
    uint8_t *buffer;
    core_image images[X5_GROUPS];
    unsigned active_group, pending_layer;
    unsigned prepare_visits, model_pass_index, token_rep;
    bool trace_decode_boundaries;
    const char *case_name;
    bool pending;
    uint32_t transfer_start;
    uint64_t pi_bytes, pi_window_ticks, pi_wait_ticks;
} stream_context;

static uint32_t scaled_overlay, kv_overlay;
static uint8_t *guard_mem;
static uint16_t *raw;
static uint8_t *core_buffer;
static e_model model;
static e_state state;
static uint32_t sd_prng = 0x5436F001u;
static uint8_t sd_buffer[T64_SD_SECTOR_SIZE] __attribute__((aligned(16)));
static unsigned heap_peak, heap_total, rdram_peak, rdram_global_peak, heap_samples;
static uint64_t sd_reads, sd_ticks, sd_checksum;
static stream_context stream;

/* USB-only progress (debugf); never the SRAM telemetry, and never inside the timed decode window. */
static void x5_progress(const char *name, unsigned rep, unsigned pass) {
    debugf("X5P,case=%s,rep=%u,pass=%u,ticks=%u,pi_wait_ticks=%llu,pi_bytes=%llu\n", name, rep, pass,
           (unsigned)TICKS_READ(), (unsigned long long)stream.pi_wait_ticks, (unsigned long long)stream.pi_bytes);
}
static uint32_t clock_read(void) { return TICKS_READ(); }
static void sample_heap(void) {
    heap_stats_t s; sys_get_heap_stats(&s); heap_samples++;
    unsigned accounted = (unsigned)get_memory_size() - (unsigned)s.total + (unsigned)s.used;
    if ((unsigned)s.used > heap_peak) heap_peak = (unsigned)s.used;
    if (accounted > rdram_peak) rdram_peak = accounted;
    if (accounted > rdram_global_peak) rdram_global_peak = accounted;
    heap_total = (unsigned)s.total;
}
static uint32_t phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }
static uint32_t rd32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static float rdf32be(const uint8_t *p) { uint32_t u = rd32be(p); float f; memcpy(&f, &u, 4); return f; }
static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

static inline void unpack_dots(const uint16_t *r, unsigned rows, int32_t *out) {
    for (unsigned i = 0; i < rows; i += 8) {
        const uint16_t *d = r + (i / 8) * 16;
        out[i + 0] = (int32_t)(((uint32_t)d[8] << 16) | d[0]);
        out[i + 1] = (int32_t)(((uint32_t)d[9] << 16) | d[1]);
        out[i + 2] = (int32_t)(((uint32_t)d[10] << 16) | d[2]);
        out[i + 3] = (int32_t)(((uint32_t)d[11] << 16) | d[3]);
        out[i + 4] = (int32_t)(((uint32_t)d[12] << 16) | d[4]);
        out[i + 5] = (int32_t)(((uint32_t)d[13] << 16) | d[5]);
        out[i + 6] = (int32_t)(((uint32_t)d[14] << 16) | d[6]);
        out[i + 7] = (int32_t)(((uint32_t)d[15] << 16) | d[7]);
    }
}
static bool guards_ok(void) {
    const uint8_t *p = UncachedAddr(guard_mem);
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (p[i] != 0xa5 || p[GUARD_BYTES + DOT_BYTES + i] != 0xa5) return false;
    return true;
}
static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) return false;
    data_cache_hit_writeback((void *)q->act, m->cols * sizeof(int16_t));
    data_cache_hit_writeback((void *)q->sums, (m->cols / 64) * sizeof(int32_t));
    rspq_write(scaled_overlay, 1, phys24(m->codes), phys24(q->act), phys24(raw), m->rows,
               phys24(m->scales), phys24(q->sums), m->cols / 64, 0);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 0, phys24(state.kc[l][h / 4]), phys24(qc + h * E_HD),
                   phys24(raw + h * E_CTX * 2), E_CTX);
    rspq_flush(); rspq_wait(); data_cache_hit_invalidate(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 1, phys24(state.vc[l][h / 4]), phys24(wc + h * E_CTX),
                   phys24(raw + h * E_HD * 2), E_CTX);
    rspq_flush(); rspq_wait(); data_cache_hit_invalidate(raw, E_NH * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_HD * 2, E_HD, dots + h * E_HD);
    return true;
}
static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; data_cache_hit_writeback((void *)p, n); }

/* Failure-path only: names the step that failed so a bad run is diagnosable from the USB log. */
#define X5_STEP_FAIL(step, fmt, ...) \
    t64_hwtelemetry_logf("ERROR,X5_STEP,step=%s," fmt "\n", step, ##__VA_ARGS__)

static bool file_info(const char *name, uint32_t *addr, uint32_t *size) {
    int n = dfs_rom_size(name); uint32_t a = dfs_rom_addr(name);
    if (n <= 0 || !a) return false;
    *addr = a; *size = (uint32_t)n; return true;
}
static bool load_asset(const char *name, void **out, size_t *bytes) {
    uint32_t addr, size;
    if (!file_info(name, &addr, &size)) return false;
    uint8_t *buf = memalign(64, align64(size));
    if (!buf) return false;
    size_t done = 0;
    while (done < size) {
        uint32_t source = addr + (uint32_t)done;
        size_t chunk = 65536u - (source & 0xffffu);
        if (chunk > size - done) chunk = size - done;
        dma_read(buf + done, source, chunk);
        done += chunk;
    }
    data_cache_hit_invalidate(buf, align64(size));
    *out = buf; *bytes = size; return true;
}
static bool load_core_directory(const char *name, core_image *image) {
    uint8_t hdr[64] __attribute__((aligned(16)));
    memset(image, 0, sizeof(*image));
    uint32_t rom_alias = dfs_rom_addr(name);
    int file_size = dfs_rom_size(name);
    if (!rom_alias || file_size < (int)sizeof(hdr)) {
        X5_STEP_FAIL("core_dir_lookup", "name=%s,rom_alias=%08x,file_size=%d", name, (unsigned)rom_alias, file_size);
        return false;
    }
    /* DragonFS returns a KSEG1 alias. Async PI DMA needs the physical ROM address. */
    image->rom_addr = rom_alias & 0x1fffffffu;
    image->file_bytes = (uint32_t)file_size;
    if (image->rom_addr < ROM_CART_BASE ||
        (uint64_t)image->rom_addr + image->file_bytes > ROM_CART_BASE + ROM_CART_SIZE ||
        (uint64_t)image->rom_addr + image->file_bytes > 0x20000000u) {
        X5_STEP_FAIL("core_dir_range", "name=%s,rom_addr=%08x,file_bytes=%u", name, (unsigned)image->rom_addr, (unsigned)image->file_bytes);
        return false;
    }
    /* dma_read does not maintain the D-cache: drop the stack lines before and after, or the CPU reads stale bytes. */
    data_cache_hit_writeback_invalidate(hdr, sizeof(hdr));
    dma_read(hdr, image->rom_addr, sizeof(hdr));
    data_cache_hit_invalidate(hdr, sizeof(hdr));
    if (memcmp(hdr, "T64X5G01", 8) || rd32be(hdr + 8) != LAYERS_PER_GROUP) {
        X5_STEP_FAIL("core_dir_header", "name=%s,layers=%u", name, (unsigned)rd32be(hdr + 8));
        return false;
    }
    for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l) {
        image->layer_off[l] = rd32be(hdr + 16 + l * 8);
        image->layer_bytes[l] = rd32be(hdr + 20 + l * 8);
        if (!image->layer_bytes[l] || image->layer_off[l] + image->layer_bytes[l] > image->file_bytes ||
            (image->layer_off[l] & 63u) || (image->layer_bytes[l] & 63u)) {
            X5_STEP_FAIL("core_dir_layer", "name=%s,layer=%u,off=%u,bytes=%u,file_bytes=%u", name, l,
                         (unsigned)image->layer_off[l], (unsigned)image->layer_bytes[l], (unsigned)image->file_bytes);
            return false;
        }
        image->layer_buf_off[l] = l ? image->layer_buf_off[l - 1] + image->layer_bytes[l - 1] : 0;
    }
    return true;
}
static bool read_resident_x5(e_model *m, const uint8_t *b, size_t n) {
    if (n < 64 || memcmp(b, "T64X5R01", 8) || rd32be(b + 8) != 5) {
        X5_STEP_FAIL("resident_header", "n=%u,count=%u", (unsigned)n, n >= 12 ? (unsigned)rd32be(b + 8) : 0u);
        return false;
    }
    uint32_t off[5], sz[5];
    for (unsigned i = 0; i < 5; ++i) {
        off[i] = rd32be(b + 16 + i * 8); sz[i] = rd32be(b + 20 + i * 8);
        if ((uint64_t)off[i] + sz[i] > n || (off[i] & 63u)) {
            X5_STEP_FAIL("resident_section", "i=%u,off=%u,size=%u,n=%u", i, (unsigned)off[i], (unsigned)sz[i], (unsigned)n);
            return false;
        }
    }
    if (sz[0] != E_VOCAB * E_D / 2 || sz[1] != E_VOCAB * E_D / 256 ||
        sz[2] != E_D * 4 || sz[3] != E_CTX * 32 * 4 || sz[4] != E_CTX * 32 * 4) {
        X5_STEP_FAIL("resident_sizes", "s0=%u,s1=%u,s2=%u,s3=%u,s4=%u", (unsigned)sz[0], (unsigned)sz[1],
                     (unsigned)sz[2], (unsigned)sz[3], (unsigned)sz[4]);
        return false;
    }
    m->n_layers = 6; m->n_groups = 2;
    m->loops_per_group[0] = 2; m->loops_per_group[1] = 2; m->is_streamed = true;
    m->emb.rows = E_VOCAB; m->emb.cols = E_D; m->emb.codes = b + off[0]; m->emb.scales = b + off[1];
    for (unsigned i = 0; i < E_D; ++i) m->final_norm[i] = rdf32be(b + off[2] + i * 4);
    for (unsigned i = 0; i < E_CTX * 32; ++i) {
        ((float *)m->rope_cos)[i] = rdf32be(b + off[3] + i * 4);
        ((float *)m->rope_sin)[i] = rdf32be(b + off[4] + i * 4);
    }
    return true;
}
static bool map_stream_layer(e_model *m, unsigned group, unsigned local_layer) {
    unsigned global_layer = group * LAYERS_PER_GROUP + local_layer;
    const uint8_t *p = core_buffer + stream.images[group].layer_buf_off[local_layer];
    static const unsigned rows[E_NMAT] = {512, 128, 128, 512, E_F, E_F, 512};
    static const unsigned cols[E_NMAT] = {512, 512, 512, 512, 512, 512, E_F};
    const uint8_t *q = p;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        e_mat *w = &m->w[global_layer][k]; w->rows = rows[k]; w->cols = cols[k];
        w->codes = q; q += rows[k] * cols[k] / 2;
        q = p + align64((size_t)(q - p));
        w->scales = q; q += rows[k] * cols[k] / 256;
        q = p + align64((size_t)(q - p));
    }
    for (unsigned d = 0; d < E_D; ++d) m->attn_norm[global_layer][d] = rdf32be(q + 4 * d);
    q = p + align64((size_t)(q - p) + E_D * 4);
    for (unsigned d = 0; d < E_D; ++d) m->ffn_norm[global_layer][d] = rdf32be(q + 4 * d);
    q = p + align64((size_t)(q - p) + E_D * 4);
    unsigned step_base = group * 6 + local_layer;
    for (unsigned r = 0; r < 2; ++r) {
        for (unsigned d = 0; d < E_D; ++d)
            m->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(q + 4 * d);
        q += E_D * 4;
        q = p + align64((size_t)(q - p));
    }
    size_t expected_end = stream.images[group].layer_bytes[local_layer];
    size_t record_end = (size_t)(q - p);
    bool ok = record_end <= expected_end && (expected_end - record_end) < 64;
    if (!ok) X5_STEP_FAIL("map_layer_size", "group=%u,layer=%u,record_end=%u,expected_end=%u", group, local_layer,
                          (unsigned)record_end, (unsigned)expected_end);
    return ok;
}
static bool start_layer_dma(unsigned layer) {
    core_image *im = &stream.images[stream.active_group];
    uint32_t bytes = im->layer_bytes[layer];
    uint8_t *dst = core_buffer + im->layer_buf_off[layer];
    data_cache_hit_writeback_invalidate(dst, bytes);
    stream.pending_layer = layer; stream.transfer_start = TICKS_READ();
    dma_read_async(dst, im->rom_addr + im->layer_off[layer], bytes);
    stream.pending = true; stream.pi_bytes += bytes;
    return true;
}
static bool stream_group(void *ctx, e_model *m, unsigned group) {
    stream_context *s = ctx;
    (void)m;
    if (s != &stream || group >= X5_GROUPS || s->pending) {
        X5_STEP_FAIL("stream_group", "group=%u,ctx_ok=%u,pending=%u,pending_layer=%u,prepare_visits=%u,pass=%u",
                     group, (unsigned)(s == &stream), (unsigned)s->pending, s->pending_layer, s->prepare_visits,
                     s->model_pass_index);
        return false;
    }
    s->active_group = group;
    s->prepare_visits = 0;
    return start_layer_dma(0);
}
static bool stream_prepare_layer(void *ctx, e_model *m, unsigned group, unsigned layer) {
    stream_context *s = ctx;
    if (group != stream.active_group || layer >= LAYERS_PER_GROUP) {
        X5_STEP_FAIL("prepare_group_layer", "group=%u,layer=%u,active_group=%u,prepare_visits=%u,pending=%u,pending_layer=%u,pass=%u",
                     group, layer, stream.active_group, s->prepare_visits, (unsigned)s->pending, s->pending_layer, s->model_pass_index);
        return false;
    }
    unsigned pass = s->prepare_visits / LAYERS_PER_GROUP;
    unsigned expected_layer = s->prepare_visits % LAYERS_PER_GROUP;
    if (layer != expected_layer || pass > 1) {
        X5_STEP_FAIL("prepare_order", "group=%u,layer=%u,expected_layer=%u,loop=%u,prepare_visits=%u,pending=%u,pending_layer=%u,pass=%u",
                     group, layer, expected_layer, pass, s->prepare_visits, (unsigned)s->pending, s->pending_layer, s->model_pass_index);
        return false;
    }
    s->prepare_visits++;
    uint32_t transfer_ticks = 0, wait_ticks = 0;
    bool loaded = false;
    if (pass == 0) {
        if (!s->pending || s->pending_layer != layer) {
            X5_STEP_FAIL("prepare_pending", "group=%u,layer=%u,pending=%u,pending_layer=%u,prepare_visits=%u,pass=%u",
                         group, layer, (unsigned)s->pending, s->pending_layer, s->prepare_visits, s->model_pass_index);
            return false;
        }
        uint32_t wait_start = TICKS_READ(); dma_wait();
        uint32_t end = TICKS_READ();
        wait_ticks = end - wait_start;
        transfer_ticks = end - s->transfer_start;
        s->pi_wait_ticks += wait_ticks;
        s->pi_window_ticks += transfer_ticks;
        s->pending = false;
        data_cache_hit_invalidate(core_buffer + s->images[group].layer_buf_off[layer],
                                  s->images[group].layer_bytes[layer]);
        if (!map_stream_layer(m, group, layer)) {
            X5_STEP_FAIL("prepare_map", "group=%u,layer=%u,pass=%u", group, layer, s->model_pass_index);
            return false;
        }
        loaded = true;
        if (layer + 1 < LAYERS_PER_GROUP && !start_layer_dma(layer + 1)) {
            X5_STEP_FAIL("prepare_next_dma", "group=%u,layer=%u,pass=%u", group, layer, s->model_pass_index);
            return false;
        }
    } else if (s->pending) {
        X5_STEP_FAIL("prepare_reuse_pending", "group=%u,layer=%u,loop=%u,pending_layer=%u,prepare_visits=%u,pass=%u",
                     group, layer, pass, s->pending_layer, s->prepare_visits, s->model_pass_index);
        return false;
    }
    if (s->trace_decode_boundaries) {
        t64_hwtelemetry_logf("T64BENCH,X5_LAYER_BOUNDARY,case=%s,rep=%u,token=%u,group=%u,pass=%u,layer=%u,cold_group_start=%u,loaded=%u,reused=%u,pi_transfer_ticks=%u,wait_ticks=%u\n",
            s->case_name, s->token_rep, s->model_pass_index, group, pass, layer,
            (unsigned)(pass == 0 && layer == 0), (unsigned)loaded, (unsigned)!loaded,
            transfer_ticks, wait_ticks);
    }
    return true;
}
static e_backend rsp_backend = {
    .ctx = &stream, .gemv = rsp_gemv, .key_dots = rsp_key, .value_dots = rsp_val,
    .sync_out = rsp_sync, .stream_group = stream_group,
    .prepare_layer = stream_prepare_layer,
};

static uint32_t prng_next(void) { sd_prng = sd_prng * 1664525u + 1013904223u; return sd_prng; }
static uint32_t random_lba(void) {
    uint64_t accepted = (UINT64_C(1) << 32) - ((UINT64_C(1) << 32) % SD_LBA_SPAN);
    uint32_t v; do { v = prng_next(); } while ((uint64_t)v >= accepted);
    return SD_LBA_MIN + v % SD_LBA_SPAN;
}
static bool sd_guard_and_geometry(void) {
    int cart_rc = cart_init();
    if (cart_rc != 0 || cart_type != CART_SC) {
        t64_hwtelemetry_logf("ERROR,X5_SD_CART_INIT,rc=%d,type=%d\n", cart_rc, cart_type);
        return false;
    }
    int card_rc = cart_card_init();
    if (card_rc != 0) {
        t64_hwtelemetry_logf("ERROR,X5_SD_CARD_INIT,rc=%d\n", card_rc);
        return false;
    }
    if (cart_card_rd_dram(sd_buffer, 0u, 1u) != 0) {
        X5_STEP_FAIL("sd_lba0_read", "lba=0");
        return false;
    }
    t64_sd_geometry_t g;
    if (!t64_sd_geometry_from_sector0(sd_buffer, SD_LBA_MIN, SD_LBA_MAX, &g)) {
        X5_STEP_FAIL("sd_geometry", "lba_min=%u,lba_max=%u", (unsigned)SD_LBA_MIN, (unsigned)SD_LBA_MAX);
        return false;
    }
    t64_hwtelemetry_logf("T64BENCH,X5_SD_GEOMETRY,layout=%u,first_lba=%u,last_lba=%u,declared_sectors=%u,read_only=1\n",
        g.layout, g.partition_first_lba, g.partition_last_lba, g.declared_sectors);
    return true;
}
static bool sd_reads_at_token_start(unsigned token_index) {
    for (unsigned i = 0; i < SD_READS_PER_TOKEN; ++i) {
        uint32_t t0 = TICKS_READ(); uint32_t lba = random_lba();
        int rc = cart_card_rd_dram(sd_buffer, lba, 1u);
        uint32_t dt = TICKS_READ() - t0;
        if (rc != 0) {
            t64_hwtelemetry_logf("ERROR,X5_SD_READ,token=%u,read=%u,lba=%u,rc=%d\n", token_index, i, lba, rc);
            return false;
        }
        sd_ticks += dt; sd_reads++;
        sd_checksum = e_crc32((uint32_t)sd_checksum, sd_buffer, sizeof(sd_buffer));
    }
    return true;
}
static void log_stages(const char *case_name, unsigned rep, unsigned tokens, const uint64_t *ticks, uint64_t total) {
    char line[512]; int n = snprintf(line, sizeof line, "case=%s,rep=%u,scope=decode,tokens=%u", case_name, rep, tokens);
    for (unsigned i = 0; i < S_NSTAGE; ++i)
        n += snprintf(line + n, sizeof line - n, ",%s=%llu", e_stage_names[i], (unsigned long long)ticks[i]);
    t64_hwtelemetry_logf("T64BENCH,E2E_STAGES,%s\n", line);
    uint64_t sum = 0; for (unsigned i = 0; i < S_NSTAGE; ++i) sum += ticks[i];
    t64_hwtelemetry_logf("T64BENCH,SOL5_ACCOUNT,case=%s,rep=%u,tokens=%u,total_ticks=%llu,stage_ticks=%llu,unattributed_ticks=%llu\n",
        case_name, rep, tokens, (unsigned long long)total, (unsigned long long)sum, (unsigned long long)(total - sum));
}
static bool run_case(const char *name, unsigned rep, bool streamed, bool do_sd, const uint8_t *prompt_ids,
                     unsigned prompt_len, unsigned gen, const unsigned *expected_ids, const uint32_t *expected_crc) {
    void *blob = NULL, *resident = NULL; size_t blob_n = 0, resident_n = 0;
    heap_peak = rdram_peak = heap_samples = 0;
    stream.pi_bytes = stream.pi_window_ticks = stream.pi_wait_ticks = 0;
    sd_reads = sd_ticks = sd_checksum = 0;
    stream.pending = false; stream.trace_decode_boundaries = false;
    if (!streamed) {
        if (!load_asset("weights.bin", &blob, &blob_n) || !e_model_load(&model, blob, blob_n)) {
            X5_STEP_FAIL("load_weights", "case=%s,rep=%u,blob_n=%u", name, rep, (unsigned)blob_n);
            goto fail;
        }
    } else {
        if (!load_asset("x5_resident.bin", &resident, &resident_n)) {
            X5_STEP_FAIL("load_resident", "case=%s,rep=%u", name, rep);
            goto fail;
        }
        if (!read_resident_x5(&model, resident, resident_n)) goto fail;
        if (!load_core_directory("x5_core_a.bin", &stream.images[0]) ||
            !load_core_directory("x5_core_b.bin", &stream.images[1])) goto fail;
        unsigned max_bytes = stream.images[0].file_bytes > stream.images[1].file_bytes ?
            stream.images[0].file_bytes : stream.images[1].file_bytes;
        core_buffer = memalign(64, align64(max_bytes));
        if (!core_buffer) {
            X5_STEP_FAIL("core_buffer_alloc", "case=%s,rep=%u,bytes=%u", name, rep, max_bytes);
            goto fail;
        }
        stream.buffer = core_buffer;
    }
    sample_heap();
    if (model.n_groups != (streamed ? 2u : 1u) || model.loops_per_group[0] != (streamed ? 2u : 4u)) {
        X5_STEP_FAIL("model_shape", "case=%s,rep=%u,n_groups=%u,loops0=%u", name, rep, (unsigned)model.n_groups,
                     (unsigned)model.loops_per_group[0]);
        goto fail;
    }
    e_state_reset(&state); state.clock = clock_read;
    data_cache_hit_writeback(state.kc, sizeof(state.kc)); data_cache_hit_writeback(state.vc, sizeof(state.vc));
    unsigned traffic_steps = 0;
    for (unsigned i = 0; i + 1 < prompt_len; ++i) {
        if (do_sd && !sd_reads_at_token_start(i)) {
            X5_STEP_FAIL("prefill_sd", "case=%s,rep=%u,i=%u", name, rep, i);
            goto fail;
        }
        stream.model_pass_index = traffic_steps;
        int prefill_rc = e_step(&model, &state, &rsp_backend, ((unsigned)prompt_ids[2*i] << 8) | prompt_ids[2*i+1], false);
        if (prefill_rc < 0) {
            X5_STEP_FAIL("prefill_e_step", "case=%s,rep=%u,i=%u,rc=%d,pass=%u,active_group=%u,prepare_visits=%u,pending=%u,pending_layer=%u",
                         name, rep, i, prefill_rc, traffic_steps, stream.active_group, stream.prepare_visits,
                         (unsigned)stream.pending, stream.pending_layer);
            goto fail;
        }
        traffic_steps++;
        if ((i + 1) % 16 == 0) x5_progress(name, rep, i + 1);
        sample_heap(); sc64aux_poll();
        if (sc64aux_halted()) { X5_STEP_FAIL("prefill_aux_halted", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
    }
    unsigned token = ((unsigned)prompt_ids[2*(prompt_len-1)] << 8) | prompt_ids[2*(prompt_len-1)+1];
    memset(state.ticks, 0, sizeof(state.ticks));
    for (unsigned j = 0; j < gen; ++j) {
        uint32_t t0 = TICKS_READ();
        if (do_sd && !sd_reads_at_token_start(prompt_len - 1 + j)) {
            X5_STEP_FAIL("decode_sd", "case=%s,rep=%u,j=%u", name, rep, j);
            goto fail;
        }
        uint32_t compute_start = TICKS_READ();
        stream.model_pass_index = traffic_steps; stream.trace_decode_boundaries = streamed;
        int id = e_step(&model, &state, &rsp_backend, token, true);
        uint32_t compute_end = TICKS_READ(); stream.trace_decode_boundaries = false;
        uint32_t t1 = TICKS_READ();
        uint32_t crc = e_crc32_be_floats(state.logits, E_VOCAB), dt = t1 - t0;
        if (id < 0 || (unsigned)id != expected_ids[j] || crc != expected_crc[j]) {
            X5_STEP_FAIL("decode_mismatch", "case=%s,rep=%u,j=%u,id=%d,expected_id=%u,crc=%08x,expected_crc=%08x,pass=%u",
                         name, rep, j, id, expected_ids[j], (unsigned)crc, (unsigned)expected_crc[j], traffic_steps);
            goto fail;
        }
        uint32_t compute_ticks = compute_end - compute_start;
        traffic_steps++;
        t64_hwtelemetry_logf("T64BENCH,E2E_TOK,case=%s,rep=%u,i=%u,id=%d,crc=%08x,start=%u,end=%u,ticks=%u,compute_ticks=%u,ctx=%u\n",
            name, rep, j, id, crc, t0, t1, dt, compute_ticks, state.pos);
        log_stages(name, rep, 1, state.ticks, compute_ticks);
        x5_progress(name, rep, traffic_steps);
        token = (unsigned)id; sample_heap(); sc64aux_poll();
        if (sc64aux_halted()) { X5_STEP_FAIL("decode_aux_halted", "case=%s,rep=%u,j=%u", name, rep, j); goto fail; }
    }
    if (stream.pending) { dma_wait(); stream.pending = false; }
    t64_hwtelemetry_logf("T64BENCH,X5_CASE_IO,case=%s,rep=%u,traffic_steps=%u,pi_bytes=%llu,pi_window_ticks=%llu,pi_wait_ticks=%llu,sd_reads=%llu,sd_ticks=%llu,sd_checksum=%08x,rdram_highwater_bytes=%u,ticks_per_sec=%u\n",
        name, rep, traffic_steps, (unsigned long long)stream.pi_bytes, (unsigned long long)stream.pi_window_ticks,
        (unsigned long long)stream.pi_wait_ticks, (unsigned long long)sd_reads, (unsigned long long)sd_ticks,
        (unsigned)sd_checksum, rdram_peak, (unsigned)TICKS_PER_SECOND);
    if (!guards_ok()) { X5_STEP_FAIL("case_guards", "case=%s,rep=%u", name, rep); goto fail; }
    if (blob) { free(blob); blob = NULL; }
    if (resident) { free(resident); resident = NULL; }
    if (core_buffer) { free(core_buffer); core_buffer = NULL; stream.buffer = NULL; }
    return true;
fail:
    if (stream.pending) { dma_wait(); stream.pending = false; }
    if (blob) free(blob);
    if (resident) free(resident);
    if (core_buffer) { free(core_buffer); core_buffer = NULL; stream.buffer = NULL; }
    t64_hwtelemetry_logf("ERROR,X5_CASE,case=%s,rep=%u\n", name, rep);
    return false;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("heldout_x5_pingpong_v2", "");
    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init(); sol5_video_init();
    t64_hwtelemetry_logf("META,schema=heldout_x5_pingpong_v2\n");
    t64_hwtelemetry_logf("T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals\n");
    t64_hwtelemetry_logf("T64BENCH,X5_SOL5_PROFILE,library=video_cached_wait_build1,gemv_overlay=scaled_gemv_cached_wait,batch_linears=0,swiglu_execution=prepared_cpu,profile_core=1\n");
    t64_hwtelemetry_logf("T64BENCH,X5_CONTRACT,context=128,prompt_tokens=128,generated_tokens=1,kv_cache_layers=6,group_a_loops=2,group_b_loops=2,ffn=1024\n");
    if (get_memory_size() != 8388608 || dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) goto failed;
    if (!t64_pwd0_arm()) goto failed;
    PI_REG_DOM1_LAT = 40; PI_REG_DOM1_PWD = 0; PI_REG_DOM1_PGS = 15; PI_REG_DOM1_RLS = 0;
    if (PI_REG_DOM1_LAT != 40 || PI_REG_DOM1_PWD != 0 || PI_REG_DOM1_PGS != 15 || PI_REG_DOM1_RLS != 0) goto failed;
    t64_hwtelemetry_logf("T64BENCH,X5_PI,lat=%u,pwd=%u,pgs=%u,rls=%u\n",PI_REG_DOM1_LAT,PI_REG_DOM1_PWD,PI_REG_DOM1_PGS,PI_REG_DOM1_RLS);
    void *prompts = NULL; size_t prompts_n = 0;
    if (!load_asset("prompts.bin", &prompts, &prompts_n) || prompts_n < 24 || memcmp(prompts,"T64PRM01",8) ||
        rd32be((uint8_t*)prompts+8) != 1 || rd32be((uint8_t*)prompts+12) != 1 || !sd_guard_and_geometry()) goto failed;
    uint8_t *pb = prompts; unsigned prompt_len = rd32be(pb+16); if (prompt_len != 128 || prompts_n < 20 + 2*prompt_len) goto failed;
    const uint8_t *ids = pb+20; rspq_init(); scaled_overlay = rspq_overlay_register(&rsp_scaled_i4); kv_overlay = rspq_overlay_register(&rsp_attention_kv);
    guard_mem = memalign(64,DOT_BYTES+2*GUARD_BYTES);
    if (!guard_mem) goto failed;
    raw = (uint16_t*)(guard_mem+GUARD_BYTES);
    memset(guard_mem,0xa5,DOT_BYTES+2*GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem,DOT_BYTES+2*GUARD_BYTES);
    wait_ms(5000); sample_heap();
    static const char *cases[3] = {"ctrl_resident","x5_pingpong","x5_pingpong_sd8"};
    static const bool streamed[3] = {false,true,true}, sd[3] = {false,false,true};
    for (unsigned rep = 0; rep < T64_X5_REPS; ++rep) for (unsigned c = 0; c < 3; ++c) {
        sol5_video_progress(c+1,rep+1,T64_X5_REPS);
        t64_hwtelemetry_logf("T64BENCH,X5_CASE_START,case=%s,rep=%u\n",cases[c],rep);
        debugf("X5P,case=%s,rep=%u,phase=start,ticks=%u\n",cases[c],rep,(unsigned)TICKS_READ());
        /* The build-time CPU oracle supplies one token ID and full-vector CRC per case. */
        char key[64]; snprintf(key,sizeof key,"%s",cases[c]);
        unsigned expected_id = 0; uint32_t expected_crc = 0;
        /* Expected values are embedded by the builder in x5_expected.h. */
        if (!heldout_expected(key, rep, &expected_id, &expected_crc)) goto failed;
        unsigned expected_token[1] = {expected_id};
        uint32_t expected_crcs[1] = {expected_crc};
        stream.case_name = cases[c]; stream.token_rep = rep;
        if (!run_case(cases[c],rep,streamed[c],sd[c],ids,prompt_len,1,expected_token,expected_crcs)) goto failed;
        debugf("X5P,case=%s,rep=%u,phase=end,ticks=%u\n",cases[c],rep,(unsigned)TICKS_READ());
        sc64aux_poll(); if (sc64aux_halted()) goto failed;
    }
    sample_heap();
    sol5_video_log(); sol5_video_finish(true);
    t64_hwtelemetry_logf("T64BENCH,X5_FINAL,rdram_highwater_bytes=%u,heap_peak_used_bytes=%u,heap_total_bytes=%u,samples=%u,guards=%u\n",
        rdram_global_peak,heap_peak,heap_total,heap_samples,guards_ok());
    t64_hwtelemetry_logf("STATUS,heldout_x5_pingpong,passed\nT64BENCH,HELDOUT_X5_DONE,1\n");
    t64_hwtelemetry_flush(true); for (;;) { sc64aux_poll(); wait_ms(10); }
failed:
    sol5_video_finish(false);
    t64_hwtelemetry_logf("ERROR,heldout_x5_pingpong,failure\nSTATUS,heldout_x5_pingpong,failed\n");
    t64_hwtelemetry_flush(false); for (;;) { sc64aux_poll(); wait_ms(10); }
    return 1;
}
