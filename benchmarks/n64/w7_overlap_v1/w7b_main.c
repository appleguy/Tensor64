/* W7 ROM B: PI/RDRAM overlap. Case 1 is the unchanged X5 v3 ring ("RING"); case 2 (P5) issues the next PI DMA from the
 * PI-completion interrupt; then P4, a synthetic RSP / CPU / PI contention matrix. Same cached_wait GEMV overlay, D-cache
 * handling, 127 prefill + 1 decode protocol and ring slot rule as X5 v3. */
#include <libcart/cart.h>
#include "w7_common.h"
#include "../kernels/t64_kernels.h"
#include "crash_recovery.h"
#include "sol5_video.h"
#include "w7_chain.h"
#include "w7b_expected.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);

enum { X5_GROUPS = 3, LAYERS_PER_GROUP = 2, LOOPS_PER_GROUP = 2,
       LOADS_PER_STEP = X5_GROUPS * LAYERS_PER_GROUP, PASSES_PER_STEP = LOADS_PER_STEP * LOOPS_PER_GROUP,
       N_CASES = 2, ROM_CART_BASE = 0x10000000u, ROM_CART_SIZE = 0x03fe0000u };

typedef enum { POL_RING, POL_RING_IRQ } sched_policy;
typedef struct { const char *name, *policy_name; sched_policy policy; } case_cfg;
static const case_cfg CASES[N_CASES] = {
    {"x5g3_ring_cr", "ring", POL_RING},
    {"p5_ring_irq", "ring_irq", POL_RING_IRQ},
};

typedef struct {
    uint32_t rom_addr, file_bytes;
    uint32_t layer_off[LAYERS_PER_GROUP], layer_bytes[LAYERS_PER_GROUP];
} core_image;
typedef struct { uint32_t pre_ticks, transfer_ticks, wait_ticks, post_ticks; } load_info;
typedef struct {
    uint8_t group, pass, layer, cold, loaded;
    uint32_t transfer_ticks, wait_ticks, pre_ticks, post_ticks, map_ticks;
} boundary_rec;
typedef struct {
    uint8_t *buffer;
    core_image images[X5_GROUPS];
    sched_policy policy;
    size_t slot_bytes, cpu_off;
    ring_sched ring;                       /* RING control only; P5 uses chain.ring */
    unsigned active_group, prepare_visits, model_pass_index, token_rep;
    uint64_t next_load, finalized, total_loads, pending_k;
    bool pending, trace_decode_boundaries;
    unsigned in_flight, max_in_flight;
    uint32_t transfer_start;
    uint32_t pi_reset_at_issue;
    load_info info[RING_SLOTS];
    boundary_rec bnd[PASSES_PER_STEP]; unsigned nbnd;
    const char *case_name;
    uint64_t pi_bytes, pi_window_ticks, pi_wait_ticks, pre_ticks, post_ticks, map_ticks, transfers, polls_issued;
    uint64_t kernel_cache_ticks;
} stream_context;

static uint32_t scaled_overlay, kv_overlay;
static uint8_t *guard_mem;
static uint16_t *raw;
static uint8_t *core_buffer;
static e_model model;
static e_state state;
static unsigned heap_peak, heap_total, rdram_peak, rdram_global_peak, heap_samples;
static stream_context stream;
static w7_chain chain;                      /* P5 */
static volatile uint32_t p5_active;

/* Keep compute-side cache work separate from the PI fence invalidation totals below. */
static inline void kernel_cache_wb(const void *p, size_t n) {
    uint32_t t = TICKS_READ(); data_cache_hit_writeback((void *)p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
}
static inline void kernel_cache_inv(void *p, size_t n) {
    uint32_t t = TICKS_READ(); data_cache_hit_invalidate(p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
}
static inline void kernel_cache_wbi(void *p, size_t n) {
    uint32_t t = TICKS_READ(); data_cache_hit_writeback_invalidate(p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
}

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
static bool guards_ok(void) {
    const uint8_t *p = UncachedAddr(guard_mem);
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (p[i] != 0xa5 || p[GUARD_BYTES + DOT_BYTES + i] != 0xa5) return false;
    return true;
}
static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) return false;
    kernel_cache_wb(q->act, m->cols * sizeof(int16_t));
    kernel_cache_wb(q->sums, (m->cols / 64) * sizeof(int32_t));
    rspq_write(scaled_overlay, 1, w7_phys24(m->codes), w7_phys24(q->act), w7_phys24(raw), m->rows,
               w7_phys24(m->scales), w7_phys24(q->sums), m->cols / 64, 0);
    rspq_flush(); rspq_wait();
    kernel_cache_inv(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 0, w7_phys24(state.kc[l][h / 4]), w7_phys24(qc + h * E_HD),
                   w7_phys24(raw + h * E_CTX * 2), E_CTX);
    rspq_flush(); rspq_wait(); kernel_cache_inv(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 1, w7_phys24(state.vc[l][h / 4]), w7_phys24(wc + h * E_CTX),
                   w7_phys24(raw + h * E_HD * 2), E_CTX);
    rspq_flush(); rspq_wait(); kernel_cache_inv(raw, E_NH * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_HD * 2, E_HD, dots + h * E_HD);
    return true;
}
static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; kernel_cache_wb(p, n); }

static bool file_info(const char *name, uint32_t *addr, uint32_t *size) {
    int n = dfs_rom_size(name); uint32_t a = dfs_rom_addr(name);
    if (n <= 0 || !a) return false;
    *addr = a; *size = (uint32_t)n; return true;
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
    kernel_cache_wbi(hdr, sizeof(hdr));
    dma_read(hdr, image->rom_addr, sizeof(hdr));
    kernel_cache_inv(hdr, sizeof(hdr));
    if (memcmp(hdr, "T64X5G02", 8) || rd32be(hdr + 8) != LAYERS_PER_GROUP) {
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
    m->n_layers = X5_GROUPS * LAYERS_PER_GROUP; m->n_groups = X5_GROUPS;
    for (unsigned g = 0; g < X5_GROUPS; ++g) m->loops_per_group[g] = LOOPS_PER_GROUP;
    m->is_streamed = true;
    m->emb.rows = E_VOCAB; m->emb.cols = E_D; m->emb.codes = b + off[0]; m->emb.scales = b + off[1];
    for (unsigned i = 0; i < E_D; ++i) m->final_norm[i] = rdf32be(b + off[2] + i * 4);
    for (unsigned i = 0; i < E_CTX * 32; ++i) {
        ((float *)m->rope_cos)[i] = rdf32be(b + off[3] + i * 4);
        ((float *)m->rope_sin)[i] = rdf32be(b + off[4] + i * 4);
    }
    return true;
}

static const unsigned MAT_ROWS[E_NMAT] = {512, 128, 128, 512, E_F, E_F, 512};
static const unsigned MAT_COLS[E_NMAT] = {512, 512, 512, 512, 512, 512, E_F};
/* Offset of the first CPU-read byte in a layer record: the norms and step embeds follow the 7 matrices' codes+scales.
 * Everything before it is read only by the RSP (via e_mat codes/scales), never by the CPU. */
static size_t layer_cpu_off(void) {
    size_t o = 0;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        o = align64(o + (size_t)MAT_ROWS[k] * MAT_COLS[k] / 2);
        o = align64(o + (size_t)MAT_ROWS[k] * MAT_COLS[k] / 256);
    }
    return o;
}
/* CPU reads of slot memory (audited): attn_norm, ffn_norm and the two step embeds, read here as big-endian floats.
 * Matrix codes/scales are only passed to the RSP; the embedding/head is resident, not in a slot. */
static bool map_stream_layer(e_model *m, unsigned group, unsigned local_layer, const uint8_t *p, size_t layer_bytes) {
    unsigned global_layer = group * LAYERS_PER_GROUP + local_layer;
    const uint8_t *q = p;
    for (unsigned k = 0; k < E_NMAT; ++k) {
        e_mat *w = &m->w[global_layer][k]; w->rows = MAT_ROWS[k]; w->cols = MAT_COLS[k];
        w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] / 2;
        q = p + align64((size_t)(q - p));
        w->scales = q; q += MAT_ROWS[k] * MAT_COLS[k] / 256;
        q = p + align64((size_t)(q - p));
    }
    for (unsigned d = 0; d < E_D; ++d) m->attn_norm[global_layer][d] = rdf32be(q + 4 * d);
    q = p + align64((size_t)(q - p) + E_D * 4);
    for (unsigned d = 0; d < E_D; ++d) m->ffn_norm[global_layer][d] = rdf32be(q + 4 * d);
    q = p + align64((size_t)(q - p) + E_D * 4);
    unsigned step_base = group * LOOPS_PER_GROUP * LAYERS_PER_GROUP + local_layer;
    for (unsigned r = 0; r < LOOPS_PER_GROUP; ++r) {
        for (unsigned d = 0; d < E_D; ++d)
            m->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(q + 4 * d);
        q += E_D * 4;
        q = p + align64((size_t)(q - p));
    }
    size_t record_end = (size_t)(q - p);
    bool ok = record_end <= layer_bytes && (layer_bytes - record_end) < 64;
    if (!ok) X5_STEP_FAIL("map_layer_size", "group=%u,layer=%u,record_end=%u,expected_end=%u", group, local_layer,
                          (unsigned)record_end, (unsigned)layer_bytes);
    return ok;
}

/* ---- streaming: load k = step*6 + group*2 + layer, in first-use order across groups and tokens ---- */
static inline unsigned slot_of(uint64_t k) { return ring_slot(k); }
static inline uint8_t *slot_ptr(uint64_t k) { return stream.buffer + (size_t)slot_of(k) * stream.slot_bytes; }
static inline unsigned load_group(uint64_t k) { return (unsigned)((k % LOADS_PER_STEP) / LAYERS_PER_GROUP); }
static inline unsigned load_layer(uint64_t k) { return (unsigned)(k % LAYERS_PER_GROUP); }

/* ---- RING control: X5 v3 code, unchanged (polls only, blocking dma_wait fence) ---- */
static void issue_load(uint64_t k) {
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k);
    uint32_t bytes = im->layer_bytes[l];
    uint8_t *dst = slot_ptr(k);
    load_info *li = &stream.info[ring_slot(k)];
    memset(li, 0, sizeof(*li));
    stream.pending_k = k; stream.next_load = k + 1; stream.transfer_start = TICKS_READ();
    dma_read_async(dst, im->rom_addr + im->layer_off[l], bytes);
    stream.pending = true; stream.pi_bytes += bytes; stream.transfers++;
    if (++stream.in_flight > stream.max_in_flight) stream.max_in_flight = stream.in_flight;
}
static void fence_pending(void) {
    uint64_t k = stream.pending_k;
    load_info *li = &stream.info[ring_slot(k)];
    uint32_t wait_start = TICKS_READ(); dma_wait();
    uint32_t end = TICKS_READ();
    li->wait_ticks = end - wait_start; li->transfer_ticks = end - stream.transfer_start;
    stream.pi_wait_ticks += li->wait_ticks; stream.pi_window_ticks += li->transfer_ticks;
    stream.pending = false; stream.in_flight--; stream.finalized = k + 1;
    uint32_t bytes = stream.images[load_group(k)].layer_bytes[load_layer(k)];
    uint8_t *dst = slot_ptr(k);
    uint32_t t = TICKS_READ();
    data_cache_hit_invalidate(dst + stream.cpu_off, bytes - stream.cpu_off);
    li->post_ticks = TICKS_READ() - t; stream.post_ticks += li->post_ticks;
}
/* Ring poll: finish a DMA that has already completed (no wait), then issue the next queued load if its slot is free. */
static void ring_poll(void) {
    if (stream.pending && !(PI_REG_STATUS & PI_STATUS_BUSY)) fence_pending();
    if (ring_may_issue(&stream.ring, stream.next_load, stream.total_loads, stream.pending)) {
        issue_load(stream.next_load); stream.polls_issued++;
    }
}

/* ---- P5: interrupt-chained ring ----
 * Same queue, slot rule (ring_may_issue), cpu_read_ranges maintenance and exactly-one-DMA rule as RING; the next DMA is
 * programmed from the PI-completion interrupt as soon as the previous one finished and its slot is free. The poll points
 * stay as the fallback. Interrupt context never calls libdragon dma functions (they nest disable_interrupts); it writes
 * the PI registers directly, the same three stores dma_read_raw_async performs. Main masks interrupts only around short
 * ring/chain transitions and one poll attempt. PI
 * completion marks a slot finalized in the ISR, while the main thread performs its cache invalidation before mapping it.
 * sc64aux's CART handler may reset PI after its bounded wait; a reset counter prevents that from looking like completion. */
static bool chain_hw_start(void *hw, uint64_t k) {
    (void)hw;
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k);
    uint32_t bytes = im->layer_bytes[l];
    load_info *li = &stream.info[ring_slot(k)];
    memset(li, 0, sizeof(*li));
    if (PI_REG_STATUS & PI_STATUS_BUSY) return false; /* AUX IO or PI DMA raced the idle observation; retry at next poll */
    stream.pi_reset_at_issue = sc64aux_pi_reset_count();
    stream.transfer_start = TICKS_READ();
    PI_REG_DRAM = w7_phys24(slot_ptr(k));
    PI_REG_CART = im->rom_addr + im->layer_off[l];
    PI_REG_WR_LEN = bytes - 1u;
    stream.pi_bytes += bytes; stream.transfers++;
    return true;
}
static bool chain_hw_busy(void *hw) {
    (void)hw;
    /* The SC64 CART handler can reset PI after its 50 ms wait. Treat that reset as a
       failed in-flight transfer, never as a successful idle completion. */
    return (PI_REG_STATUS & PI_STATUS_BUSY) != 0 ||
           (chain.pending && sc64aux_pi_reset_count() != stream.pi_reset_at_issue);
}
static void chain_hw_done(void *hw, uint64_t k) {
    (void)hw;
    load_info *li = &stream.info[ring_slot(k)];
    uint32_t end = TICKS_READ();
    li->transfer_ticks = end - stream.transfer_start; stream.pi_window_ticks += li->transfer_ticks;
}
static void chain_cache_finalize(uint64_t k) {
    load_info *li = &stream.info[ring_slot(k)];
    uint32_t bytes = stream.images[load_group(k)].layer_bytes[load_layer(k)];
    uint32_t t = TICKS_READ();
    data_cache_hit_invalidate(slot_ptr(k) + stream.cpu_off, bytes - stream.cpu_off);
    uint32_t post = TICKS_READ() - t;
    disable_interrupts(); li->post_ticks = post; stream.post_ticks += post; enable_interrupts();
}
static const w7_chain_hw chain_hw = {NULL, chain_hw_start, chain_hw_busy, chain_hw_done};
static void p5_pi_isr(void) { if (p5_active) w7_chain_isr(&chain, &chain_hw); }
static void chain_poll_guarded(void) {
    disable_interrupts();
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
}
static void chain_pass_start(unsigned step, unsigned group, unsigned loop, unsigned layer) {
    disable_interrupts();
    ring_pass_start(&chain.ring, step, group, loop, layer);
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
}
static void chain_token_end(void) {
    disable_interrupts();
    ring_token_end(&chain.ring);
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
}
/* Stop issuing and wait (bounded) for the in-flight DMA so the PI is idle before any USB/PI output. */
static bool chain_quiesce(void) {
    disable_interrupts(); chain.stopped = 1; enable_interrupts();
    uint32_t t0 = TICKS_READ();
    while (chain.pending) {
        chain_poll_guarded();
        if (w7_expired(t0, (uint32_t)TICKS_FROM_MS(500))) return false;
    }
    return true;
}
static void chain_resume(void) { disable_interrupts(); chain.stopped = 0; w7_chain_poll(&chain, &chain_hw); enable_interrupts(); }

static void w7_window_begin(void) {
#ifdef W7_LATCH_IN_WINDOW_ERRORS
    w7_latched_error_count = 0; w7_latched_error[0] = 0;
#endif
    w7_in_window = 1;
}
static void w7_window_close_p5(void) {
    w7_in_window = 0;
#ifdef W7_LATCH_IN_WINDOW_ERRORS
    if (w7_latched_error_count) {
        t64_hwtelemetry_logf("%s", w7_latched_error);
        t64_hwtelemetry_logf("T64BENCH,P5_ERROR_STATE,next_load=%u,finalized=%u,pending=%u,pending_k=%u,in_flight=%u,isr_issued=%u,poll_issued=%u,isr_completed=%u,poll_completed=%u,isr_stale=%u,finished=%d:%d:%d,pi_status=%08x\n",
            (unsigned)chain.next_load, (unsigned)chain.finalized, (unsigned)chain.pending, (unsigned)chain.pending_k,
            (unsigned)chain.in_flight, chain.isr_issued, chain.poll_issued, chain.isr_completed, chain.poll_completed,
            chain.isr_stale, (int)chain.ring.finished[0], (int)chain.ring.finished[1], (int)chain.ring.finished[2],
            (unsigned)PI_REG_STATUS);
    }
#endif
}

static bool stream_prepare_layer(void *ctx, e_model *m, unsigned group, unsigned layer) {
    stream_context *s = ctx;
    if (group != stream.active_group || layer >= LAYERS_PER_GROUP) {
        X5_STEP_FAIL("prepare_group_layer", "group=%u,layer=%u,active_group=%u,prepare_visits=%u,pending=%u,pending_k=%u,pass=%u",
                     group, layer, stream.active_group, s->prepare_visits, (unsigned)s->pending, (unsigned)s->pending_k, s->model_pass_index);
        return false;
    }
    unsigned pass = s->prepare_visits / LAYERS_PER_GROUP;
    unsigned expected_layer = s->prepare_visits % LAYERS_PER_GROUP;
    if (layer != expected_layer || pass >= LOOPS_PER_GROUP) {
        X5_STEP_FAIL("prepare_order", "group=%u,layer=%u,expected_layer=%u,loop=%u,prepare_visits=%u,pass=%u",
                     group, layer, expected_layer, pass, s->prepare_visits, s->model_pass_index);
        return false;
    }
    s->prepare_visits++;
    uint64_t k = ring_load_id(s->model_pass_index, group, layer);
    bool irq = s->policy == POL_RING_IRQ;
    if (irq) chain_pass_start(s->model_pass_index, group, pass, layer);
    else { ring_pass_start(&s->ring, s->model_pass_index, group, pass, layer); ring_poll(); }
    bool loaded = false;
    uint32_t map_ticks = 0;
    if (pass == 0) {
        if (irq) {
            uint32_t w0 = TICKS_READ();
            while (chain.finalized <= k) {
                if (w7_chain_stalled(&chain, (uint32_t)k)) {
                    X5_STEP_FAIL("p5_deadlock", "group=%u,layer=%u,k=%u,next_load=%u,finalized=%u,pass=%u", group, layer,
                                 (unsigned)k, (unsigned)chain.next_load, (unsigned)chain.finalized, s->model_pass_index);
                    return false;
                }
                chain_poll_guarded();
                if (w7_expired(w0, (uint32_t)TICKS_FROM_MS(1500))) {
                    X5_STEP_FAIL("p5_wait_timeout", "group=%u,layer=%u,k=%u,pending=%u,next_load=%u,finalized=%u,status=%08x",
                                 group, layer, (unsigned)k, (unsigned)chain.pending, (unsigned)chain.next_load,
                                 (unsigned)chain.finalized, (unsigned)PI_REG_STATUS);
                    return false;
                }
            }
            load_info *li = &s->info[ring_slot(k)];
            li->wait_ticks = TICKS_READ() - w0; s->pi_wait_ticks += li->wait_ticks;
        } else {
            while (s->finalized <= k) {
                if (!s->pending) {
                    ring_poll();
                    if (!s->pending) {
                        X5_STEP_FAIL("ring_deadlock", "group=%u,layer=%u,k=%u,next_load=%u,finalized=%u,pass=%u", group, layer,
                                     (unsigned)k, (unsigned)s->next_load, (unsigned)s->finalized, s->model_pass_index);
                        return false;
                    }
                }
                fence_pending();
                ring_poll();
            }
        }
        if (irq) chain_cache_finalize(k);
        uint32_t t = TICKS_READ();
        bool mapped = map_stream_layer(m, group, layer, slot_ptr(k), s->images[group].layer_bytes[layer]);
        map_ticks = TICKS_READ() - t; s->map_ticks += map_ticks;
        if (!mapped) {
            X5_STEP_FAIL("prepare_map", "group=%u,layer=%u,pass=%u", group, layer, s->model_pass_index);
            return false;
        }
        loaded = true;
    }
    if (s->trace_decode_boundaries && s->nbnd < PASSES_PER_STEP) {
        const load_info *li = &s->info[ring_slot(k)];
        boundary_rec *b = &s->bnd[s->nbnd++];
        b->group = (uint8_t)group; b->pass = (uint8_t)pass; b->layer = (uint8_t)layer;
        b->cold = (uint8_t)(pass == 0 && layer == 0); b->loaded = (uint8_t)loaded;
        b->transfer_ticks = loaded ? li->transfer_ticks : 0; b->wait_ticks = loaded ? li->wait_ticks : 0;
        b->pre_ticks = loaded ? li->pre_ticks : 0; b->post_ticks = loaded ? li->post_ticks : 0;
        b->map_ticks = map_ticks;
    }
    return true;
}
static bool stream_group(void *ctx, e_model *m, unsigned group) {
    stream_context *s = ctx; (void)m;
    if (s != &stream || group >= X5_GROUPS) {
        X5_STEP_FAIL("stream_group", "group=%u,ctx_ok=%u,pass=%u", group, (unsigned)(s == &stream), s->model_pass_index);
        return false;
    }
    s->active_group = group; s->prepare_visits = 0;
    return true;
}
/* After the last layer-pass of a step, before the final norm/head. */
static bool stream_token_end(void *ctx, e_model *m) {
    stream_context *s = ctx; (void)m;
    if (s->policy == POL_RING_IRQ) chain_token_end();
    else { ring_token_end(&s->ring); ring_poll(); }
    return true;
}
static e_backend rsp_backend = {
    .ctx = &stream, .gemv = rsp_gemv, .key_dots = rsp_key, .value_dots = rsp_val,
    .sync_out = rsp_sync, .stream_group = stream_group,
    .prepare_layer = stream_prepare_layer, .token_end = stream_token_end,
};

static void log_stages(const char *case_name, unsigned rep, unsigned tokens, const uint64_t *ticks, uint64_t total) {
    char line[512]; int n = snprintf(line, sizeof line, "case=%s,rep=%u,scope=decode,tokens=%u", case_name, rep, tokens);
    for (unsigned i = 0; i < S_NSTAGE; ++i)
        n += snprintf(line + n, sizeof line - n, ",%s=%llu", e_stage_names[i], (unsigned long long)ticks[i]);
    w7_log("T64BENCH,E2E_STAGES,%s\n", line);
    uint64_t sum = 0; for (unsigned i = 0; i < S_NSTAGE; ++i) sum += ticks[i];
    w7_log("T64BENCH,SOL5_ACCOUNT,case=%s,rep=%u,tokens=%u,total_ticks=%llu,stage_ticks=%llu,unattributed_ticks=%llu\n",
        case_name, rep, tokens, (unsigned long long)total, (unsigned long long)sum, (unsigned long long)(total - sum));
}
static void log_boundaries(const char *case_name, unsigned rep, unsigned token) {
    for (unsigned i = 0; i < stream.nbnd; ++i) {
        const boundary_rec *b = &stream.bnd[i];
        w7_log("T64BENCH,X5_LAYER_BOUNDARY,case=%s,rep=%u,token=%u,group=%u,pass=%u,layer=%u,cold_group_start=%u,loaded=%u,reused=%u,pi_transfer_ticks=%u,wait_ticks=%u,pre_cache_ticks=%u,post_cache_ticks=%u,map_ticks=%u\n",
            case_name, rep, token, b->group, b->pass, b->layer, b->cold, b->loaded, (unsigned)!b->loaded,
            b->transfer_ticks, b->wait_ticks, b->pre_ticks, b->post_ticks, b->map_ticks);
    }
}
static void free_case_memory(void **resident) {
    if (*resident) { free(*resident); *resident = NULL; }
    if (core_buffer) { free(core_buffer); core_buffer = NULL; stream.buffer = NULL; }
}
static void p5_stop(void) {
    if (!p5_active) return;
    chain_quiesce();
    disable_interrupts();
    set_PI_interrupt(0); p5_active = false; unregister_PI_handler(p5_pi_isr);
    enable_interrupts();
}
static bool run_case(const case_cfg *cfg, unsigned rep, const uint8_t *prompt_ids, unsigned prompt_len,
                     unsigned expected_id, uint32_t expected_crc) {
    const char *name = cfg->name;
    bool irq = cfg->policy == POL_RING_IRQ;
    void *resident = NULL; size_t resident_n = 0;
    heap_peak = rdram_peak = heap_samples = 0; w7_window_prints = 0;
    memset(&stream, 0, sizeof(stream));
    stream.case_name = name; stream.token_rep = rep; stream.policy = cfg->policy;
    stream.total_loads = (uint64_t)LOADS_PER_STEP * prompt_len;
    ring_init(&stream.ring);
    w7_chain_init(&chain, (uint32_t)stream.total_loads);
    static const char *const core_names[X5_GROUPS] = {"x5g3_core_a.bin", "x5g3_core_b.bin", "x5g3_core_c.bin"};
    if (!load_asset("x5_resident.bin", &resident, &resident_n)) { X5_STEP_FAIL("load_resident", "case=%s,rep=%u", name, rep); goto fail; }
    if (!read_resident_x5(&model, resident, resident_n)) goto fail;
    size_t max_layer = 0;
    for (unsigned g = 0; g < X5_GROUPS; ++g) {
        if (!load_core_directory(core_names[g], &stream.images[g])) goto fail;
        for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l)
            if (stream.images[g].layer_bytes[l] > max_layer) max_layer = stream.images[g].layer_bytes[l];
    }
    stream.slot_bytes = align64(max_layer); stream.cpu_off = layer_cpu_off();
    if (stream.cpu_off % 64 || stream.cpu_off >= max_layer) {
        X5_STEP_FAIL("cpu_off", "cpu_off=%u,max_layer=%u", (unsigned)stream.cpu_off, (unsigned)max_layer);
        goto fail;
    }
    core_buffer = memalign(64, RING_SLOTS * stream.slot_bytes);
    if (!core_buffer) { X5_STEP_FAIL("core_buffer_alloc", "case=%s,rep=%u,bytes=%u", name, rep, (unsigned)(RING_SLOTS * stream.slot_bytes)); goto fail; }
    /* cpu_read_ranges: once, outside timing, so no dirty line can exist in slot memory; DMA then needs no pre-op. */
    kernel_cache_wbi(core_buffer, RING_SLOTS * stream.slot_bytes);
    stream.buffer = core_buffer;
    sample_heap();
    if (model.n_groups != (unsigned)X5_GROUPS || model.loops_per_group[0] != (unsigned)LOOPS_PER_GROUP) {
        X5_STEP_FAIL("model_shape", "case=%s,rep=%u,n_groups=%u,loops0=%u", name, rep, (unsigned)model.n_groups,
                     (unsigned)model.loops_per_group[0]);
        goto fail;
    }
    if (irq) {
        register_PI_handler(p5_pi_isr);
        PI_REG_STATUS = 2u;   /* clear a stale PI interrupt before enabling it */
        disable_interrupts(); p5_active = true; set_PI_interrupt(1); enable_interrupts();
    }
    e_state_reset(&state); state.clock = clock_read;
    kernel_cache_wb(state.kc, sizeof(state.kc)); kernel_cache_wb(state.vc, sizeof(state.vc));
    unsigned traffic_steps = 0;
    for (unsigned i = 0; i + 1 < prompt_len; ++i) {
        stream.model_pass_index = traffic_steps;
        int prefill_rc = e_step(&model, &state, &rsp_backend, ((unsigned)prompt_ids[2*i] << 8) | prompt_ids[2*i+1], false);
        if (prefill_rc < 0) {
            X5_STEP_FAIL("prefill_e_step", "case=%s,rep=%u,i=%u,rc=%d,pass=%u,active_group=%u,prepare_visits=%u",
                         name, rep, i, prefill_rc, traffic_steps, stream.active_group, stream.prepare_visits);
            goto fail;
        }
        traffic_steps++;
        if ((i + 1) % 16 == 0) {
            /* P5: the chain is idle before any USB output; RING keeps its v3 behaviour. */
            if (irq && !chain_quiesce()) { X5_STEP_FAIL("p5_quiesce", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
            x5_progress(name, rep, i + 1);
            if (irq) chain_resume();
        }
        sample_heap(); sc64aux_poll();
        if (sc64aux_halted()) { X5_STEP_FAIL("prefill_aux_halted", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
    }
    unsigned token = ((unsigned)prompt_ids[2*(prompt_len-1)] << 8) | prompt_ids[2*(prompt_len-1)+1];
    memset(state.ticks, 0, sizeof(state.ticks));
    /* ---- timed window: counter reads only, no output ---- */
    w7_window_begin();
    uint32_t t0 = TICKS_READ();
    uint32_t compute_start = TICKS_READ();
    stream.model_pass_index = traffic_steps; stream.trace_decode_boundaries = true; stream.nbnd = 0;
    int id = e_step(&model, &state, &rsp_backend, token, true);
    uint32_t compute_end = TICKS_READ(); stream.trace_decode_boundaries = false;
    uint32_t t1 = TICKS_READ();
    w7_window_close_p5();
    /* ---- window closed ---- */
    if (irq && !chain_quiesce()) { X5_STEP_FAIL("p5_quiesce", "case=%s,rep=%u,decode", name, rep); goto fail; }
    uint32_t crc = e_crc32_be_floats(state.logits, E_VOCAB), dt = t1 - t0;
    if (id < 0 || (unsigned)id != expected_id || crc != expected_crc) {
        X5_STEP_FAIL("decode_mismatch", "case=%s,rep=%u,id=%d,expected_id=%u,crc=%08x,expected_crc=%08x,pass=%u",
                     name, rep, id, expected_id, (unsigned)crc, (unsigned)expected_crc, traffic_steps);
        goto fail;
    }
    uint32_t compute_ticks = compute_end - compute_start;
    log_boundaries(name, rep, traffic_steps);
    traffic_steps++;
    w7_log("T64BENCH,E2E_TOK,case=%s,rep=%u,i=0,id=%d,crc=%08x,start=%u,end=%u,ticks=%u,compute_ticks=%u,ctx=%u\n",
        name, rep, id, crc, t0, t1, dt, compute_ticks, state.pos);
    log_stages(name, rep, 1, state.ticks, compute_ticks);
    x5_progress(name, rep, traffic_steps);
    sample_heap(); sc64aux_poll();
    if (sc64aux_halted()) { X5_STEP_FAIL("decode_aux_halted", "case=%s,rep=%u", name, rep); goto fail; }
    if (!irq && stream.pending) { dma_wait(); stream.pending = false; stream.in_flight--; }
    unsigned max_inflight = irq ? chain.max_in_flight : stream.max_in_flight;
    unsigned in_flight = irq ? chain.in_flight : stream.in_flight;
    unsigned long long transfers = (unsigned long long)stream.transfers;
    if (stream.transfers != stream.total_loads || max_inflight != 1 || in_flight != 0) {
        X5_STEP_FAIL("transfer_accounting", "case=%s,rep=%u,transfers=%llu,total_loads=%u,max_in_flight=%u,in_flight=%u", name, rep,
                     transfers, (unsigned)stream.total_loads, max_inflight, in_flight);
        goto fail;
    }
    unsigned long long polls = irq ? chain.poll_issued : stream.polls_issued;
    w7_log("T64BENCH,X5_CASE_IO,case=%s,rep=%u,traffic_steps=%u,transfers=%llu,pi_bytes=%llu,pi_window_ticks=%llu,pi_wait_ticks=%llu,kernel_cache_ticks=%llu,pre_dma_cache_ticks=%llu,post_fence_cache_ticks=%llu,map_ticks=%llu,polls_issued=%llu,isr_issued=%u,poll_issued=%llu,isr_completed=%u,poll_completed=%u,isr_stale=%u,max_dma_in_flight=%u,rdram_highwater_bytes=%u,window_prints=%u,ticks_per_sec=%u\n",
        name, rep, traffic_steps, (unsigned long long)stream.transfers, (unsigned long long)stream.pi_bytes,
        (unsigned long long)stream.pi_window_ticks, (unsigned long long)stream.pi_wait_ticks,
        (unsigned long long)stream.kernel_cache_ticks,
        (unsigned long long)stream.pre_ticks, (unsigned long long)stream.post_ticks, (unsigned long long)stream.map_ticks,
        polls, irq ? chain.isr_issued : 0u, polls, irq ? chain.isr_completed : 0u, irq ? chain.poll_completed : 0u,
        irq ? chain.isr_stale : 0u, max_inflight, rdram_peak, w7_window_prints, (unsigned)TICKS_PER_SECOND);
    if (!guards_ok()) { X5_STEP_FAIL("case_guards", "case=%s,rep=%u", name, rep); goto fail; }
    if (irq) p5_stop();
    free_case_memory(&resident);
    return true;
fail:
    w7_in_window = 0;
    if (irq) p5_stop();
    if (stream.pending) { dma_wait(); stream.pending = false; }
    free_case_memory(&resident);
    w7_log("ERROR,X5_CASE,case=%s,rep=%u\n", name, rep);
    return false;
}

/* ---- P4: contention matrix (synthetic) ----
 * R: the decoder's INT4 GEMV command on a resident 1024x512 matrix, kept queued (12 commands, refilled 4 at a time, one
 *    syncpoint per command so completions are exact) so the RSP never idles.
 * Cm: in-place y[i] = y[i]*a + b over a 16,384-float cached (KSEG0) array: 64 KiB, so every pass misses the 8 KiB D-cache.
 * P: back-to-back 64 KiB PI DMAs from SC64 SDRAM (the X5 core-A asset, 32 distinct 64 KiB blocks cycled) into a 64 KiB
 *    RDRAM buffer, chained from the PI interrupt (same mechanism as P5).
 * Components run continuously; rates are counter deltas over fixed 1 s Count windows. Buffered, printed after. */
enum { P4_R_ROWS = 1024, P4_R_COLS = 512, P4_CM_FLOATS = 16384, P4_P_BYTES = 65536, P4_PBLOCKS = 32, P4_WINDOWS = 5,
       P4_COMBOS = 7, P4_R_FLIGHT = 12, P4_R_REFILL = 4, P4_WARMUP_MS = 200 };
enum { C_R = 1, C_CM = 2, C_P = 4 };
static const unsigned P4_MASKS[P4_COMBOS] = {C_R, C_CM, C_P, C_R | C_CM, C_R | C_P, C_CM | C_P, C_R | C_CM | C_P};
static const char *const P4_NAMES[P4_COMBOS] = {"R", "Cm", "P", "R+Cm", "R+P", "Cm+P", "R+Cm+P"};
typedef struct { uint32_t ticks; uint64_t r_cmds, cm_passes, p_bytes; } p4_win;
static p4_win p4_res[P4_COMBOS][P4_WINDOWS];
static uint32_t p4_p_poll_completed;
static uint8_t *p4_mem, *p4_codes, *p4_scales, *p4_pbuf;
static int16_t *p4_act; static int32_t *p4_sums; static uint16_t *p4_raw; static float *p4_cm;
static uint32_t p4_src;
static rspq_syncpoint_t p4_sp[P4_R_FLIGHT];
static unsigned p4_head, p4_tail;
static uint64_t p4_r_done, p4_cm_passes;
static volatile uint32_t p4_p_on, p4_p_stop, p4_p_inflight, p4_p_blk;
static volatile uint64_t p4_p_bytes;
static uint32_t p4_p_reset_at_issue;

static uint32_t p4_rng = 0x2f6e2b1u;
static uint32_t p4_rand(void) { p4_rng ^= p4_rng << 13; p4_rng ^= p4_rng >> 17; p4_rng ^= p4_rng << 5; return p4_rng; }
static void p4_r_cmd(void) {
    rspq_write(scaled_overlay, 1, w7_phys24(p4_codes), w7_phys24(p4_act), w7_phys24(p4_raw), P4_R_ROWS,
               w7_phys24(p4_scales), w7_phys24(p4_sums), P4_R_COLS / 64, 0);
}
static void p4_r_service(void) {
    while (p4_tail != p4_head && rspq_syncpoint_check(p4_sp[p4_tail % P4_R_FLIGHT])) { p4_tail++; p4_r_done++; }
    if (p4_head - p4_tail <= P4_R_FLIGHT - P4_R_REFILL) {
        while (p4_head - p4_tail < P4_R_FLIGHT) { p4_r_cmd(); p4_sp[p4_head % P4_R_FLIGHT] = rspq_syncpoint_new(); p4_head++; }
        rspq_flush();
    }
}
static bool p4_r_drain(void) {
    uint32_t t0 = TICKS_READ();
    while (p4_tail != p4_head) {
        if (rspq_syncpoint_check(p4_sp[p4_tail % P4_R_FLIGHT])) p4_tail++;
        else if (w7_expired(t0, (uint32_t)TICKS_FROM_MS(W7_RSP_TIMEOUT_MS))) return false;
    }
    return true;
}
static bool p4_p_start(void) {
    uint32_t blk = p4_p_blk % P4_PBLOCKS;
    if (PI_REG_STATUS & PI_STATUS_BUSY) return false; /* retry on the next service point; do not abort on AUX IO */
    p4_p_blk++;
    p4_p_reset_at_issue = sc64aux_pi_reset_count();
    p4_p_inflight = 1;
    PI_REG_DRAM = w7_phys24(p4_pbuf); PI_REG_CART = p4_src + blk * P4_P_BYTES; PI_REG_WR_LEN = P4_P_BYTES - 1u;
    return true;
}
static void p4_p_finish(bool from_poll) {
    p4_p_inflight = 0; p4_p_bytes += P4_P_BYTES;
    if (from_poll) p4_p_poll_completed++;
    if (!p4_p_stop) p4_p_start();
}
static bool p4_p_busy(void) {
    return (PI_REG_STATUS & PI_STATUS_BUSY) != 0 ||
           (p4_p_inflight && sc64aux_pi_reset_count() != p4_p_reset_at_issue);
}
static void p4_pi_isr(void) {
    if (!p4_p_on || !p4_p_inflight || p4_p_busy()) return;
    p4_p_finish(false);
}
static void p4_p_poll(void) {
    disable_interrupts();
    if (p4_p_inflight && !p4_p_busy()) p4_p_finish(true);
    else if (p4_p_on && !p4_p_stop && !p4_p_inflight) p4_p_start();
    enable_interrupts();
}
static void cm_pass(void) {
    float *y = p4_cm;
    for (unsigned i = 0; i < P4_CM_FLOATS; i++) y[i] = y[i] * 0.999f + 0.001f;
    p4_cm_passes++;
}
static bool p4_alloc(void) {
    size_t codes = (size_t)P4_R_ROWS * P4_R_COLS / 2, scales = (size_t)P4_R_ROWS * P4_R_COLS / 256, cm = P4_CM_FLOATS * 4u,
           rawb = P4_R_ROWS * 4u, total = codes + scales + 1024 + 64 + rawb + GUARD_BYTES + cm + P4_P_BYTES;
    p4_mem = memalign(64, align64(total) + 2 * GUARD_BYTES);
    if (!p4_mem) return false;
    size_t o = 0;
    p4_codes = p4_mem + o; o += codes;
    p4_scales = p4_mem + o; o += align64(scales);
    p4_act = (int16_t *)(p4_mem + o); o += 1024;
    p4_sums = (int32_t *)(p4_mem + o); o += 64;
    p4_raw = (uint16_t *)(p4_mem + o); o += rawb + GUARD_BYTES;
    p4_cm = (float *)(p4_mem + o); o += cm;
    p4_pbuf = p4_mem + o;
    return true;
}
static bool p4_setup(void) {
    if (!p4_alloc()) { X5_STEP_FAIL("p4_alloc", "bytes=%u", 0u); return false; }
    for (unsigned i = 0; i < P4_R_ROWS * P4_R_COLS / 2; i++) p4_codes[i] = (uint8_t)p4_rand();
    for (unsigned i = 0; i < P4_R_ROWS * P4_R_COLS / 256; i += 2) {
        uint32_t s = 512u + (p4_rand() % 1536u);
        p4_scales[i] = (uint8_t)(s >> 8); p4_scales[i + 1] = (uint8_t)s;
    }
    float x[P4_R_COLS];
    for (unsigned i = 0; i < P4_R_COLS; i++) x[i] = ((float)(int)(p4_rand() % 2001u) - 1000.0f) * 0.001f;
    t64_quant tq = {p4_act, p4_sums, 0.0f, P4_R_COLS};
    if (!t64_quantize_act(x, P4_R_COLS, &tq)) { X5_STEP_FAIL("p4_quantize", "x=%d", 0); return false; }
    for (unsigned i = 0; i < P4_CM_FLOATS; i++) p4_cm[i] = (float)i * 0.0001f;
    memset(p4_pbuf, 0, P4_P_BYTES);
    memset((uint8_t *)p4_raw + P4_R_ROWS * 4u, 0xa5, GUARD_BYTES);
    data_cache_hit_writeback_invalidate(p4_mem, align64((size_t)(p4_pbuf - p4_mem) + P4_P_BYTES));
    /* Wake the matrix path once, outside any window, and check the RSP result against the CPU kernel. */
    data_cache_hit_writeback(p4_act, 1024); data_cache_hit_writeback(p4_sums, 64);
    p4_r_cmd(); rspq_syncpoint_t sp = w7_sp_new(); uint64_t acc = 0;
    if (!w7_sp_wait(sp, &acc)) { X5_STEP_FAIL("p4_r_check_timeout", "rows=%u", P4_R_ROWS); return false; }
    data_cache_hit_invalidate(p4_raw, P4_R_ROWS * 4u);
    static int32_t rsp_out[P4_R_ROWS], cpu_out[P4_R_ROWS];
    unpack_dots(p4_raw, P4_R_ROWS, rsp_out);
    t64_mat mat = {P4_R_ROWS, P4_R_COLS, p4_codes, p4_scales};
    if (!t64_gemv_i4_q6(&mat, &tq, cpu_out) || memcmp(rsp_out, cpu_out, sizeof(rsp_out))) {
        X5_STEP_FAIL("p4_r_check", "rows=%u,first_rsp=%d,first_cpu=%d", P4_R_ROWS, (int)rsp_out[0], (int)cpu_out[0]);
        return false;
    }
    return true;
}
static bool p4_run(uint32_t rom_src) {
    p4_src = rom_src;
    if (!p4_setup()) return false;
    register_PI_handler(p4_pi_isr);
    PI_REG_STATUS = 2u;   /* clear a stale PI interrupt before enabling it */
    set_PI_interrupt(1);
    bool ok = true;
    for (unsigned c = 0; c < P4_COMBOS && ok; ++c) {
        unsigned mask = P4_MASKS[c];
        p4_head = p4_tail = 0; p4_p_stop = 0; p4_p_inflight = 0;
        if (mask & C_P) {
            disable_interrupts(); p4_p_on = 1; p4_p_start(); enable_interrupts();
            p4_p_poll();
        }
        if (mask & C_R) p4_r_service();
        uint32_t w0 = TICKS_READ();
        while (!w7_expired(w0, (uint32_t)TICKS_FROM_MS(P4_WARMUP_MS))) {
            if (mask & C_R) p4_r_service();
            if (mask & C_CM) cm_pass();
            if (mask & C_P) p4_p_poll();
        }
        for (unsigned w = 0; w < P4_WINDOWS; ++w) {
            uint32_t ts = TICKS_READ();
            uint64_t r0 = p4_r_done, c0 = p4_cm_passes, b0 = p4_p_bytes;
            w7_window_begin();
            for (;;) {
                if (mask & C_R) p4_r_service();
                if (mask & C_CM) cm_pass();
                if (mask & C_P) p4_p_poll();
                if (w7_expired(ts, (uint32_t)TICKS_PER_SECOND)) break;
            }
            uint32_t te = TICKS_READ();
            p4_win *r = &p4_res[c][w];
            r->ticks = te - ts; r->r_cmds = p4_r_done - r0; r->cm_passes = p4_cm_passes - c0; r->p_bytes = p4_p_bytes - b0;
            w7_window_close_p5();
        }
        /* stop: P first (bounded), then drain R, so the PI and RSP are idle before any output */
        disable_interrupts(); p4_p_stop = 1; enable_interrupts();
        uint32_t s0 = TICKS_READ();
        while (p4_p_inflight) { p4_p_poll(); if (w7_expired(s0, (uint32_t)TICKS_FROM_MS(500))) { ok = false; break; } }
        disable_interrupts(); p4_p_on = 0; enable_interrupts();
        if (!ok) X5_STEP_FAIL("p4_p_stop", "combo=%s", P4_NAMES[c]);
        if (ok && !p4_r_drain()) { X5_STEP_FAIL("p4_r_drain", "combo=%s", P4_NAMES[c]); ok = false; }
        if (ok) { sc64aux_poll(); if (sc64aux_halted()) { X5_STEP_FAIL("p4_aux_halted", "combo=%s", P4_NAMES[c]); ok = false; } }
    }
    disable_interrupts(); set_PI_interrupt(0); unregister_PI_handler(p4_pi_isr); enable_interrupts();
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (((const uint8_t *)UncachedAddr(p4_raw))[P4_R_ROWS * 4u + i] != 0xa5) { X5_STEP_FAIL("p4_guard", "i=%u", i); ok = false; break; }
    if (ok) {
        w7_log("T64BENCH,W7_P4_CFG,r_rows=%u,r_cols=%u,r_macs_per_cmd=%u,cm_floats=%u,cm_bytes_per_pass=%u,p_bytes_per_dma=%u,p_blocks=%u,windows=%u,window_ticks=%u,warmup_ms=%u,p_poll_completed=%u,ticks_per_sec=%u\n",
               P4_R_ROWS, P4_R_COLS, P4_R_ROWS * P4_R_COLS, P4_CM_FLOATS, P4_CM_FLOATS * 4u, P4_P_BYTES, P4_PBLOCKS, P4_WINDOWS,
               (unsigned)TICKS_PER_SECOND, P4_WARMUP_MS, p4_p_poll_completed, (unsigned)TICKS_PER_SECOND);
        for (unsigned c = 0; c < P4_COMBOS; ++c)
            for (unsigned w = 0; w < P4_WINDOWS; ++w) {
                const p4_win *r = &p4_res[c][w];
                w7_log("T64BENCH,W7_P4_WIN,combo=%s,win=%u,r_on=%u,cm_on=%u,p_on=%u,ticks=%u,r_cmds=%llu,cm_passes=%llu,p_bytes=%llu,window_prints=%u\n",
                       P4_NAMES[c], w, !!(P4_MASKS[c] & C_R), !!(P4_MASKS[c] & C_CM), !!(P4_MASKS[c] & C_P), r->ticks,
                       (unsigned long long)r->r_cmds, (unsigned long long)r->cm_passes, (unsigned long long)r->p_bytes,
                       w7_window_prints);
            }
        w7_log("T64BENCH,W7_P4_DONE,combos=%u,windows=%u,window_prints=%u\n", P4_COMBOS, P4_WINDOWS, w7_window_prints);
    }
    free(p4_mem); p4_mem = NULL;
    return ok;
}

int main(void) {
    t64_crash_recovery_install();
    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init(); sol5_video_init();
    w7_log("META,schema=w7_overlap_v1_b\n");
    w7_log("T64BENCH,W7_BUILD,id=%s\n", T64_ROM_BUILD_ID);
    w7_log("T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals\n");
    w7_log("T64BENCH,X5_SOL5_PROFILE,library=video_cached_wait_build1,gemv_overlay=scaled_gemv_cached_wait,batch_linears=0,swiglu_execution=prepared_cpu,profile_core=1\n");
    w7_log("T64BENCH,X5_CONTRACT,context=128,prompt_tokens=128,generated_tokens=1,kv_cache_layers=6,groups=3,layers_per_group=2,loops_per_group=2,ffn=1024\n");
    if (get_memory_size() != 8388608 || dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) goto failed;
    if (!t64_pwd0_arm()) goto failed;
    PI_REG_DOM1_LAT = 40; PI_REG_DOM1_PWD = 0; PI_REG_DOM1_PGS = 15; PI_REG_DOM1_RLS = 0;
    if (PI_REG_DOM1_LAT != 40 || PI_REG_DOM1_PWD != 0 || PI_REG_DOM1_PGS != 15 || PI_REG_DOM1_RLS != 0) goto failed;
    w7_log("T64BENCH,X5_PI,lat=%u,pwd=%u,pgs=%u,rls=%u\n", PI_REG_DOM1_LAT, PI_REG_DOM1_PWD, PI_REG_DOM1_PGS, PI_REG_DOM1_RLS);
    /* Same cart_init as X5 v3 (no SD init, no SD reads), so the PI state matches the accepted baseline. */
    int cart_rc = cart_init();
    if (cart_rc != 0 || cart_type != CART_SC) {
        w7_log("ERROR,X5_CART_INIT,rc=%d,type=%d\n", cart_rc, cart_type);
        goto failed;
    }
    void *prompts = NULL; size_t prompts_n = 0;
    if (!load_asset("prompts.bin", &prompts, &prompts_n) || prompts_n < 24 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be((uint8_t *)prompts + 8) != 1 || rd32be((uint8_t *)prompts + 12) != 1) goto failed;
    uint8_t *pb = prompts; unsigned prompt_len = rd32be(pb + 16);
    if (prompt_len != 128 || prompts_n < 20 + 2 * prompt_len) goto failed;
    const uint8_t *ids = pb + 20;
    rspq_init(); scaled_overlay = rspq_overlay_register(&rsp_scaled_i4); kv_overlay = rspq_overlay_register(&rsp_attention_kv);
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    if (!guard_mem) goto failed;
    raw = (uint16_t *)(guard_mem + GUARD_BYTES);
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    wait_ms(5000); sample_heap();
    for (unsigned rep = 0; rep < T64_W7_REPS; ++rep) for (unsigned c = 0; c < N_CASES; ++c) {
        const case_cfg *cfg = &CASES[c];
        sol5_video_progress(c + 1, rep + 1, T64_W7_REPS);
        w7_log("T64BENCH,X5_CASE_START,case=%s,rep=%u,policy=%s,cache=cpu_read_ranges\n", cfg->name, rep, cfg->policy_name);
        debugf("X5P,case=%s,rep=%u,phase=start,ticks=%u\n", cfg->name, rep, (unsigned)TICKS_READ());
        unsigned expected_id = 0; uint32_t expected_crc = 0;
        if (!w7_expected(cfg->name, rep, &expected_id, &expected_crc)) goto failed;
        if (!run_case(cfg, rep, ids, prompt_len, expected_id, expected_crc)) goto failed;
        debugf("X5P,case=%s,rep=%u,phase=end,ticks=%u\n", cfg->name, rep, (unsigned)TICKS_READ());
        sc64aux_poll(); if (sc64aux_halted()) goto failed;
    }
    {
        uint32_t src_alias = dfs_rom_addr("x5g3_core_a.bin"); int src_n = dfs_rom_size("x5g3_core_a.bin");
        uint32_t src = src_alias & 0x1fffffffu;
        if (!src_alias || src_n < (int)(P4_PBLOCKS * P4_P_BYTES) || src < ROM_CART_BASE) {
            X5_STEP_FAIL("p4_source", "alias=%08x,bytes=%d", (unsigned)src_alias, src_n); goto failed;
        }
        w7_log("T64BENCH,W7_P4_START,src=%08x\n", (unsigned)src);
        sample_heap();
        if (!p4_run(src)) goto failed;
    }
    sample_heap();
    sol5_video_log(); sol5_video_finish(true);
    w7_log("T64BENCH,X5_FINAL,rdram_highwater_bytes=%u,heap_peak_used_bytes=%u,heap_total_bytes=%u,samples=%u,guards=%u\n",
           rdram_global_peak, heap_peak, heap_total, heap_samples, guards_ok());
    w7_log("STATUS,w7_overlap_b,passed\nT64BENCH,W7B_DONE,1\n");
    t64_hwtelemetry_flush(true); for (;;) { sc64aux_poll(); wait_ms(10); }
failed:
    sol5_video_finish(false);
    w7_log("ERROR,w7_overlap_b,failure\nSTATUS,w7_overlap_b,failed\n");
    t64_hwtelemetry_flush(false); for (;;) { sc64aux_poll(); wait_ms(10); }
    return 1;
}
