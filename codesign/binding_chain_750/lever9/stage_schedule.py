"""Fail-closed staged 3-QKV/4-tail/3-expert G3 ring schedule.

Only generated sources are patched. The QKV front retires after its last
synchronous projection; the tail retires at the existing shared W_D fence.
No stored weight bytes, numerical operations, or expert capacity change.
"""
from __future__ import annotations


def once(raw: str, old: str, new: str) -> str:
    count = raw.count(old)
    if count != 1:
        raise ValueError(f"lever9 staging drift ({count} matches): {old[:100]!r}")
    return raw.replace(old, new, 1)


def patch_sched(raw: str) -> str:
    raw = once(raw, "#define RING_SLOTS 3u", """#define RING_SLOTS 3u
#define G3_TAIL_SLOTS 4u
#define G3_QKV_BYTES 198144u
#if X5V6_R != 2
#error lever9 requires two loops with shared KV
#endif""")
    raw = once(raw, "enum { W7_RING_SHARED_RETIRED = 1, W7_RING_RETIRED };",
               "enum { W7_RING_SHARED_RETIRED = 1, W7_RING_RETIRED, W7_RING_QKV_RETIRED };")
    raw = once(raw, "volatile int32_t shared_finished[RING_SLOTS]; /* prefix safe before the expert rear */",
               "volatile int32_t shared_finished[G3_TAIL_SLOTS]; /* tail safe after last W_D */\n    volatile int32_t front_finished[RING_SLOTS]; /* QKV safe after last projection */")
    raw = once(raw, "    for (unsigned i = 0; i < RING_SLOTS; ++i) r->shared_finished[i] = -1;",
               "    for (unsigned i = 0; i < G3_TAIL_SLOTS; ++i) r->shared_finished[i] = -1;\n    for (unsigned i = 0; i < RING_SLOTS; ++i) r->front_finished[i] = -1;")
    marker = "static inline unsigned ring_slot(uint64_t load) { return (unsigned)(load % RING_SLOTS); }"
    raw = once(raw, marker, marker + "\nstatic inline unsigned ring_tail_slot(uint64_t load) { return (unsigned)(load % G3_TAIL_SLOTS); }")
    raw = once(raw, "static inline void ring_retire_shared(ring_sched *r) {", """static inline void ring_retire_qkv(ring_sched *r) {
    if (r->prev_valid && r->prev_last) {
        volatile int32_t *f = &r->front_finished[ring_slot(r->prev_load)];
        if ((int64_t)r->prev_load > (int64_t)*f) {
            *f = (int32_t)r->prev_load;
            W7_RING_OBSERVE(W7_RING_QKV_RETIRED, r->prev_load);
        }
    }
}
static inline void ring_retire_shared(ring_sched *r) {""")
    raw = once(raw, "&r->shared_finished[ring_slot(r->prev_load)]",
               "&r->shared_finished[ring_tail_slot(r->prev_load)]")
    raw = once(raw, "        ring_retire_shared(r);", "        ring_retire_qkv(r);\n        ring_retire_shared(r);")
    raw = once(raw, """    return !pending && next_load < total_loads && (next_load < RING_SLOTS ||
        r->shared_finished[ring_slot(next_load)] >= (int64_t)next_load - (int64_t)RING_SLOTS);""", """    return !pending && next_load < total_loads &&
        (next_load < RING_SLOTS || r->front_finished[ring_slot(next_load)] >=
            (int64_t)next_load - (int64_t)RING_SLOTS) &&
        (next_load < G3_TAIL_SLOTS || r->shared_finished[ring_tail_slot(next_load)] >=
            (int64_t)next_load - (int64_t)G3_TAIL_SLOTS);""")
    return raw


def patch_chain(raw: str) -> str:
    raw = once(raw, "W7_EDGE_SHARED_ELIGIBLE, W7_EDGE_EXPERT_ELIGIBLE };",
               "W7_EDGE_SHARED_ELIGIBLE, W7_EDGE_EXPERT_ELIGIBLE,\n       W7_EDGE_QKV_COMPLETE, W7_EDGE_TAIL_ISSUE };")
    raw = once(raw, "W7_NO_EXPERT_DEFERRED, W7_NO_EXPERT_SLOT };",
               "W7_NO_EXPERT_DEFERRED, W7_NO_EXPERT_SLOT, W7_NO_TAIL_DEFERRED };")
    raw = once(raw, "    bool (*dma_second)(void *hw, uint64_t k); /* optional routed expert DMA into SAME slot */",
               "    bool (*dma_second)(void *hw, uint64_t k); /* routed expert DMA */\n    bool (*dma_tail)(void *hw, uint64_t k); /* remaining shared bytes, before expert */")
    raw = once(raw, "volatile uint32_t dma_phase;  /* 0=shared, 1=expert, 2=expert deferred, 3=old expert live */",
               "volatile uint32_t dma_phase;  /* 0=QKV, 4=tail, 5=tail retry; 1/2/3=expert active/retry/old live */")
    raw = once(raw, """    /* phase 2/3 is a retry, not a second completion. */
    if (c->dma_phase == 0)
        W7_CHAIN_OBSERVE(W7_EDGE_SHARED_COMPLETE, c->pending_k, 0);
    else if (c->dma_phase == 1)
        W7_CHAIN_OBSERVE(W7_EDGE_EXPERT_COMPLETE, c->pending_k, 0);""", """    /* The QKV front and tail are disjoint DMAs. A tail retry is not a
     * completion; no expert phase or finalized load may skip this transfer. */
    if (c->dma_phase == 0 || c->dma_phase == 5) {
        if (c->dma_phase == 0)
            W7_CHAIN_OBSERVE(W7_EDGE_QKV_COMPLETE, c->pending_k, 0);
        if (h->dma_tail && h->dma_tail(h->hw, c->pending_k)) {
            c->dma_phase = 4;
            W7_CHAIN_OBSERVE(W7_EDGE_TAIL_ISSUE, c->pending_k, 0);
        } else c->dma_phase = 5;
        return false;
    }
    /* Phase 2/3 is an expert retry, never another shared completion. */
    if (c->dma_phase == 4)
        W7_CHAIN_OBSERVE(W7_EDGE_SHARED_COMPLETE, c->pending_k, 0);
    else if (c->dma_phase == 1)
        W7_CHAIN_OBSERVE(W7_EDGE_EXPERT_COMPLETE, c->pending_k, 0);""")
    raw = once(raw, "        c->pending && c->dma_phase == 3 ? W7_NO_EXPERT_SLOT :",
               "        c->pending && c->dma_phase == 5 ? W7_NO_TAIL_DEFERRED :\n        c->pending && c->dma_phase == 3 ? W7_NO_EXPERT_SLOT :")
    return raw


def patch_header(raw: str) -> str:
    if "(*qkv_retire)" in raw:
        raise ValueError("lever9 header already patched")
    return once(raw, "    void (*shared_retire)(void *ctx);",
                "    void (*shared_retire)(void *ctx);\n    void (*qkv_retire)(void *ctx);")


def patch_core(raw: str) -> str:
    # The G3 shared-KV contract has K/V only in loop zero. The final loop's
    # synchronous Q GEMV is therefore the last access to the entire QKV bank.
    old = """            if (r == 0) {
                if (!gemv_with_quant(s, be, &W[M_WK], &s->quant, s->k) || !gemv_with_quant(s, be, &W[M_WV], &s->quant, s->v)) return -1;
            }
            TICK(s, S_ROPE,"""
    new = """            if (r == 0) {
                if (!gemv_with_quant(s, be, &W[M_WK], &s->quant, s->k) || !gemv_with_quant(s, be, &W[M_WV], &s->quant, s->v)) return -1;
            }
            if (r + 1 == m->loops_per_group[g] && be->qkv_retire) be->qkv_retire(be->ctx);
            TICK(s, S_ROPE,"""
    return once(raw, old, new)


def patch_main(raw: str) -> str:
    raw = once(raw, "    uint8_t *buffer;\n    core_image images[X5_GROUPS];",
               "    uint8_t *buffer;\n    uint8_t *tail_buffer, *expert_buffer;\n    core_image images[X5_GROUPS];")
    raw = once(raw, "    size_t slot_bytes, cpu_off;",
               "    size_t slot_bytes, tail_slot_bytes, expert_slot_bytes, cpu_off;")

    begin = "static bool map_stream_layer("
    end = "\n/* ---- streaming: load k"
    if raw.count(begin) != 1 or raw.count(end) != 1:
        raise ValueError("lever9 map function boundaries drift")
    left, rest = raw.split(begin, 1)
    body, right = rest.split(end, 1)
    body = once(body, "const uint8_t *p, size_t layer_bytes) {",
                "const uint8_t *p, size_t layer_bytes, const uint8_t *tail_region, const uint8_t *expert_region) {")
    body = once(body, "    const uint8_t *q = p;",
                "    const uint8_t *q = p, *base = p;\n    size_t logical_base = 0;")
    body = once(body, "    for (unsigned k = 0; k < E_NMAT; ++k) {",
                "    for (unsigned k = 0; k < E_NMAT; ++k) {\n        if (k == 3) {\n            if ((size_t)(q - p) != G3_QKV_BYTES) return false;\n            q = base = tail_region; logical_base = G3_QKV_BYTES;\n        }")
    old_align = "q = p + align64((size_t)(q - p)"
    if body.count(old_align) != 5:
        raise ValueError("lever9 map alignment source drift")
    body = body.replace(old_align, "q = base + align64((size_t)(q - base)")
    body = once(body, "size_t record_end = (size_t)(q - p);",
                "size_t record_end = logical_base + (size_t)(q - base);")
    body = once(body, "const uint8_t *expert = p + layer_bytes, *e = expert;",
                "const uint8_t *expert = expert_region, *e = expert;")
    raw = left + begin + body + end + right

    marker = "static inline uint8_t *slot_ptr(uint64_t k) { return stream.buffer + (size_t)slot_of(k) * stream.slot_bytes; }"
    raw = once(raw, marker, marker + """
static inline uint8_t *tail_slot_ptr(uint64_t k) { return stream.tail_buffer + (size_t)ring_tail_slot(k) * stream.tail_slot_bytes; }
static inline uint8_t *expert_slot_ptr(uint64_t k) { return stream.expert_buffer + (size_t)ring_slot(k) * stream.expert_slot_bytes; }""")
    # The opt-in is deliberately limited to the interrupt-chain policy. Reject
    # any fallback policy before allocations or PI work can use old geometry.
    raw = once(raw, "    bool irq = policy_irq(cfg->policy), sd = policy_sd(cfg->policy);",
               "    bool irq = policy_irq(cfg->policy), sd = policy_sd(cfg->policy);\n    if (!irq) { X5_STEP_FAIL(\"lever9_policy\", \"requires_irq_chain=1\"); return CASE_FAIL; }")
    raw = once(raw, "static bool chain_hw_start(void *hw, uint64_t k) {", """static bool chain_hw_tail(void *hw, uint64_t k) {
    (void)hw;
    if (PI_REG_STATUS & PI_STATUS_BUSY) return false;
    const core_image *im = &stream.images[load_group(k)];
    unsigned l = load_layer(k);
    uint32_t bytes = im->layer_bytes[l] - G3_QKV_BYTES;
    stream.pi_reset_at_issue = sc64aux_pi_reset_count();
    PI_REG_DRAM = w7_phys24(tail_slot_ptr(k));
    PI_REG_CART = im->rom_addr + im->layer_off[l] + G3_QKV_BYTES;
    PI_REG_WR_LEN = bytes - 1u;
    g3_busy_update(true,g3_busy_wait);
    stream.pi_bytes += bytes; stream.transfers++;
    return true;
}
static bool chain_hw_start(void *hw, uint64_t k) {""")
    begin = "static bool chain_hw_start(void *hw, uint64_t k) {"
    end = "static bool chain_hw_busy(void *hw) {"
    left, rest = raw.split(begin, 1)
    body, right = rest.split(end, 1)
    body = once(body, "uint32_t bytes = im->layer_bytes[l];", "uint32_t bytes = G3_QKV_BYTES;")
    raw = left + begin + body + end + right
    raw = once(raw, "data_cache_hit_invalidate(slot_ptr(k) + stream.cpu_off, bytes - stream.cpu_off);",
               "data_cache_hit_invalidate(tail_slot_ptr(k) + stream.cpu_off - G3_QKV_BYTES, bytes - stream.cpu_off);")
    raw = once(raw, "PI_REG_DRAM = w7_phys24(slot_ptr(k) + im->layer_bytes[l]);",
               "PI_REG_DRAM = w7_phys24(expert_slot_ptr(k));")
    raw = once(raw, "{NULL, chain_hw_start, chain_hw_busy, chain_hw_done, chain_hw_second};",
               "{NULL, chain_hw_start, chain_hw_busy, chain_hw_done, chain_hw_second, chain_hw_tail};")
    raw = once(raw, "{NULL, chain_hw_start, chain_hw_busy, chain_hw_done, NULL};",
               "{NULL, chain_hw_start, chain_hw_busy, chain_hw_done, NULL, chain_hw_tail};")
    raw = once(raw, "map_stream_layer(m, group, layer, slot_ptr(k), s->images[group].layer_bytes[layer]);",
               "map_stream_layer(m, group, layer, slot_ptr(k), s->images[group].layer_bytes[layer], tail_slot_ptr(k), expert_slot_ptr(k));")
    raw = once(raw, "static void g3_shared_retire(void *ctx) {", """static void g3_qkv_retire(void *ctx) {
    stream_context *s = ctx;
    if (s != &stream || !policy_irq(s->policy)) return;
    disable_interrupts();
    ring_retire_qkv(&chain.ring);
    w7_chain_poll(&chain, &chain_hw);
    enable_interrupts();
}
static void g3_shared_retire(void *ctx) {""")
    raw = once(raw, "    .shared_retire = g3_shared_retire,",
               "    .shared_retire = g3_shared_retire,\n    .qkv_retire = g3_qkv_retire,")
    raw = once(raw, "    stream.slot_bytes = align64(max_layer); stream.cpu_off = layer_cpu_off();", """    size_t max_shared = 0, max_expert = 0;
    for (unsigned g = 0; g < X5_GROUPS; ++g)
        for (unsigned l = 0; l < LAYERS_PER_GROUP; ++l) {
            size_t ns = stream.images[g].layer_bytes[l];
            size_t ne = stream.images[g].expert_bytes[l];
            if (ns != 883328u || ne != 495360u) {
                X5_STEP_FAIL("lever9_geometry", "shared=%u,expert=%u", (unsigned)ns, (unsigned)ne);
                goto fail;
            }
            if (ns > max_shared) max_shared = ns;
            if (ne > max_expert) max_expert = ne;
        }
    stream.slot_bytes = G3_QKV_BYTES;
    stream.tail_slot_bytes = align64(max_shared - G3_QKV_BYTES);
    stream.expert_slot_bytes = align64(max_expert);
    size_t ring_total = RING_SLOTS * stream.slot_bytes +
        G3_TAIL_SLOTS * stream.tail_slot_bytes + RING_SLOTS * stream.expert_slot_bytes;
    stream.cpu_off = layer_cpu_off();""")
    raw = once(raw, "stream.cpu_off % 64 || stream.cpu_off >= max_layer",
               "stream.cpu_off % 64 || stream.cpu_off < G3_QKV_BYTES || stream.cpu_off >= max_shared")
    raw = once(raw, "core_buffer = memalign(64, RING_SLOTS * stream.slot_bytes);",
               "core_buffer = memalign(64, ring_total);")
    raw = once(raw, "name, rep, (unsigned)(RING_SLOTS * stream.slot_bytes)); goto fail; }",
               "name, rep, (unsigned)ring_total); goto fail; }")
    raw = once(raw, "kernel_cache_wbi(core_buffer, RING_SLOTS * stream.slot_bytes);",
               "kernel_cache_wbi(core_buffer, ring_total);")
    raw = once(raw, "    stream.buffer = core_buffer;", """    stream.buffer = core_buffer;
    stream.tail_buffer = core_buffer + RING_SLOTS * stream.slot_bytes;
    stream.expert_buffer = stream.tail_buffer + G3_TAIL_SLOTS * stream.tail_slot_bytes;""")
    raw = once(raw, "stream.transfers != stream.total_loads * 2u ||",
               "stream.transfers != stream.total_loads * 3u || stream.pi_bytes != stream.total_loads * (max_shared + max_expert) ||")
    marker = '    if (rdram_peak > X5V6_RDRAM_LIMIT) {'
    account = '''    w7_log("T64BENCH,G3_RING_RELEASE_ACCOUNT,loads=%u,transfers=%llu,pi_bytes=%llu,max_in_flight=%u,in_flight=%u,front_slots=%u,tail_slots=%u,expert_slots=%u,front_bytes=%u,tail_bytes=%u,expert_bytes=%u,ring_bytes=%u\\n",
           (unsigned)stream.total_loads, (unsigned long long)stream.transfers, (unsigned long long)stream.pi_bytes,
           chain.max_in_flight, chain.in_flight, (unsigned)RING_SLOTS, (unsigned)G3_TAIL_SLOTS, (unsigned)RING_SLOTS,
           (unsigned)stream.slot_bytes, (unsigned)stream.tail_slot_bytes, (unsigned)stream.expert_slot_bytes, (unsigned)ring_total);
'''
    raw = once(raw, marker, account + marker)
    if "(unsigned)(RING_SLOTS * stream.slot_bytes),\n" in raw:
        raw = once(raw, "(unsigned)(RING_SLOTS * stream.slot_bytes),\n", "(unsigned)ring_total,\n")
    return raw
