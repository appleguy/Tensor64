#!/usr/bin/env python3
"""Opt-in exact resident prefix/tail staging for G3 physical sustained builds.

Two complete attention prefixes (q/k/v/o) and four norm/step tails are
preloaded only once, then the PI stream transfers a single middle span per
layer. RSP matrix pointers and CPU tail reads are redirected to the unchanged
resident bytes. Other variants remain completely untouched.
"""
PREFIX_LAYERS = 2
PREFIX_BYTES = 330240
TAIL_LAYERS = 4
TAIL_BYTES = 8192
SHARED_BYTES = 883328
TOTAL_BYTES = PREFIX_LAYERS * PREFIX_BYTES + TAIL_LAYERS * TAIL_BYTES


def once(s, old, new, what):
    count = s.count(old)
    if count != 1:
        raise ValueError(f"resident G3 {what} source drift: {count} occurrences")
    return s.replace(old, new, 1)


def within(s, first, last, old, new, what):
    start = s.index(first)
    stop = s.index(last, start + len(first))
    middle = once(s[start:stop], old, new, what)
    return s[:start] + middle + s[stop:]


def stage(s):
    s = once(s, 'static uint8_t *core_buffer;',
        '''static uint8_t *core_buffer;
enum { G3_PREFIX_LAYERS=2, G3_PREFIX_BYTES=330240,
       G3_TAIL_LAYERS=4, G3_TAIL_BYTES=8192, G3_SHARED_BYTES=883328,
       G3_RESIDENT_BYTES=693248 };
static uint8_t *g3_resident_weights;
static inline uint32_t g3_prefix_bytes(unsigned l) {
    return l < G3_PREFIX_LAYERS ? G3_PREFIX_BYTES : 0u;
}
static inline uint32_t g3_tail_bytes(unsigned l) {
    return l < G3_TAIL_LAYERS ? G3_TAIL_BYTES : 0u;
}''', 'declarations')
    # The source model's matrix layout is unchanged, including all scales and
    # alignment. Only the first four attention pointer pairs are relocated.
    marker = '    for (unsigned d = 0; d < E_D; ++d) m->attn_norm[global_layer][d] = rdf32be(q + 4 * d);'
    resident_map = '''    if (global_layer < G3_PREFIX_LAYERS) {
        const uint8_t *base = g3_resident_weights + (size_t)global_layer * G3_PREFIX_BYTES;
        const uint8_t *r = base;
        for (unsigned k = 0; k < 4; ++k) {
            e_mat *w = &m->w[global_layer][k];
            w->codes = r;
            r = base + align64((size_t)(r - base) + (size_t)MAT_ROWS[k] * MAT_COLS[k] / 2);
            w->scales = r;
            r = base + align64((size_t)(r - base) +
                               (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2);
        }
        if ((size_t)(r - base) != G3_PREFIX_BYTES) {
            X5_STEP_FAIL("g3_resident_prefix_shape", "layer=%u,bytes=%u",
                         global_layer, (unsigned)(r - base));
            return false;
        }
    }
    const uint8_t *g3_tail_q = global_layer < G3_TAIL_LAYERS
        ? g3_resident_weights + G3_PREFIX_LAYERS * G3_PREFIX_BYTES +
          (size_t)global_layer * G3_TAIL_BYTES
        : q;
'''
    s = within(s, 'static bool map_stream_layer(', '/* ---- streaming:', marker,
               resident_map + marker.replace('rdf32be(q + 4 * d)', 'rdf32be(g3_tail_q + 4 * d)'),
               'attention pointer/tail')
    s = within(s, 'static bool map_stream_layer(', '/* ---- streaming:',
        '    for (unsigned d = 0; d < E_D; ++d) m->ffn_norm[global_layer][d] = rdf32be(q + 4 * d);',
        '    g3_tail_q += E_D * 4;\n    for (unsigned d = 0; d < E_D; ++d) m->ffn_norm[global_layer][d] = rdf32be(g3_tail_q + 4 * d);',
        'ffn norm tail')
    s = within(s, 'static bool map_stream_layer(', '/* ---- streaming:',
        '    unsigned step_base = group * LOOPS_PER_GROUP * LAYERS_PER_GROUP + local_layer;',
        '    g3_tail_q += E_D * 4;\n    unsigned step_base = group * LOOPS_PER_GROUP * LAYERS_PER_GROUP + local_layer;',
        'step tail start')
    s = within(s, 'static bool map_stream_layer(', '/* ---- streaming:',
        'm->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(q + 4 * d);',
        'm->step_embed[step_base + r * LAYERS_PER_GROUP][d] = rdf32be(g3_tail_q + 4 * d);',
        'step tail read')
    s = within(s, 'static bool map_stream_layer(', '/* ---- streaming:',
        '        q += E_D * 4;\n        q = p + align64((size_t)(q - p));',
        '        g3_tail_q += E_D * 4;\n        q += E_D * 4;\n        q = p + align64((size_t)(q - p));',
        'step tail advancement')

    preload = '''/* One-time setup outside the timed window and before PI interrupt chaining.
 * Full bank bytes are untouched, so physical and host data remain identical. */
static bool g3_preload_resident(void) {
    if (stream.slot_bytes != 1378688u || stream.cpu_off != 875136u ||
        RING_SLOTS != 3 || G3_RESIDENT_BYTES !=
        G3_PREFIX_LAYERS * G3_PREFIX_BYTES + G3_TAIL_LAYERS * G3_TAIL_BYTES)
        { debugf("T64BENCH,G3_RESIDENT_GEOMETRY,slot=%u,cpu_off=%u,slots=%u\\n", (unsigned)stream.slot_bytes, (unsigned)stream.cpu_off, (unsigned)RING_SLOTS); return false; }
    for (unsigned l = 0; l < G3_TAIL_LAYERS; ++l) {
        const core_image *im = &stream.images[l / LAYERS_PER_GROUP];
        if (im->layer_bytes[l % LAYERS_PER_GROUP] != G3_SHARED_BYTES) {
            debugf("T64BENCH,G3_RESIDENT_SHARED,layer=%u,bytes=%u\\n", l, (unsigned)im->layer_bytes[l % LAYERS_PER_GROUP]);
            return false;
        }
    }
    g3_resident_weights = memalign(64, G3_RESIDENT_BYTES);
    if (!g3_resident_weights) {
        debugf("T64BENCH,G3_RESIDENT_ALLOC_FAIL,bytes=%u,heap_peak=%u\\n", (unsigned)G3_RESIDENT_BYTES, (unsigned)heap_peak);
        return false;
    }
    for (unsigned l = 0; l < G3_TAIL_LAYERS; ++l) {
        const core_image *im = &stream.images[l / LAYERS_PER_GROUP];
        unsigned local = l % LAYERS_PER_GROUP;
        uint32_t source = im->rom_addr + im->layer_off[local];
        if (l < G3_PREFIX_LAYERS) {
            uint8_t *p = g3_resident_weights + l * G3_PREFIX_BYTES;
            kernel_cache_wbi(p, G3_PREFIX_BYTES);
            dma_read(p, source, G3_PREFIX_BYTES);
            kernel_cache_inv(p, G3_PREFIX_BYTES);
        }
        uint8_t *tail = g3_resident_weights +
                        G3_PREFIX_LAYERS * G3_PREFIX_BYTES + l * G3_TAIL_BYTES;
        kernel_cache_wbi(tail, G3_TAIL_BYTES);
        dma_read(tail, source + G3_SHARED_BYTES - G3_TAIL_BYTES, G3_TAIL_BYTES);
        kernel_cache_inv(tail, G3_TAIL_BYTES);
    }
    w7_log("T64BENCH,G3_RESIDENT,bytes=%u,prefix_layers=%u,tail_layers=%u,pi_saved_bytes_per_token=%u\\n",
           (unsigned)G3_RESIDENT_BYTES, G3_PREFIX_LAYERS, G3_TAIL_LAYERS,
           (unsigned)G3_RESIDENT_BYTES);
    return true;
}

'''
    s = once(s, '/* ---- streaming: load k = ', preload + '/* ---- streaming: load k = ',
             'preload definition')
    s = within(s, 'static void issue_load(', 'static void fence_pending(',
        '    uint32_t bytes = im->layer_bytes[l];\n    uint8_t *dst = slot_ptr(k);',
        '    unsigned global_layer = load_group(k) * LAYERS_PER_GROUP + l;\n'
        '    uint32_t pre = g3_prefix_bytes(global_layer);\n'
        '    uint32_t bytes = im->layer_bytes[l] - pre - g3_tail_bytes(global_layer);\n'
        '    uint8_t *dst = slot_ptr(k) + pre;',
        'RING transfer size')
    s = within(s, 'static void issue_load(', 'static void fence_pending(',
        '    dma_read_async(dst, im->rom_addr + im->layer_off[l], bytes);',
        '    dma_read_async(dst, im->rom_addr + im->layer_off[l] + pre, bytes);',
        'RING transfer offset')
    s = within(s, 'static bool chain_hw_start(', 'static bool chain_hw_busy(',
        '    uint32_t bytes = im->layer_bytes[l];',
        '    unsigned global_layer = load_group(k) * LAYERS_PER_GROUP + l;\n'
        '    uint32_t pre = g3_prefix_bytes(global_layer);\n'
        '    uint32_t bytes = im->layer_bytes[l] - pre - g3_tail_bytes(global_layer);',
        'chained transfer size')
    s = within(s, 'static bool chain_hw_start(', 'static bool chain_hw_busy(',
        '    PI_REG_DRAM = w7_phys24(slot_ptr(k));\n'
        '    PI_REG_CART = im->rom_addr + im->layer_off[l];',
        '    PI_REG_DRAM = w7_phys24(slot_ptr(k) + pre);\n'
        '    PI_REG_CART = im->rom_addr + im->layer_off[l] + pre;',
        'chained transfer offsets')
    s = once(s,
        '    kernel_cache_wbi(core_buffer, RING_SLOTS * stream.slot_bytes);\n'
        '    stream.buffer = core_buffer;',
        '    kernel_cache_wbi(core_buffer, RING_SLOTS * stream.slot_bytes);\n'
        '    stream.buffer = core_buffer;\n'
        '    if (!g3_preload_resident()) { X5_STEP_FAIL("g3_resident_preload", "bytes=%u", '
        '(unsigned)G3_RESIDENT_BYTES); goto fail; }',
        'preload call')
    s = once(s,
        'static void free_case_memory(void **resident) {',
        'static void free_case_memory(void **resident) {\n'
        '    if (g3_resident_weights) { free(g3_resident_weights); g3_resident_weights = NULL; }',
        'resident cleanup')
    return s
