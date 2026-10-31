/* Synthetic route-locality probe. This is a prescribed memory-order probe,
 * not a trained router or language-model workload. */
#define main rlp_unused_q6_reference_main
#include "../q6_integrated_probe/main.c"
#undef main
#include <stddef.h>
#include "route_locality.h"
#include "route_expected.h"

static uint32_t boot_state[45], end_state[45], error_total;
static uint32_t rlp_trace_hash[4], rlp_output_hash[4];
static uint32_t rlp_pi_wait[4], rlp_rsp_span[4];
static uint32_t rlp_pi_count[4], rlp_rsp_count[4], rlp_bad[4];

static uint32_t rlp_mix(uint32_t h, uint32_t v) {
    for (int shift = 24; shift >= 0; shift -= 8)
        h = (h ^ ((v >> shift) & 255u)) * 16777619u;
    return h;
}

static bool rlp_compute(unsigned mode, unsigned slot, unsigned index, uint32_t *aggregate) {
    unsigned bank = index & 15u;
    uint32_t t = now();
    submit(buffers[slot].data, bank, 1, 0);
    if (!wait_rsp()) return false;
    rlp_rsp_span[mode] += (uint32_t)(now() - t);
    rlp_rsp_count[mode]++;
    data_cache_hit_invalidate(outputs[bank], sizeof(outputs[bank]));
    uint8_t *p = outputs[bank] + 16;
    for (unsigned row = 0; row < 32; row++) {
        uint32_t value = t64mp_read_be16(p + row * 2) |
            ((uint32_t)t64mp_read_be16(p + 64 + row * 2) << 16);
        t64mp_be32(canonical + row * 4, value);
    }
    uint32_t observed = qi_hash(canonical, 128);
    if (observed != rlp_expected_fnv[index] || !guard(outputs[bank], 16) ||
        !guard(outputs[bank] + 1040, 16)) return false;
    *aggregate = (*aggregate ^ observed) * 16777619u;
    return true;
}

static bool rlp_pass(unsigned mode) {
    rlp_pi_wait[mode] = rlp_rsp_span[mode] = 0;
    rlp_pi_count[mode] = rlp_rsp_count[mode] = rlp_bad[mode] = 0;
    uint32_t route_hash = 2166136261u, output_hash = 2166136261u;
    unsigned overlap = mode & 1u;
    memset(buffers, 0, sizeof(buffers));
    for (unsigned i = 0; i < RLP_TILE_COUNT; i++) {
        unsigned route = rlp_route(mode, i), tile = rlp_tile(mode, i);
        unsigned index = rlp_index(route, tile), slot = i & 1u;
        route_hash = rlp_mix(route_hash, route);
        route_hash = rlp_mix(route_hash, tile);
        if (overlap) {
            if (i == 0) {
                uint32_t t = now();
                dma_read_raw_async(buffers[slot].data,
                    RLP_TILE_CART + index * RLP_TILE_BYTES, RLP_TILE_BYTES);
                rlp_pi_count[mode]++;
                if (!bounded_pi()) return false;
                rlp_pi_wait[mode] += (uint32_t)(now() - t);
            }
            if (i + 1 < RLP_TILE_COUNT) {
                unsigned nr = rlp_route(mode, i + 1), nt = rlp_tile(mode, i + 1);
                unsigned next_index = rlp_index(nr, nt);
                dma_read_raw_async(buffers[slot ^ 1u].data,
                    RLP_TILE_CART + next_index * RLP_TILE_BYTES, RLP_TILE_BYTES);
                rlp_pi_count[mode]++;
            }
        } else {
            uint32_t t = now();
            dma_read_raw_async(buffers[slot].data,
                RLP_TILE_CART + index * RLP_TILE_BYTES, RLP_TILE_BYTES);
            rlp_pi_count[mode]++;
            if (!bounded_pi()) return false;
            rlp_pi_wait[mode] += (uint32_t)(now() - t);
        }
        if (!rlp_compute(mode, slot, index, &output_hash)) return false;
        if (overlap && i + 1 < RLP_TILE_COUNT) {
            uint32_t t = now();
            if (!bounded_pi()) return false;
            rlp_pi_wait[mode] += (uint32_t)(now() - t);
        }
    }
    rlp_trace_hash[mode] = route_hash;
    rlp_output_hash[mode] = output_hash;
    return rlp_pi_count[mode] == RLP_TILE_COUNT &&
        rlp_rsp_count[mode] == RLP_TILE_COUNT;
}

int main(void) {
    t64_crash_recovery_install();
    debug_init_usblog();
    sc64aux_init(NULL);
    __heap_top = (char *)0x80180000;
    capture.magic = QI_MAGIC;
    capture.version = QI_VERSION;
    capture.bytes = 512;
    capture.complete = 0;
    if (get_memory_size() < 8 * 1024 * 1024 || !begin_generation()) goto finish;
    wait_ms(3000);
    debugf("T64RLP,START,build=%s,tiles=%u,tile_bytes=%u,rom_bytes=%u,domain=synthetic_order_probe\n",
        RLP_BUILD_ID, RLP_TILE_COUNT, RLP_TILE_BYTES, RLP_ROM_BYTES);
    rspq_init();
    overlay = rspq_overlay_register(&rsp_multipos_q6);
    V32(0xA4400000) = 0;
    fixture(0, 1);
    for (unsigned b = 0; b < QI_BANKS; b++)
        for (unsigned g = 0; g < 8; g++)
            for (unsigned r = 0; r < 4; r++)
                t64mp_be16(metadata[b] + (g * 4 + r) * 2, 512);
    data_cache_hit_writeback(metadata, sizeof(metadata));
    state(boot_state);
    memcpy(capture.boot, boot_state, sizeof(boot_state));
    memcpy(capture.build_id, RLP_BUILD_ID, 64);
    if (boot_state[35] != 64 || boot_state[36] != 18 ||
        boot_state[37] != 7 || boot_state[38] != 3) goto finish;
    if (!pi_dom1_set(5, 4, 15, 0)) goto finish;
    g_pi_fast = true;
    for (unsigned mode = 0; mode < RLP_MODES; mode++) {
        uint32_t begin = now();
        bool ok = rlp_pass(mode);
        uint32_t end = now();
        uint32_t elapsed = (uint32_t)(end - begin);
        if (!ok) { rlp_bad[mode]++; goto finish; }
        qi_case *row = &capture.rows[mode];
        memset(row, 0, sizeof(*row));
        row->seq = mode;
        row->phase = 1;
        row->condition = mode;
        row->start = begin;
        row->end = end;
        row->pi_requests = rlp_pi_count[mode];
        row->pi_bytes = rlp_pi_count[mode] * RLP_TILE_BYTES;
        row->commands = rlp_rsp_count[mode];
        row->fixture = rlp_trace_hash[mode];
        row->checksum = rlp_output_hash[mode];
        row->errors = rlp_bad[mode];
        debugf("T64RLP,ROW,mode=%u,elapsed=%" PRIu32 ",route_hash=%08" PRIx32
            ",output_hash=%08" PRIx32 ",pi_wait=%" PRIu32 ",rsp_span=%" PRIu32 ",pi_tiles=%" PRIu32 ",rsp_tiles=%" PRIu32 ",ok=1\n",
            mode, elapsed, rlp_trace_hash[mode], rlp_output_hash[mode],
            rlp_pi_wait[mode], rlp_rsp_span[mode], rlp_pi_count[mode], rlp_rsp_count[mode]);
        capture.cases++;
    }
    capture.complete = 1;
finish:
    if (g_pi_fast) {
        if (!pi_dom1_set(boot_state[35], boot_state[36], boot_state[37], boot_state[38]))
            error_total++;
        g_pi_fast = false;
    }
    state(end_state);
    memcpy(capture.end, end_state, sizeof(end_state));
    capture.checksum = error_total;
    capture.bytes = (uint32_t)(offsetof(qi_capture, rows) + capture.cases * sizeof(qi_case));
    if (capture.bytes > RLP_CAPTURE_MAX_BYTES) { error_total++; capture.bytes = 512; }
    bool saved = write_capture(capture.bytes) && mailbox_write();
    debugf("T64RLP,DONE,build=%s,complete=%" PRIu32 ",cases=%" PRIu32 ",errors=%" PRIu32 ",saved=%u,restore=%u\n",
        RLP_BUILD_ID, capture.complete, capture.cases, error_total, saved,
        (unsigned)(end_state[35] == boot_state[35] && end_state[36] == boot_state[36] &&
        end_state[37] == boot_state[37] && end_state[38] == boot_state[38]));
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
