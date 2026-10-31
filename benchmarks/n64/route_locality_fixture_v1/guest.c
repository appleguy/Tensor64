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

/* Keep the guest's activation operands and per-group sums identical to the
 * independently generated HOST oracle in fixture.py. */
static void rlp_prepare_activation(void) {
    for (unsigned g = 0; g < 8; g++) {
        int32_t sum = 0;
        for (unsigned c = 0; c < 64; c++) {
            unsigned col = g * 64 + c;
            int16_t value = (int16_t)((int)((col * 173u + 41u) % 4093u) - 2046);
            groups[g][0][c] = value;
            sum += value;
        }
        for (unsigned bank = 0; bank < 16; bank++)
            t64mp_be32(metadata[bank] + 64 + g * 4, (uint32_t)sum);
    }
    data_cache_hit_writeback(groups, sizeof(groups));
    data_cache_hit_writeback(metadata, sizeof(metadata));
}

static bool rlp_compute(unsigned mode, unsigned slot, unsigned index,
                        unsigned next_slot, unsigned next_index,
                        uint32_t *aggregate) {
    unsigned bank = index & 15u;
    data_cache_hit_invalidate(buffers[slot].data, RLP_TILE_BYTES);
    uint32_t input_hash = qi_hash(buffers[slot].data, RLP_TILE_BYTES);
    if (input_hash != rlp_expected_input_fnv[index]) {
#ifdef RLP_EMU_SMOKE
        debugf("T64RLP,FAIL,stage=input,mode=%u,index=%u,observed=%08" PRIx32 ",expected=%08" PRIx32 "\n",
            mode, index, input_hash, rlp_expected_input_fnv[index]);
#endif
        return false;
    }
    uint32_t t = now();
    submit(buffers[slot].data, bank, 1, 0);
    if (next_index < RLP_TILE_COUNT) {
        dma_read_raw_async(buffers[next_slot].data,
            RLP_TILE_CART + next_index * RLP_TILE_BYTES, RLP_TILE_BYTES);
        rlp_pi_count[mode]++;
    }
    if (!wait_rsp()) {
#ifdef RLP_EMU_SMOKE
        debugf("T64RLP,FAIL,stage=wait_rsp,mode=%u,index=%u\n", mode, index);
#endif
        return false;
    }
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
        !guard(outputs[bank] + 1040, 16)) {
#ifdef RLP_EMU_SMOKE
        debugf("T64RLP,FAIL,stage=oracle,mode=%u,index=%u,observed=%08" PRIx32 ",expected=%08" PRIx32 "\n",
            mode, index, observed, rlp_expected_fnv[index]);
#endif
        return false;
    }
    *aggregate = (*aggregate ^ observed) * 16777619u;
    return true;
}

static bool rlp_pass(unsigned mode) {
    rlp_pi_wait[mode] = rlp_rsp_span[mode] = 0;
    rlp_pi_count[mode] = rlp_rsp_count[mode] = rlp_bad[mode] = 0;
    uint32_t route_hash = 2166136261u, output_hash = 2166136261u;
    unsigned overlap = mode & 1u;
    memset(buffers, 0, sizeof(buffers));
    for (unsigned i = 0; i < RLP_RUN_TILES; i++) {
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
                if (!bounded_pi()) {
#ifdef RLP_EMU_SMOKE
                    debugf("T64RLP,FAIL,stage=first_pi_wait,mode=%u,index=%u\n", mode, index);
#endif
                    return false;
                }
                rlp_pi_wait[mode] += (uint32_t)(now() - t);
            } else {
                uint32_t t = now();
                if (!bounded_pi()) {
#ifdef RLP_EMU_SMOKE
                    debugf("T64RLP,FAIL,stage=next_pi_wait,mode=%u,index=%u\n", mode, index);
#endif
                    return false;
                }
                rlp_pi_wait[mode] += (uint32_t)(now() - t);
            }
        } else {
            uint32_t t = now();
            dma_read_raw_async(buffers[slot].data,
                RLP_TILE_CART + index * RLP_TILE_BYTES, RLP_TILE_BYTES);
            rlp_pi_count[mode]++;
            if (!bounded_pi()) {
#ifdef RLP_EMU_SMOKE
                debugf("T64RLP,FAIL,stage=pi_wait,mode=%u,index=%u\n", mode, index);
#endif
                return false;
            }
            rlp_pi_wait[mode] += (uint32_t)(now() - t);
        }
        unsigned next_index = RLP_TILE_COUNT, next_slot = slot ^ 1u;
        if (overlap && i + 1 < RLP_RUN_TILES) {
            unsigned nr = rlp_route(mode, i + 1), nt = rlp_tile(mode, i + 1);
            next_index = rlp_index(nr, nt);
        }
        if (!rlp_compute(mode, slot, index, next_slot, next_index, &output_hash)) return false;
    }
    rlp_trace_hash[mode] = route_hash;
    rlp_output_hash[mode] = output_hash;
    return rlp_pi_count[mode] == RLP_RUN_TILES &&
        rlp_rsp_count[mode] == RLP_RUN_TILES;
}

int main(void) {
    t64_crash_recovery_install();
#ifdef RLP_EMU_SMOKE
    debug_init_isviewer();
#else
    debug_init_usblog();
#endif
    sc64aux_init(NULL);
    __heap_top = (char *)0x80180000;
    capture.magic = QI_MAGIC;
    capture.version = QI_VERSION;
    capture.bytes = 512;
    capture.complete = 0;
    if (get_memory_size() < 8 * 1024 * 1024 || !begin_generation()) goto finish;
    wait_ms(3000);
    debugf("T64RLP,START,build=%s,tiles=%u,tile_bytes=%u,rom_bytes=%u,domain=synthetic_order_probe\n",
        RLP_BUILD_ID, RLP_RUN_TILES, RLP_TILE_BYTES, RLP_ROM_BYTES);
    rspq_init();
    overlay = rspq_overlay_register(&rsp_multipos_q6);
    V32(0xA4400000) = 0;
    prepare();
    fixture(0, 1);
    for (unsigned b = 0; b < QI_BANKS; b++)
        for (unsigned g = 0; g < 8; g++)
            for (unsigned r = 0; r < 4; r++)
                t64mp_be16(metadata[b] + (g * 4 + r) * 2, 512);
    rlp_prepare_activation();
    data_cache_hit_writeback(metadata, sizeof(metadata));
    state(boot_state);
    memcpy(capture.boot, boot_state, sizeof(boot_state));
    memcpy(capture.build_id, RLP_BUILD_ID, 64);
#ifndef RLP_EMU_SMOKE
    if (boot_state[35] != 64 || boot_state[36] != 18 ||
        boot_state[37] != 7 || boot_state[38] != 3) goto finish;
#endif
    if (!pi_dom1_set(5, 4, 15, 0)) {
#ifdef RLP_EMU_SMOKE
        debugf("T64RLP,FAIL,stage=pi_dom1_set,boot=%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            boot_state[35], boot_state[36], boot_state[37], boot_state[38]);
#endif
        goto finish;
    }
    g_pi_fast = true;
    for (unsigned mode = 0; mode < RLP_MODES; mode++) {
        uint32_t begin = now();
        bool ok = rlp_pass(mode);
        uint32_t end = now();
        uint32_t elapsed = (uint32_t)(end - begin);
        if (!ok) {
            rlp_bad[mode]++;
#ifdef RLP_EMU_SMOKE
            debugf("T64RLP,FAIL,stage=mode,mode=%u,pi=%" PRIu32 ",rsp=%" PRIu32 "\n",
                mode, rlp_pi_count[mode], rlp_rsp_count[mode]);
#endif
            goto finish;
        }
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
#ifdef RLP_EMU_SMOKE
    data_cache_hit_writeback(&capture, capture.bytes);
    dma_write_raw_async(&capture, 0x08000000, capture.bytes);
    bool saved = bounded_pi();
#else
    bool saved = write_capture(capture.bytes) && mailbox_write();
#endif
    debugf("T64RLP,DONE,build=%s,complete=%" PRIu32 ",cases=%" PRIu32 ",errors=%" PRIu32 ",saved=%u,restore=%u\n",
        RLP_BUILD_ID, capture.complete, capture.cases, error_total, saved,
        (unsigned)(end_state[35] == boot_state[35] && end_state[36] == boot_state[36] &&
        end_state[37] == boot_state[37] && end_state[38] == boot_state[38]));
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
