/* Include after q8_sd_rsp.inc. The PI destination and the band boundaries
 * are 16-byte aligned, and each tile's scale plane is a sequence of BE u16. */
static inline float rsp_live_mapped_scale(const uint8_t *bytes)
{
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint16_t raw;
    memcpy(&raw, __builtin_assume_aligned(bytes, 2), sizeof(raw));
#else
    uint16_t raw = (unsigned)bytes[0] << 8 | bytes[1];
#endif
    uint32_t bits = 0x3c800000u | ((raw & 1023u) << 13);
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

static __attribute__((noinline)) int rsp_consume_live(const uint8_t *band, unsigned blocks,
                                                     float logits[RSP_ROWS])
{
    const uint8_t *scales = band + RSP_ROWS * blocks * RSP_K;
    unsigned tile = 0;
#ifdef SDOV_CHAIN_TILE
    const unsigned total = RSP_ROWS / RSP_LANES * (blocks / RSP_GROUPS);
    const bool overlap = rsp_tile_overlap;
#ifdef SDOV_CHAIN_PROBE
    const unsigned probe_tile = blocks == RSP_GATE_BLOCKS ? CHAIN_PROBE_GATE_TILE : CHAIN_PROBE_DOWN_TILE;
#endif
    unsigned launches = 1, reads = 0;
    int winner = -1;
    rsp_tile_launch(0, band);
    if (!rsp_tile_collect())
        goto finish;
    ++reads;
#endif
    for (unsigned row = 0; row < RSP_ROWS; row += RSP_LANES) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (unsigned first = 0; first < blocks; first += RSP_GROUPS, ++tile) {
#ifdef SDOV_CHAIN_TILE
            const bool next = tile + 1 < total;
            const unsigned next_first = first + RSP_GROUPS == blocks ? 0 : first + RSP_GROUPS;
            const uint8_t *next_codes = band + (tile + 1) * RSP_CODE_BYTES;
            if (next && overlap) {
                rsp_tile_launch(next_first, next_codes);
                ++launches;
            }
#else
            if (!rsp_consume_tile(first, band + tile * RSP_CODE_BYTES))
                return -1;
#endif
            for (unsigned b = 0; b < RSP_GROUPS; ++b) {
                const uint8_t *weight = scales + 2 * RSP_LANES * (tile * RSP_GROUPS + b);
                float xs = rsp_scales[first + b];
#define RSP_ADD_LANE(sum, lane) do {                                          \
    int32_t dot = (int32_t)rsp_sums[b].high[lane] * 256 +                     \
                  (rsp_sums[b].middle[lane] >> 8);                           \
    sum += dot * (xs * rsp_live_mapped_scale(weight + 2 * (lane)));            \
} while (0)
                RSP_ADD_LANE(s0, 0);
                RSP_ADD_LANE(s1, 1);
                RSP_ADD_LANE(s2, 2);
                RSP_ADD_LANE(s3, 3);
                RSP_ADD_LANE(s4, 4);
                RSP_ADD_LANE(s5, 5);
                RSP_ADD_LANE(s6, 6);
                RSP_ADD_LANE(s7, 7);
#undef RSP_ADD_LANE
            }
#ifdef SDOV_CHAIN_TILE
            /* Previous output remains in RDRAM until the CPU has reduced it. */
#ifdef SDOV_CHAIN_PROBE
            if (next && overlap && tile + 1 == probe_tile && chain_probe_active &&
                !chain_probe_checkpoint(probe_tile)) {
                (void)rsp_tile_collect();
                goto finish;
            }
#endif
            if (next) {
                if (!overlap) {
                    rsp_tile_launch(next_first, next_codes);
                    ++launches;
                }
                if (!rsp_tile_collect())
                    goto finish;
                ++reads;
            }
#endif
        }
        logits[row + 0] = s0;
        logits[row + 1] = s1;
        logits[row + 2] = s2;
        logits[row + 3] = s3;
        logits[row + 4] = s4;
        logits[row + 5] = s5;
        logits[row + 6] = s6;
        logits[row + 7] = s7;
#ifdef RSP_MID_CHECKPOINT
        if (row == RSP_LANES && tile == MID_TILE && rsp_mid_active && !mid_checkpoint())
            return -1;
#endif
    }
#ifdef SDOV_CHAIN_TILE
    winner = rsp_winner(logits);
finish:
    rsp_tiles.launches += launches;
    rsp_tiles.reads += reads;
    rsp_tiles.early += overlap ? launches - 1 : 0;
    ++rsp_tiles.fills;
    rsp_tiles.drains += winner >= 0;
    return winner;
#else
    return rsp_winner(logits);
#endif
}
