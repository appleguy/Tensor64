enum { ISSUE_REPEATS = 128 };

typedef struct {
    uint32_t total, quant, setup, sp_in, launch, reduce, wait, sp_out, winner;
} issue_band_ticks;

static int issue_winner(const float *logits)
{
    int best = 0;
    for (int r = 1; r < ROWS; ++r)
        if (logits[r] > logits[best])
            best = r;
    return best;
}

#ifdef Q8_PACKET
#include "q8_packet_reduce.inc"
#else
static void issue_reduce(int row, int first, const uint16_t *scales)
{
    for (int b = 0; b < SLAB; ++b)
        for (int l = 0; l < LANES; ++l) {
            float scale = active_scale[first + b] * fp16_scale(scales[b * LANES + l]);
            timed_logits[row + l] += unpack_sum(b, l) * scale;
        }
}

#endif

static void issue_band(const char *arm, int cols)
{
#ifdef Q8_PACKET
    const bool packet = arm[0] == 'b';
    void (*reduce)(int, int, const uint16_t *) = packet ? issue_reduce_packet : issue_reduce_slices;
#else
    void (*reduce)(int, int, const uint16_t *) = issue_reduce;
#endif
    const int blocks = cols / BLOCK;
    const int slabs = blocks / SLAB;
    const int tiles = ROWS / LANES * slabs;
    issue_band_ticks t = {0};
    const uint16_t *previous_scales = NULL;
    int previous_row = 0, previous_first = 0;

    uint32_t start = count_read();
    uint32_t last = start;
    quantize_activations(blocks);
    t.quant = split_ticks(&last);
    memset(timed_logits, 0, sizeof(timed_logits));
#ifdef __mips__
    data_cache_hit_writeback(widened, blocks * sizeof(widened[0]));
#endif
    for (int tile = 0; tile < tiles; ++tile) {
        int group = tile / slabs;
        int first = tile % slabs * SLAB;
        int fixture_tile = group * (BLOCKS / SLAB) + tile % slabs;
        const uint8_t *codes = &q8_lpv_weights[fixture_tile * TILE_CODES];
        const uint16_t *scales = &q8_fp16_scales[fixture_tile * TILE_SCALES];
        t.setup += split_ticks(&last);
#ifdef __mips__
        transfer_input(first, codes);
        t.sp_in += split_ticks(&last);
        rsp_run_async();
        t.launch += split_ticks(&last);
#endif
        /* The previous output stays in RDRAM while the next RSP call runs. */
        if (previous_scales)
            reduce(previous_row, previous_first, previous_scales);
        t.reduce += split_ticks(&last);
#ifdef __mips__
        rsp_wait();
#else
        /* The host model writes directly into the single RDRAM output. */
        transfer_input(first, codes);
#ifdef Q8_PACKET
        if (packet)
            issue_host_packet();
#endif
#endif
        t.wait += split_ticks(&last);
        transfer_output();
        t.sp_out += split_ticks(&last);
        previous_row = group * LANES;
        previous_first = first;
        previous_scales = scales;
    }
    reduce(previous_row, previous_first, previous_scales);
    t.reduce += split_ticks(&last);
    int best = issue_winner(timed_logits);
    uint32_t finish = count_read();
    t.winner = finish - last;
    t.total = finish - start;

    /* The scalar oracle uses the original row-major fixture independently
     * of the exported LPV packet, output slice unpacker and pipeline. */
    float expected[ROWS] = {0};
    unsigned errors = 0;
    for (int row = 0; row < ROWS; ++row) {
        for (int b = 0; b < blocks; ++b) {
            int32_t dot = 0;
            for (int c = 0; c < BLOCK; ++c) {
                int col = b * BLOCK + c;
                dot += (int32_t)active[col] * weights[row][col];
            }
            float scale = active_scale[b] * weight_scale[row][b];
            expected[row] += dot * scale;
        }
        errors += memcmp(&expected[row], &timed_logits[row], sizeof(float)) != 0;
    }
    errors += best != issue_winner(expected);
    mismatches += errors;
    REPORT("Q8,ISSUE_BAND,case=%s,cols=%d,tiles=%d,early=%d,total=%lu,quant=%lu,"
           "setup=%lu,sp_in=%lu,launch=%lu,reduce=%lu,wait=%lu,sp_out=%lu,"
           "winner_ticks=%lu,winner=%d,errors=%u\n",
           arm, cols, tiles, tiles - 1, (unsigned long)t.total, (unsigned long)t.quant,
           (unsigned long)t.setup, (unsigned long)t.sp_in, (unsigned long)t.launch,
           (unsigned long)t.reduce, (unsigned long)t.wait, (unsigned long)t.sp_out,
           (unsigned long)t.winner, best, errors);
}

static void issue_raw(const char *arm)
{
    static _Alignas(16) uint8_t codes[TILE_CODES];
#ifdef Q8_PACKET
    const bool packet = arm[0] == 'b';
#endif
    int32_t expected[SLAB][LANES] = {{0}};
    for (int b = 0; b < SLAB; ++b)
        for (int c = 0; c < BLOCK; ++c) {
            int a = b == 0 ? -128 : (b * 43 + c * 79) % 256 - 128;
            widened[b][c] = a;
            for (int l = 0; l < LANES; ++l) {
                int w = l == 0 ? -128 : l == 1 ? 127 : l == 2 ? 0
                        : (b * 17 + c * 29 + l * 31) % 256 - 128;
                codes[(b * BLOCK + c) * LANES + l] = (uint8_t)w;
                expected[b][l] += a * w;
            }
        }
#ifdef __mips__
    data_cache_hit_writeback(widened, PRE_WEIGHT_OFFSET);
    data_cache_hit_writeback(codes, sizeof(codes));
#endif
    uint32_t last = count_read();
#ifdef __mips__
#ifdef Q8_PACKET
    rsp_load(packet ? &rsp_wfmt_q8_packet : &rsp_wfmt_q8_issue);
#else
    rsp_load(arm[0] == 'a' ? &rsp_wfmt_q8_pre : &rsp_wfmt_q8_issue);
#endif
#endif
    uint32_t load = split_ticks(&last);
    transfer_input(0, codes);
    uint32_t input_ticks = split_ticks(&last);
    for (int i = 0; i < ISSUE_REPEATS; ++i)
        run_pre_rsp();
    uint32_t run = split_ticks(&last);
    transfer_output();
    uint32_t read = split_ticks(&last);

#if defined(Q8_PACKET) && !defined(__mips__)
    if (packet)
        issue_host_packet();
#endif
    unsigned errors = 0;
    for (int b = 0; b < SLAB; ++b)
        for (int l = 0; l < LANES; ++l) {
#ifdef Q8_PACKET
            if (packet) {
                errors += issue_packet_bits(b, l) != (uint32_t)(0x4b400000 + expected[b][l]);
                errors += issue_packet_dot(b, l) != (float)expected[b][l];
                continue;
            }
            errors += issue_slice_dot(b, l) != (float)expected[b][l];
#endif
            uint32_t bits = (uint32_t)expected[b][l];
            errors += sums[b].high[l] != (uint16_t)(bits >> 8);
            errors += sums[b].middle[l] != (uint16_t)(bits << 8);
        }
    mismatches += errors;
    REPORT("Q8,ISSUE_RAW,case=%s,calls=%d,load=%lu,input=%lu,run=%lu,read=%lu,errors=%u\n",
           arm, ISSUE_REPEATS, (unsigned long)load, (unsigned long)input_ticks,
           (unsigned long)run, (unsigned long)read, errors);
}

static void issue_bench(void)
{
    static const char *const arms[] = {"a0", "b1", "b2", "a3", "a4", "b5", "b6", "a7"};
    fill_band();
    REPORT("Q8,ISSUE_PLAN,arms=a0/b1/b2/a3/a4/b5/b6/a7,repeats=%d,cols=768/512,mode=overlap,imem=0"
#ifdef Q8_PACKET
           ",packet=biased"
#endif
           "\n", ISSUE_REPEATS);
#ifdef Q8_PACKET
    for (unsigned i = 0; i < sizeof(q8_fp16_scales) / sizeof(q8_fp16_scales[0]); ++i)
        mismatches += q8_fp16_scales[i] < 0x0400 || q8_fp16_scales[i] >= 0x7c00;
    if (mismatches)
        return;
#endif
    for (unsigned i = 0; i < sizeof(arms) / sizeof(arms[0]); ++i) {
        issue_raw(arms[i]);
        issue_band(arms[i], 768);
        issue_band(arms[i], 512);
    }
}
