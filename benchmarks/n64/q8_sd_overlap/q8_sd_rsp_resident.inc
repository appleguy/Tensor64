/* Include after rsp_consume_tile. The caller owns the RSP from load and upload
 * through the final tile, and repeats setup after another ucode or reset. */
#ifdef __mips__
DEFINE_RSP_UCODE(rsp_q8_resident);

enum {
    RSP_RESIDENT_CODES = 1536,
    RSP_RESIDENT_SUMS = 3584,
};
_Static_assert(sizeof(rsp_activation) == RSP_RESIDENT_CODES &&
               RSP_RESIDENT_CODES + RSP_CODE_BYTES == RSP_RESIDENT_SUMS &&
               RSP_RESIDENT_SUMS + sizeof(rsp_sums) == 3840 &&
               RSP_GROUPS == 8 && RSP_GATE_BLOCKS == 3 * RSP_GROUPS,
               "resident activation, code and sum layout must match the microcode");
#endif

static void rsp_resident_upload(void)
{
#ifdef __mips__
    data_cache_hit_writeback(rsp_activation, sizeof(rsp_activation));
    rsp_load_data(rsp_activation, sizeof(rsp_activation), 0);
#endif
}

/* first is 0, 8 or 16, already the byte offset of the desired IMEM entry. */
static bool rsp_consume_resident_tile(unsigned first, const uint8_t *codes)
{
#ifdef __mips__
    rsp_load_data((void *)codes, RSP_CODE_BYTES, RSP_RESIDENT_CODES);
    /* The SDK async helper writes the fixed start_pc of the loaded ucode.
     * Set the selected PC and issue its polling-only status command directly. */
    *SP_PC = first;
    MEMORY_BARRIER();
    *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                 SP_WSTATUS_CLEAR_INTR_BREAK;
    rsp_wait();
    rsp_read_data(rsp_sums, sizeof(rsp_sums), RSP_RESIDENT_SUMS);
    const uint32_t good = SP_STATUS_HALTED | SP_STATUS_BROKE;
    const uint32_t mask = good | SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL |
                          SP_STATUS_INTERRUPT_ON_BREAK;
    return (*SP_STATUS & mask) == good;
#else
    return rsp_consume_tile(first, codes);
#endif
}

static bool (*rsp_selected_tile)(unsigned, const uint8_t *) = rsp_consume_tile;

static void rsp_select_kernel(bool resident)
{
    rsp_selected_tile = resident ? rsp_consume_resident_tile : rsp_consume_tile;
#ifdef __mips__
    rsp_load(resident ? &rsp_q8_resident : &rsp_wfmt_q8_pre);
#endif
}

static unsigned rsp_resident_reset_smoke(void)
{
    static _Alignas(16) uint8_t codes[RSP_CODE_BYTES];
    static const unsigned first[] = {16, 0, 8, 16};
    uint8_t expected[sizeof(first) / sizeof(first[0])][sizeof(rsp_sums)];
    uint32_t seed = 0xc53ef207u;
    for (unsigned i = 0; i < sizeof(codes); ++i) {
        seed = next_payload(seed);
        codes[i] = seed >> 24;
    }
    codes[0] = 0x80;
    codes[1] = 0x7f;
#ifdef __mips__
    data_cache_hit_writeback(codes, sizeof(codes));
#endif
    unsigned errors = 0;
    for (unsigned reset = 0; reset < 2; ++reset) {
        rsp_select_kernel(false);
        for (unsigned i = 0; i < sizeof(first) / sizeof(first[0]); ++i) {
            errors += !rsp_selected_tile(first[i], codes);
            memcpy(expected[i], rsp_sums, sizeof(rsp_sums));
        }
        rsp_select_kernel(true);
        rsp_resident_upload();
        for (unsigned i = 0; i < sizeof(first) / sizeof(first[0]); ++i) {
            errors += !rsp_selected_tile(first[i], codes);
            errors += memcmp(expected[i], rsp_sums, sizeof(rsp_sums)) != 0;
        }
        /* Change every activation for the next load, then restore defaults. */
        for (unsigned b = 0; b < RSP_GATE_BLOCKS; ++b)
            for (unsigned k = 0; k < RSP_K; ++k)
                rsp_activation[b][k] = -1 - rsp_activation[b][k];
#ifdef __mips__
        data_cache_hit_writeback(rsp_activation, sizeof(rsp_activation));
#endif
    }
    return errors;
}
