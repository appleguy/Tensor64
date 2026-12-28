extern const uint8_t strip_start[], strip_end[];
static bool autonom;
enum { STRIP_TILES = 13, PIPE_CASES = 16 };
static const char implementations[] = "dppddppdpddppddp";
static const char pi_arms[] = "iiiiaaaaaaaaiiii";

_Static_assert((0x240^0x8c0) == 0xa80 && (0xf40^0xf60) == 0x20 &&
               sizeof(slot) == 96 && sizeof(tile6) == 1680, "strip ABI");

static void prime_strip(unsigned slab)
{
    submit(dual6.a[0],&acts6[slab],dual6.act,false);
    submit(dual6.w[0],packed.q6[slab*STRIP_TILES].bytes,dual6.tile,false);
    wait_sp(DMA_FLAGS,0);
}

static void launch_strip(unsigned slab)
{
    const unsigned i = slab*STRIP_TILES;
    SP_DMEM[CONFIG_AT/4] = PhysicalAddr(packed.q6[i].bytes);
    SP_DMEM[CONFIG_AT/4+1] = PhysicalAddr(returned[i].words);
    SP_DMEM[CONFIG_AT/4+2] = STRIP_TILES;
    SP_DMEM[CONFIG_AT/4+3] = dual6.a[0];
    *SP_PC = 0;
    *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                 SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
}

static void reduce_strip(shape p, unsigned slab)
{
    for (unsigned i = slab*STRIP_TILES; i < (slab+1)*STRIP_TILES; ++i) {
        invalidate(&dual6,i);
        reduce(p,i);
    }
}

static __attribute__((noinline,noclone)) endpoints sweep_strips(shape p)
{
    const unsigned start = STAMP(strip_start);
    prime_strip(0);
    const unsigned prime_end = STAMP(strip_prime_end);
    for (unsigned slab = 0; slab < 3; ++slab) {
        if (slab)
            prime_strip(slab);
        launch_strip(slab);
        if (slab)
            reduce_strip(p,slab-1);
        wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
    }
    const unsigned tail = STAMP(strip_tail);
    reduce_strip(p,2);
    const unsigned end = STAMP(strip_end);
    MEMORY_BARRIER();
    return (endpoints){start,prime_end,tail,end};
}

static unsigned strip_dmem_check(void)
{
    unsigned bad = 0;
    for (unsigned off = 0; off < DMEM_BYTES; off += 4)
        if (!owned(&dual6,off) || contains(off,dual6.a[1],dual6.act))
            bad += SP_DMEM[off/4] != pattern_word(off);
    for (unsigned i = 0; i < sizeof q6_const; i += 4) {
        uint32_t want;
        memcpy(&want,(const uint8_t *)q6_const+i,sizeof want);
        bad += SP_DMEM[(CONST_AT+i)/4] != want;
    }
    bad += SP_DMEM[CONFIG_AT/4] != PhysicalAddr(packed.q6[26].bytes);
    bad += SP_DMEM[CONFIG_AT/4+1] != PhysicalAddr(returned[26].words);
    bad += SP_DMEM[CONFIG_AT/4+2] != STRIP_TILES;
    bad += SP_DMEM[CONFIG_AT/4+3] != dual6.a[0];
    return bad;
}
