/* Q6 configuration is sampled at entry. DMA owns only the inactive banks. */
enum {
    W0 = 0x000, W1 = W0+Q6_DMA, A0 = W1+Q6_DMA, A1 = A0+288,
    O0 = A1+288, O1 = O0+32, LOW_GUARD = O1+32, CONSTANTS = 0xfa0,
    HIGH_GUARD = CONFIG+16, DMEM_END = 0x1000,
};
_Static_assert(Q6_DMA == 1664 && sizeof(act6) == 288 && LOW_GUARD+32 == CONSTANTS &&
               CONSTANTS+32 == CONFIG && HIGH_GUARD+48 == DMEM_END,
               "dual Q6 DMEM endpoints");
_Static_assert(((W1|A0|A1|O0|O1|LOW_GUARD)&15) == 0,"vector-bank alignment");

typedef struct { unsigned seed, wait, running; } sp_timing;
static sp_timing sp_band;
static unsigned init_setup, init_guard;

static void guard_dmem(void)
{
    for (unsigned a = LOW_GUARD; a < DMEM_END; a += 4)
        if (a < CONSTANTS || a >= HIGH_GUARD)
            SP_DMEM[a/4] = 0xa5020000u ^ a;
    MEMORY_BARRIER();
}

static unsigned inspect_dmem(void)
{
    unsigned bad = 0;
    for (unsigned a = LOW_GUARD; a < DMEM_END; a += 4)
        if (a < CONSTANTS || a >= HIGH_GUARD)
            bad += SP_DMEM[a/4] != (0xa5020000u ^ a);
    return bad;
}

static unsigned act_bank(unsigned slab) { return slab%2 ? A1 : A0; }
static unsigned weight_bank(unsigned tile) { return tile%2 ? W1 : W0; }
static unsigned out_bank(unsigned tile) { return tile%2 ? O1 : O0; }

static const unsigned dma_mask = SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL;

static void begin_sp_dma(unsigned sp, const void *ram, unsigned bytes, bool output)
{
    sp_dma_wait(dma_mask,0);
    *SP_DMA_SPADDR = sp;
    *SP_DMA_RAMADDR = PhysicalAddr(ram);
    MEMORY_BARRIER();
    unsigned status = *SP_STATUS;
    if (output)
        *SP_DMA_WRLEN = bytes-1;
    else
        *SP_DMA_RDLEN = bytes-1;
    sp_band.running += !(status & SP_STATUS_HALTED);
}

static void read_out(unsigned tile, slot *result)
{
    begin_sp_dma(out_bank(tile),result[tile].words,32,true);
    sp_dma_wait(dma_mask,0);
    data_cache_hit_invalidate(result[tile].words,32);
}

static void reduce_result(unsigned tile, unsigned tiles_per_slab, const tile6 *packet,
                          const slot *result, float *out)
{
    reduce6(out+(tile%tiles_per_slab)*LANES,result+tile,
            packet[tile].halves+Q6_DMA/2,alpha[tile/tiles_per_slab]);
}

static __attribute__((noinline)) spans consume_dual(unsigned rows_in, const tile6 *packet,
                                                     slot *result, float *out)
{
    spans times = {0};
    unsigned start = count(), tile_rows = rows_in/8, tiles = 3*tile_rows;
    dma(A0,&acts6[0],sizeof(act6),false);
    times.act = count()-start;
    dma(W0,packet[0].bytes,Q6_DMA,false);
    sp_band.seed = count()-start;
    for (unsigned i = 0; i < tiles; ++i) {
        unsigned slab = i/tile_rows;
        SP_DMEM[CONFIG/4] = act_bank(slab);
        SP_DMEM[CONFIG/4+1] = weight_bank(i);
        SP_DMEM[CONFIG/4+2] = out_bank(i);
        SP_DMEM[CONFIG/4+3] = 16;
        *SP_PC = 0x20;
        MEMORY_BARRIER();
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
        if (i)
            read_out(i-1,result);
        if (i+1 < tiles) {
            unsigned next_slab = (i+1)/tile_rows;
            if (next_slab != slab) {
                unsigned a = count();
                begin_sp_dma(act_bank(next_slab),&acts6[next_slab],sizeof(act6),false);
                sp_dma_wait(dma_mask,0);
                times.act += count()-a;
            }
            begin_sp_dma(weight_bank(i+1),packet[i+1].bytes,Q6_DMA,false);
        }
        if (i)
            reduce_result(i-1,tile_rows,packet,result,out);
        unsigned join = count();
        const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
        sp_dma_wait(done|dma_mask,done);
        sp_band.wait += count()-join;
    }
    unsigned drain = count();
    read_out(tiles-1,result);
    reduce_result(tiles-1,tile_rows,packet,result,out);
    unsigned end = count();
    times.wall = end-start;
    times.drain = end-drain;
    return times;
}
