extern const uint8_t code_start[], code_end[];
enum { SP_DMA = SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL, SP_DONE = SP_STATUS_HALTED | SP_STATUS_BROKE };

static inline void wait_sp(unsigned mask, unsigned value)
{
    if ((*SP_STATUS & mask) == value)
        return;
    const unsigned start = count();
    while ((*SP_STATUS & mask) != value)
        if (count()-start > TICKS_FROM_MS(250))
            fail("sp_timeout");
}

static inline void sp_transfer(unsigned dmem, const void *p, unsigned bytes, bool output_dma)
{
    *SP_DMA_SPADDR = dmem;
    *SP_DMA_RAMADDR = PhysicalAddr(p);
    if (output_dma)
        *SP_DMA_WRLEN = bytes-1;
    else
        *SP_DMA_RDLEN = bytes-1;
    wait_sp(SP_DMA,0);
}

static __attribute__((noinline,noclone)) void project(void)
{
    for (unsigned r = 0; r < ROWS; ++r)
        output.vox[r] = 0.0f;
    for (unsigned s = 0; s < STRIPS; ++s) {
        sp_transfer(ACT_AT,activation[s],sizeof activation[s],false);
        for (unsigned t = 0; t < TILES; ++t) {
            sp_transfer(0,packed.tile[s][t].weight,WEIGHT_BYTES,false);
            *SP_PC = 0;
            *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                         SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_INTR_BREAK;
            wait_sp(SP_DONE,SP_DONE);
            sp_transfer(OUT_AT,&raw.tile[s][t],OUTPUT_BYTES,true);
            data_cache_hit_invalidate(&raw.tile[s][t],OUTPUT_BYTES);
            reduce_strip(s,t);
        }
    }
}

int main(void)
{
    static const char arms[] = "iaaiaiia";
    const unsigned code_bytes = (unsigned)(code_end-code_start);
    t64_crash_recovery_install();
    t64_status_init("v6_value_rsp","v6vrsp28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 RSP value"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!reserve_destination() || !pipe_profile_init() || !code_bytes ||
        code_bytes > 4096 || (code_bytes&7))
        fail("setup");
    debugf("V6R,BOOT,build=v6vrsp28,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(),CASES);
    debugf("V6R,PLAN,arms=%s,rows=%u,cols=%u,groups=%u,strips=%u,bytes=%u,cart=0x%08x,dram=0x%08x\n",
           arms,ROWS,COLS,COLS/GROUP,STRIPS,PAYLOAD,CART+ASSET,TARGET);
    prepare_next();
    unsigned errors = 0;
    for (fixture = 0; fixture < 2; ++fixture) {
        const char *name = fixture ? "edge" : "regular";
        prepare_fixture(); /* offline repack surrogate, excluded */
        unsigned start = count();
        prepare_activation();
        data_cache_hit_writeback(activation,sizeof activation);
        const unsigned act_count = count()-start;
        start = count();
        sp_transfer(0x1000,code_start,code_bytes,false);
        const unsigned setup = count()-start;
        reference();

        debugf("V6R,PREP,fixture=%s,act=%u,setup=%u,code_bytes=%u\n",name,act_count,setup,code_bytes);
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned id = fixture*8+j;
            const char arm = arms[j];
            const unsigned bytes = arm == 'a' ? PAYLOAD : 0;
            memset((void *)(pi_destination-GUARD),0xa5,CAPACITY+2*GUARD);
            memset(&raw,0xa5,sizeof raw);
            memset(&output,0xa5,sizeof output);
            data_cache_hit_writeback_invalidate(&raw,sizeof raw);
            data_cache_hit_writeback_invalidate(&packed,sizeof packed);
            data_cache_hit_writeback_invalidate(activation,sizeof activation);
            data_cache_hit_writeback_invalidate(scales,sizeof scales);
            data_cache_hit_writeback_invalidate(&output,sizeof output);
            open_profile();
            const observation o = measure(project,bytes);
            const bool restored = close_profile();
            all_restored &= restored;
            const checks c = verify();
            const unsigned pi_bad = inspect_packet(bytes);
            const bool ok = restored && !(c.dots|c.logits|c.guards|c.inputs|pi_bad);
            const raw_count r = o.raw;
            emit_profile(id,restored);
            debugf("V6R,CASE,id=%u,fixture=%s,arm=%c,first=%u,bytes=%u,issue=%u,work=%u,tail=%u,total=%u\n",
                   id,name,arm,j == 0,bytes,r.work_start-r.start,r.tail_start-r.work_start,
                   r.end-r.tail_start,r.end-r.start);
            debugf("V6R,STAMP,id=%u,start=%u,work_start=%u,work_end=%u,end=%u\n",
                   id,r.start,r.work_start,r.tail_start,r.end);
            debugf("V6R,PI,id=%u,wr_len=%u,len=%u,len_end=%u,first=0x%08x,last=0x%08x,final=0x%08x,busy=%u,busy_lo=%u,idle_hi=%u\n",
                   id,bytes ? bytes-1 : 0,o.len,o.len_end,o.first,o.last,o.final,o.busy,o.busy_lo,o.idle_hi);
            debugf("V6R,CHECK,id=%u,dots=%u,logits=%u,dot_bad=%u,logit_bad=%u,guard_bad=%u,input_bad=%u,pi_bad=%u,ok=%u\n",
                   id,ROWS*COLS/GROUP,ROWS,c.dots,c.logits,c.guards,c.inputs,pi_bad,ok);
            errors += !ok;
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6R,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),CASES,errors,all_restored);
    hold();
}
