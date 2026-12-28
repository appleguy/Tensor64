int main(void)
{
    static const char *const arms[] = {
        "h1", "i1", "i2", "h2", "h2", "i2", "i1", "h1", "i1", "i2",
    };
    t64_crash_recovery_install();
    t64_status_init("v6_scale_real","v6scale27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Q6 scale"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    debugf("V6Q,BOOT,build=v6scale27,memory=%u\n",(unsigned)get_memory_size());
    debugf("V6Q,PLAN,shapes=dn6/head6,arms=h1/i1/i2/h2/h2/i2/i1/h1,edge=single/dual,rows=64/104\n");
    log_dmem(&single6);
    log_dmem(&dual6);
    submit(0x1000,q6_start,(unsigned)(q6_end-q6_start),false);
    wait_sp(DMA_FLAGS,0);

    for (unsigned k = 0; k < sizeof shapes/sizeof *shapes; ++k) {
        const shape p = shapes[k];
        const unsigned n = tile_count(p);
        const unsigned packed_size = n*sizeof(tile6);
        for (unsigned j = 0; j < sizeof arms/sizeof *arms; ++j) {
            const bool fixed = arms[j][0] == 'i';
            const placement *m = arms[j][1] == '2' ? &dual6 : &single6;
            if (j == 0 || j == 8) {
                edge_fixture = j == 8;
                make_fixture(p);
                repack(p);
                prepare(p);
                reference(p);
            }
            if (!select_format(p,fixed))
                fail("scale");
            data_cache_hit_writeback(&packed,packed_size);
            data_cache_hit_writeback(acts6,p.slabs*m->act);
            const uint32_t inputs_before = input_digest(p,m,packed_size);
            poison();
            data_cache_hit_writeback_invalidate(returned,sizeof returned);
            poison_dmem();
            submit(CONST_AT,q6_const,sizeof q6_const,false);
            wait_sp(DMA_FLAGS,0);
            if (*PI_STATUS & 3u)
                fail("pi_busy_before");
            const endpoints t = sweep(p,m);
            if (*PI_STATUS & 3u)
                fail("pi_busy_after");
            const unsigned guards = dmem_check(p,m,n);
            const unsigned input = input_digest(p,m,packed_size) != inputs_before;
            const checks c = verify(p);
            const unsigned errors = c.raw+c.logits+c.guards+guards+input;
            debugf("V6Q,CASE,case=%u,shape=%s,mode=%s,banks=%u,edge=%u,rows=%u,cols=%u,tiles=%u,"
                   "start=%u,prime_end=%u,tail_start=%u,end=%u\n",
                   completed,p.name,fixed ? "fixed" : "half",m->banks,(unsigned)edge_fixture,
                   p.rows,p.slabs*K,n,t.start,t.prime_end,t.tail_start,t.end);
            debugf("V6Q,CHECK,case=%u,raw=%u,logits=%u,errors=%u,guards=%u,dmem=%u,input=%u\n",
                   completed,n*LANES,p.rows,errors,c.guards,guards,input);
            if (errors) {
                debugf("V6Q,FAIL,reason=oracle,raw=%u,logits=%u\n",c.raw,c.logits);
                finish(errors);
            }
            ++completed;
        }
    }
    finish(0);
}
#endif
