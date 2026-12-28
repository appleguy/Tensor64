int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_signed_pi","v6signedpi27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 signed PI"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!reserve_destination() || !pipe_profile_init())
        fail("setup");
    debugf("V6X,BOOT,build=v6signedpi27,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(),CASES);

    unsigned errors = 0;
    for (unsigned k = 0; k < LAYOUTS; ++k) {
        const layout l = layouts[k];
        const shape p = shapes[l.shape_id];
        const unsigned bytes = packed_bytes(p);
        if (!valid_geometry(k,bytes))
            fail("packet_geometry");
        make_packet(l,true);
        repack(p);
        prepare(p);
        if (!select_format(p,l.fixed))
            fail("next_format");
        memcpy(expected_packet,&packed,bytes);

        make_packet(l,false);
        unsigned mark = count();
        repack(p);
        unsigned repack_time = count()-mark;
        mark = count();
        prepare(p);
        data_cache_hit_writeback(acts6,p.slabs*single6.act);
        unsigned act_time = count()-mark;
        mark = count();
        if (!select_format(p,l.fixed))
            fail("resident_format");
        data_cache_hit_writeback(&packed,bytes);
        repack_time += count()-mark;

        mark = count();
        submit(0x1000,q6_start,(unsigned)(q6_end-q6_start),false);
        wait_sp(DMA_FLAGS,0);
        unsigned setup = count()-mark;
        reference(p);
        const uint32_t before = input_digest(p,&single6,bytes);
        debugf("V6X,PREP,shape=%s,scale=%s,bytes=%u,repack=%u,act=%u,setup=%u\n",
               p.name,l.scale,bytes,repack_time,act_time,setup);

        const char *schedule = arms(l);
        for (unsigned j = 0; schedule[j]; ++j) {
            const placement *m = bank_at(l,j) == 'd' ? &dual6 : &single6;
            if (!one_case(p,m,k,j,schedule[j],bytes,before,l.scale))
                ++errors;
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6X,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),completed,errors,all_restored);
    hold();
}
