int main(void)
{
    static const char policy[] = "wsswwssw";
    static const char arms[] = "iiaaaaii";
    t64_crash_recovery_install();
    t64_status_init("v6_body_scale","v6body27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 body scale"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!reserve_destination() || !pipe_profile_init())
        fail("setup");
    if (bits(exact_half(0x8000)) != 0x80000000u ||
        bits(exact_half(0x8001)) != 0xb3800000u ||
        bits(exact_half(0x0001)) != 0x33800000u)
        fail("ieee_scale");
    debugf("V6D,BOOT,build=v6body27,memory=%u,schema=1,cases=24\n",(unsigned)get_memory_size());
    debugf("V6D,PLAN,shapes=q2b10/k10b1/o,arms=wi/si/sa/wa/wa/sa/si/wi,bank=d,"
           "bytes=28416,cart=0x10081000,dram=0x00600040\n");
    build_next_band(shapes[0]);
    memcpy(expected_packet,&packed,BODY_BYTES);

    unsigned errors = 0;
    for (unsigned k = 0; k < SHAPES; ++k) {
        const shape p = shapes[k];
        const unsigned packed_size = packed_bytes(p);
        unsigned exceptions_seen;
        unsigned mark = count();
        if (!valid_geometry(k,packed_size) || !build_current_band(p,k,&exceptions_seen))
            fail("band_geometry");
        data_cache_hit_writeback(&packed,packed_size);
        const unsigned repack_time = count()-mark;
        mark = count();
        prepare(p);
        data_cache_hit_writeback((void *)act_ptr(p,0),p.slabs*dual4.act);
        const unsigned act_time = count()-mark;
        mark = count();
        submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
        wait_sp(DMA_FLAGS,0);
        const unsigned setup = count()-mark;
        reference(p);
        const uint32_t before = input_digest(p,&dual4,packed_size);
        debugf("V6D,PREP,shape=%s,repack=%u,act=%u,setup=%u\n",p.name,repack_time,act_time,setup);
        debugf("V6D,BAND,shape=%s,exceptions=%u,mask=0x%06x\n",p.name,exceptions_seen,(unsigned)exact_tiles);
        for (unsigned j = 0; arms[j]; ++j) {
            selective_scale = policy[j] == 's';
            if (!one_case(p,&dual4,k,j,arms[j],packed_size,before))
                ++errors;
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6D,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),completed,errors,all_restored);
    hold();
}
#endif
