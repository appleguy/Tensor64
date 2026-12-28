int main(void)
{
    static const char implementations[] = "cttccttc";
    static const char arms[] = "iiaaaaii";
    t64_crash_recovery_install();
    t64_status_init("v6_value_q8","v6val27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 Q8 value"});
    if (!reserve_destination() || !pipe_profile_init())
        fail("setup");

    debugf("V6V,BOOT,build=v6val27,memory=%u,schema=1,cases=16\n",(unsigned)get_memory_size());
    debugf("V6V,PLAN,arms=ci/ti/ta/ca/ca/ta/ti/ci,repeats=2,rows=64,cols=768,bytes=52224,"
           "cart=0x10081000,dram=0x00600040,cache=cold\n");

    prepare();
    reference();
    unsigned errors = 0;
    for (unsigned i = 0; i < CASES; ++i) {
        const unsigned k = i%8;
        const char impl = implementations[k], arm = arms[k];
        void (*const project)(void) = impl == 'c' ? project_scalar : project_table;
        const unsigned bytes = arm == 'a' ? PAYLOAD : 0;
        memset((void *)(pi_destination-GUARD),0xa5,CAPACITY+2*GUARD);
        memset(&output,0xa5,sizeof output);
        data_cache_hit_writeback_invalidate(&current,sizeof current);
        data_cache_hit_writeback_invalidate(&input,sizeof input);
        data_cache_hit_writeback_invalidate(&output,sizeof output);
        data_cache_hit_invalidate((void *)byte_float,sizeof byte_float);
        open_profile();
        const observation o = measure(project,bytes);
        const bool restored = close_profile();
        all_restored &= restored;
        const checks c = verify();
        const unsigned pi_bad = inspect_packet(bytes);
        const bool ok = restored && !(c.logits|c.guards|c.inputs|pi_bad);
        const raw_count r = o.raw;

        emit_profile(i,restored);
        debugf("V6V,CASE,id=%u,impl=%c,arm=%c,first=%u,bytes=%u,issue=%u,work=%u,tail=%u,total=%u\n",
               i,impl,arm,(unsigned)(i == 0),bytes,
               r.work_start-r.start,r.tail_start-r.work_start,r.end-r.tail_start,r.end-r.start);
        debugf("V6V,STAMP,id=%u,start=%u,work_start=%u,work_end=%u,end=%u\n",
               i,r.start,r.work_start,r.tail_start,r.end);
        debugf("V6V,PI,id=%u,len=%u,len_end=%u,first=0x%08x,last=0x%08x,final=0x%08x,busy=%u,busy_lo=%u,idle_hi=%u\n",
               i,o.len,o.len_end,o.first,o.last,o.final,o.busy,o.busy_lo,o.idle_hi);
        debugf("V6V,CHECK,id=%u,logits=64,logit_bad=%u,guard_bad=%u,input_bad=%u,pi_bad=%u,ok=%u\n",
               i,c.logits,c.guards,c.inputs,pi_bad,ok);
        errors += !ok;
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6V,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),CASES,errors,all_restored);
    hold();
}
