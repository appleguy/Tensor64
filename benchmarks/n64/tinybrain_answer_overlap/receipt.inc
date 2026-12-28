    emit("TBAO,MAP,scratch=0x%08x,page=%u,guard=%u,max=%u,enabled=%u\n",
         (unsigned)scratch, PAGE, STAGE_SECTOR, MAX_SECTORS, enabled);
    emit("TBAO,CONFIG,rom=0x%08x,dd=0x%08x,isv=0x%08x\n",
         (unsigned)cfg_rom, (unsigned)cfg_dd, (unsigned)cfg_isv);
    emit("TBAO,IO,model=%" PRIu64 ",sectors=%" PRIu64 ",sdk=%" PRIu64 ",sdk_sectors=%" PRIu64
         ",sd=%" PRIu64 ",sd_sectors=%" PRIu64 ",pi=%" PRIu64 ",pi_bytes=%" PRIu64 "\n",
         stats.calls, stats.sectors, stats.sdk_calls, stats.sdk_sectors,
         stats.sd_calls, stats.sd_sectors, stats.pi_calls, stats.pi_bytes);
    emit("TBAO,EDGE,kind=local,offers=%" PRIu64 ",sd=%" PRIu64 ",pi=%" PRIu64 "\n",
         stats.offers[LOCAL], stats.sd[LOCAL], stats.pi[LOCAL]);
    emit("TBAO,EDGE,kind=matrix,offers=%" PRIu64 ",sd=%" PRIu64 ",pi=%" PRIu64 "\n",
         stats.offers[MATRIX], stats.sd[MATRIX], stats.pi[MATRIX]);
    emit("TBAO,EDGE,kind=expert,offers=%" PRIu64 ",sd=%" PRIu64 ",pi=%" PRIu64 "\n",
         stats.offers[EXPERT_EDGE], stats.sd[EXPERT_EDGE], stats.pi[EXPERT_EDGE]);
    emit("TBAO,WAIT,sd_polls=%" PRIu64 ",pi_polls=%" PRIu64 ",work=%" PRIu64
         ",tail=%" PRIu64 ",drain=%" PRIu64 "\n",
         stats.sd_poll, stats.pi_poll, stats.work, stats.tail, stats.drain);
    emit("TBAO,IDLE,checked=%u,boot=0x%08x,terminal=0x%08x,guards=%u,idle=%u,error=%u,denied=%u\n",
         pi_checked, (unsigned)boot_pi, (unsigned)terminal_pi, guards_ok, idle_safe, fault, denied);
    const bool transport_ok = !fault && !denied;
