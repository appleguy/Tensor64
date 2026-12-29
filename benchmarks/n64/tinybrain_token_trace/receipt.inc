    emit("TBTP,TRACE,step=1,live=24,input=%d,output=%d,lo=%" PRIu64 ",hi=%" PRIu64
         ",requests=%u,lost=%u,phases=%u,phase_lost=%u,cap=%u\n",
         trace_input, trace_output, trace_lo, trace_hi, trace_count, trace_lost,
         phase_count, phase_lost, TRACE_CAP);
    emit("TBTP,SENSE,cpu=bracket,rsp=none,pi=observed,sd=observed,cart=lease,fpga=unsensed,rdram=lease,wire=unsensed\n");
    for (unsigned i = 0; i < phase_count; ++i)
        emit("TBTP,CORE,id=%u,kind=%u,layer=%u,lo=%" PRIu64 ",hi=%" PRIu64 "\n",
             i, trace_phases[i].kind, trace_phases[i].index, trace_phases[i].lo, trace_phases[i].hi);
    for (unsigned i = 0; i < trace_count; ++i) {
        const struct trace_request *r = &trace_records[i];
        emit("TBTP,REQ,id=%u,rail=%u,lba=%u,sectors=%u,cart=0x%08x,dram=0x%08x,edge=%u,sd=0x%08x,rc=%d,mask=%u\n",
             i, r->rail, (unsigned)r->lba, (unsigned)r->sectors, (unsigned)r->cart,
             (unsigned)r->dram, r->edge, (unsigned)r->status, r->pi_result, r->mask);
        if (r->rail == STAGED) {
            emit("TBTP,WIRE,id=%u,sd_lo=%" PRIu64 ",sd_hi=%" PRIu64 ",sd_result=%" PRIu64
                 ",pi_lo=%" PRIu64 ",pi_hi=%" PRIu64 ",pi_idle=%" PRIu64 ",pi_join=%" PRIu64 "\n",
                 i, r->time[SD_LO], r->time[SD_HI], r->time[SD_RESULT],
                 r->time[PI_LO], r->time[PI_HI], r->time[PI_IDLE], r->time[PI_JOIN]);
        } else {
            emit("TBTP,SDK,id=%u,lo=%" PRIu64 ",hi=%" PRIu64 "\n",
                 i, r->time[SDK_LO], r->time[SDK_HI]);
        }
        emit("TBTP,USE,id=%u,lo=%" PRIu64 ",hi=%" PRIu64 ",last=%" PRIu64 "\n",
             i, r->time[USE_LO], r->time[USE_HI], r->time[LAST_USE]);
    }
    emit("TBTP,TRACE_WAIT,sd_polls=%" PRIu64 ",pi_polls=%" PRIu64
         ",progress=%" PRIu64 ",tail=%" PRIu64 ",complete=%u\n",
         trace_polls_sd, trace_polls_pi, trace_progress, trace_tail, trace_complete());
