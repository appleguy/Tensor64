static bool trace_report(const char *mode, const char *reason, unsigned memory)
{
    emit("TBTR,PLAN,build=tbtr28,memory=%u,context=128,prompt=%u,layers=1,arms=serial/overlap,cap=%u,hz=%" PRIu64 "\n",
         memory, PROMPT_COUNT, TRACE_CAP, (uint64_t)CLOCK_HZ);
    const bool verified = !strcmp(reason, "trace") && trace_validate();
    for (unsigned arm = 0; arm < TRACE_ARMS; ++arm) {
        const struct trace_arm *a = &trace_arms[arm];
        for (unsigned id = 0; id < a->count; ++id) {
            const struct trace_request *r = &trace_ring[arm][id];
            emit("TBTR,REQ,arm=%u,id=%u,lba=%u,sectors=%u,cart=0x%08x,dram=0x%08x,edge=%u,sd=0x%08x,pi=%d,mask=%u\n",
                 arm, id, (unsigned)r->lba, (unsigned)r->sectors,
                 (unsigned)r->cart, (unsigned)r->dram, (unsigned)r->edge,
                 (unsigned)r->status, r->pi_result, r->mask);
            for (unsigned e = 0; e < EVENTS; ++e)
                if (r->mask & (1u << e))
                    emit("TBTR,EVENT,arm=%u,id=%u,kind=%s,t=%" PRIu64 "\n",
                         arm, id, event_name[e], r->time[e]);
        }
        emit("TBTR,CHECK,arm=%u,lo=%" PRIu64 ",hi=%" PRIu64 ",requests=%u,lost=%u,local=%u,matrix=%u,expert=%u,rc=%d\n",
             arm, a->lo, a->hi, a->count, a->lost, a->local, a->matrix, a->expert, a->rc);
    }
    emit("TBTR,IDLE,checked=%u,boot=0x%08x,terminal=0x%08x,guards=%u,idle=%u,error=%u,denied=%u\n",
         pi_checked, (unsigned)boot_pi, (unsigned)terminal_pi, guards_ok, idle_safe, fault, denied);
    bool ok = restored && idle_safe && !fault && !denied && (unsupported || verified);
    emit("TBTR,END,mode=%s,reason=%s,parity=%u,release=%d,reopen=%d,restored=%u,ok=%u\n",
         mode, reason, trace_match, release, reopen, restored && idle_safe, ok);
    return ok;
}
