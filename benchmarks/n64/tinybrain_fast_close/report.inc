static bool report(const char *mode, const char *reason, unsigned memory)
{
    const struct observation *obs[] = {&before_close, &after_exit, &post};
    const char *labels[] = {"before", "exit", "reopen"};
    emit("TBFC,BOOT,build=tbfc28,memory=%u,boot=0x%08x,available=%u\n",
         memory, (unsigned)profile_boot, fast_available);
    for (unsigned i = 0; i < 3; ++i)
        emit("TBFC,PI,at=%s,tuple=0x%08x,status=0x%08x,armed=%u\n",
             labels[i], (unsigned)obs[i]->tuple, (unsigned)obs[i]->pi, (unsigned)obs[i]->armed);
    emit("TBFC,OFF,sampled=%u,raw=0x%08x,pi_after=0x%08x,restored=%u,error=%u,denied=%u\n",
         sampled, (unsigned)value, (unsigned)pi_after, fast_restored, fast_error, denied);
    const struct measure *m = &phases[INIT];
    bool exact = !strcmp(reason, "checked") && m->calls == 2 && m->sectors == 3 &&
                 !m->errors && transport[1].calls == 1 && transport[1].sectors == 2 &&
                 sampled && !before_close.armed && before_close.tuple == profile_boot;
    bool ok = restored && !fast_error && !denied && (unsupported || exact);
    emit("TBFC,END,mode=%s,reason=%s,generated=0,positions=23,calls=%u,sectors=%u,release=%d,reopen=%d,restored=%u,ok=%u\n",
         mode, reason, (unsigned)m->calls, (unsigned)m->sectors, release, reopen, restored, ok);
    return ok;
}
