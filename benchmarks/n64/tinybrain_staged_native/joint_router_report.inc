extern struct jrt_row jrt_rows[12];
extern const volatile unsigned jrt_mode;
unsigned jrt_now(void) { return (unsigned)get_ticks(); }
bool jrt_idle(void) { return MR_SP_JOINED; }
void jrt_fault(void) { v8c_retain(&controller,234); __builtin_unreachable(); }

static void jrt_report(void)
{
    for (unsigned l=0;l<12;++l) {
        const struct jrt_row *b=&jrt_rows[l];
        char ids[23*6+1];
        for (unsigned i=0;i<b->n;++i)
            for (unsigned k=0;k<6;++k)
                ids[6*i+k]="0123456789abcdef"[(b->ids[i]>>(20-4*k))&15];
        ids[6*b->n]=0;
        debugf(TAG ",RT,l=%u,mode=%u,n=%u,pack=%u,cert=%u,rsp=%u,rescore=%u,cpu=%u,accept=%u,reject=%u,full=%u,loads=%u,load_ticks=%u,close=%u\n",
               l,jrt_mode,b->n,b->pack,b->cert,b->rsp,b->rescore,b->cpu,b->accept,b->reject,b->full,b->loads,b->load_ticks,b->close);
        debugf(TAG ",RID,l=%u,ids=%s\n",l,ids);
    }
}
