/* SD read errors in a LIST session. Put into v8_image_c_roll.h by
 * sd_retry.py; the other guests halt on the first error, as before.
 *
 * The hardware checks a CRC on every sector and stops the list at the failed
 * job; HEAD names it and the jobs before it are good. Both callers look at LIST
 * with PI idle, so the list is stopped, started again and given the jobs from
 * the failed one on. A list starts at ring slot 0, so `first` is the running
 * count that now lies there. The first error keeps the clock, any later one
 * drops it to V8R_SLOW_START for the rest of the run. */
#ifndef V8R_TRIES
#define V8R_TRIES 4u                    /* failures of one job before the halt */
#endif
static struct {
    uint32_t start,echo,first,errors,slow,at,tries,lba,ticks;
    uint32_t job[64][4];                /* by running count: what was posted */
} v8r={.start=V8R_START,.echo=V8R_ECHO};
#define V8R_START v8r.start
#define V8R_ECHO v8r.echo
#define V8R_SLOT(n) (((n)-v8r.first)&63u)

static void __attribute__((noinline)) v8c_roll_retry(struct v8_image_c *c,uint32_t raw)
{
    uint32_t t=v8c_clock(),bad=v8c_roll.head+(((raw>>16)-V8R_SLOT(v8c_roll.head))&63u);
    uint32_t left=v8c_roll.posted-bad;
    if (!left || left>63u || sc64aux_pi_reset_count()!=v8c_roll.epoch) v8c_retain(c,252);
    v8r.tries=v8r.errors && v8r.at==bad ? v8r.tries+1u : 1u;
    if (v8r.tries>=V8R_TRIES) v8c_retain(c,252);
    v8r.at=bad;
    v8r.lba=v8r.job[bad&63u][3];
    if (v8r.errors++) {
        v8r.slow=1;
        V8R_START=V8R_SLOW_START;
        V8R_ECHO=V8R_SLOW_ECHO;
    }
    v8c_poke(c,V8C_LIST,0);
    while (v8c_peek(c,V8C_LIST)&V8R_BUSY)
        if (v8c_clock()-t>TICKS_FROM_MS(500)) v8c_retain(c,252);
    v8c_poke(c,V8C_LIST,V8R_START);
    if (v8c_peek(c,V8C_LIST)!=V8R_ECHO) v8c_retain(c,252);
    v8c_roll.head=v8r.first=bad;
    for (uint32_t i=0;i<left;i++) {
        for (uint32_t k=0;k<4;k++) v8c_poke(c,V8R_RING+16*i+4*k,v8r.job[(bad+i)&63u][k]);
        v8c_poke(c,V8R_TAIL,i+1u);
    }
    v8r.ticks+=v8c_clock()-t;
}
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
