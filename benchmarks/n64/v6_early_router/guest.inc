typedef struct { unsigned start, norm_end, scores_end, select_end, end; } endpoints;

static __attribute__((noinline,noclone)) endpoints measure(char arm, unsigned k)
{
    void (*score)(void) = arm == 'o' ? scores_interleaved : scores_exact;
    const unsigned start = SNAPSHOT(early_begin);
    norm_exact();
    const unsigned norm_end = SNAPSHOT(early_norm_end);
    score();
    const unsigned scores_end = SNAPSHOT(early_scores_end);
    select_exact(k);
    const unsigned select_end = SNAPSHOT(early_select_end);
    unsigned end = select_end;
    if (arm == 'p') {
        probabilities();
        end = SNAPSHOT(early_end);
    }
    return (endpoints){start,norm_end,scores_end,select_end,end};
}

static inline unsigned raw(void)
{
    unsigned t;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(t) :: "memory");
    return t;
}

static void cal(void)
{
    unsigned min = UINT32_MAX, max = 0;
    for (unsigned i = 0; i < 32; ++i) {
        const unsigned start = raw();
        const unsigned delta = raw()-start;
        if (delta < min)
            min = delta;
        if (delta > max)
            max = delta;
    }
    debugf("V6E,CAL,min=%u,max=%u\n",min,max);
}

static void cold(void)
{
    data_cache_hit_writeback_invalidate(residual,sizeof residual);
    data_cache_hit_writeback_invalidate(norm_weights,sizeof norm_weights);
    data_cache_hit_writeback_invalidate(router_weights,sizeof router_weights);
    data_cache_hit_writeback_invalidate(normalized,sizeof normalized);
    data_cache_hit_writeback_invalidate(logits,sizeof logits);
    data_cache_hit_writeback_invalidate(&result,sizeof result);
    MEMORY_BARRIER();
}

static unsigned run(unsigned f)
{
    unsigned failures = 0;
    const char *name = f ? "ties" : "regular";
    prepare(f != 0);
    oracle();
    for (unsigned j = 0; j < sizeof arms-1; ++j) {
        const unsigned id = f*(sizeof arms-1)+j;
        const char arm = arms[j];
        const unsigned k = arm == 'p' ? POST : EARLY;
        cold();
        const endpoints t = measure(arm,k);
        const errors bad = verify(k,arm == 'p');
        const bool ok = !(bad.norm|bad.scores|bad.rank|bad.prob);
        char ranks[EARLY*3+1];
        unsigned used = 0;
        for (unsigned i = 0; i < k; ++i) {
            const unsigned e = result.rank[i];
            if (i)
                ranks[used++] = '/';
            if (e >= EXPERTS) {
                ranks[used++] = '?';
                continue;
            }
            if (e >= 10)
                ranks[used++] = '0'+e/10;
            ranks[used++] = '0'+e%10;
        }
        ranks[used] = '\0';
        debugf("V6E,CASE,id=%u,fixture=%s,arm=%c,k=%u,cold=1,norm=%u,scores=%u,select=%u,prob=%u,wall=%u\n",
               id,name,arm,k,t.norm_end-t.start,t.scores_end-t.norm_end,
               t.select_end-t.scores_end,t.end-t.select_end,t.end-t.start);
        debugf("V6E,STAMP,id=%u,start=%u,norm_end=%u,scores_end=%u,select_end=%u,end=%u\n",
               id,t.start,t.norm_end,t.scores_end,t.select_end,t.end);
        debugf("V6E,CHECK,id=%u,rank=%s,norm_bad=%u,score_bad=%u,rank_bad=%u,prob_bad=%u,ok=%u\n",
               id,ranks,bad.norm,bad.scores,bad.rank,bad.prob,ok);
        failures += !ok;
    }
    return failures;
}

int main(void)
{
    t64_crash_recovery_install();
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_init("v6_early_router","v6early28");
    debugf("V6E,BOOT,build=v6early28,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(),CASES);
    debugf("V6E,PLAN,arms=%s,rows=%u,cols=%u,be_bytes=%u,early_k=%u,post_k=%u\n",
           arms,EXPERTS,D,WBYTES,EARLY,POST);
    cal();
    const unsigned first = run(0);
    const unsigned second = run(1);
    const unsigned total = first+second;
    t64_status_update(&(t64_status_data){.phase="Done",.verification=total ? "FAIL" : "PASS"});
    debugf("V6E,END,cases=%u,errors=%u\n",CASES,total);
    for (;;) wait_ms(10);
}
