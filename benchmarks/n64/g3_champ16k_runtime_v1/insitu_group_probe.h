/* Experimental probe: repeat the real 512x512 GEMV with live operands. */
static bool chain_quiesce(void);
static void chain_resume(void);
typedef struct {
    uint32_t mode, repeat, start, end, pi_start, pi_end, groups, pass, errors;
    uint32_t transfers_start, transfers_end;
} g3_insitu_record;
static g3_insitu_record g3_insitu_records[32];
static unsigned g3_insitu_count, g3_insitu_rejected;
static uint8_t g3_insitu_reference[512 * 4] __attribute__((aligned(64)));
static int16_t g3_insitu_exp_act[E_MAXCOLS] __attribute__((aligned(64)));
static int32_t g3_insitu_exp_sums[(E_MAXCOLS + 63) / 64] __attribute__((aligned(64)));
static bool g3_insitu_sample(const e_mat *m, const e_quant *q) {
    if (g3_insitu_count == 32 || stream.model_pass_index < 127 ||
        m->rows != 512 || m->cols != 512 || !p5_active) return true;
    unsigned pair = g3_insitu_count / 2;
    unsigned mode = (g3_insitu_count + pair) & 1u;
    unsigned repeat = 1u << ((pair / 2) & 3u);
    if (mode && (!chain.pending || !(PI_REG_STATUS & PI_STATUS_BUSY))) return true;
    const int16_t *act; const int32_t *sums;
    if (!e_quant_exp_inputs(q, m->cols, m->scale_exp, g3_insitu_exp_act, g3_insitu_exp_sums, &act, &sums)) return false;
    kernel_cache_inv(raw, m->rows * 4u);
    memcpy(g3_insitu_reference, raw, m->rows * 4u);
    if (!mode && !chain_quiesce()) return false;
    g3_insitu_record r = {0};
    r.mode=mode; r.repeat=repeat; r.groups=repeat*(m->rows/32)*(m->cols/64);
    r.pass=stream.model_pass_index;
    disable_interrupts();
    r.pi_start=!!(PI_REG_STATUS & PI_STATUS_BUSY);
    r.transfers_start=(uint32_t)stream.transfers;
    enable_interrupts();
    r.start=TICKS_READ();
    kernel_cache_wb((void *)act,m->cols*sizeof(*act));
    kernel_cache_wb((void *)sums,(m->cols/64)*sizeof(*sums));
    for (unsigned i=0;i<repeat;i++)
        rspq_write(scaled_overlay, 1, w7_phys24(m->codes), w7_phys24(act), w7_phys24(raw), m->rows,
                   w7_phys24(m->scales), w7_phys24(sums), m->cols/64, 0);
    rspq_flush(); rspq_wait();
    r.end=TICKS_READ();
    disable_interrupts();
    r.pi_end=!!(PI_REG_STATUS & PI_STATUS_BUSY);
    r.transfers_end=(uint32_t)stream.transfers;
    enable_interrupts();
    kernel_cache_inv(raw, m->rows * 4u);
    r.errors=memcmp(g3_insitu_reference,raw,m->rows*4u)!=0;
    if (!mode) chain_resume();
    if (r.errors) return false;
    if ((mode && (!r.pi_start || !r.pi_end || r.transfers_start != r.transfers_end)) ||
        (!mode && (r.pi_start || r.pi_end))) {
        ++g3_insitu_rejected;
        return true;
    }
    g3_insitu_records[g3_insitu_count++]=r;
    return true;
}
static void g3_insitu_dump(void) {
    for (unsigned i=0;i<g3_insitu_count;i++) {
        const g3_insitu_record *r=&g3_insitu_records[i];
        w7_log("T64BENCH,G3_INSITU,index=%u,mode=%u,repeat=%u,groups=%u,pass=%u,start=%u,end=%u,pi_start=%u,pi_end=%u,transfers_start=%u,transfers_end=%u,errors=%u\n",
               i,r->mode,r->repeat,r->groups,r->pass,r->start,r->end,r->pi_start,r->pi_end,r->transfers_start,r->transfers_end,r->errors);
    }
    w7_log("T64BENCH,G3_INSITU_DONE,count=%u,rejected=%u\n",g3_insitu_count,g3_insitu_rejected);
}
