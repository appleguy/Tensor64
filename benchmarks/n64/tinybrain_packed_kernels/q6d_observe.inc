/* Q6H sibling only. One exclusive decode grant covers the whole HALF
 * matrix, including time spent obtaining and returning packets. */
static const volatile unsigned q6h_choice
    __attribute__((used, section(".data.q6h_choice"))) = Q6H_WORD;
static const unsigned char q6h_layers[] = { Q6H_LAYERS };
enum { Q6H_COUNT = sizeof q6h_layers, Q6H_BANDS = 12 };
static struct q6h_bin {
    unsigned n, calls, fall, reuse, dma, kicks, prep, work, tail, drain, wall;
} q6h_bins[3][Q6H_COUNT], *q6h_active;
static struct tb_q6d_run q6h_run;
static struct {
    struct tb_pk_sp *sp;
    struct tb_pk_input *input;
    unsigned start, grant, generation, fan, calls, row, lane;
    bool prepared, hot;
} q6h;
unsigned q6h_row, q6h_dma, q6h_kicks, q6h_tail;
bool q6h_timing;

static inline unsigned q6h_now(void)
{
    unsigned n;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     : "=r"(n) :: "memory");
    return n;
}

bool q6h_open(struct tb_pk_sp *sp, struct tb_pk_input *input,
              unsigned layer, unsigned count, unsigned first)
{
    if (q6h_active || q6h_run.owner) return false;
    if (rh.phase==1) return true;
    unsigned start=q6h_now(), i=0;
    while (i<Q6H_COUNT && q6h_layers[i]!=layer) ++i;
    if (rh.phase<2 || rh.phase>4 || i==Q6H_COUNT || first>=count ||
        !MR_SP_JOINED || sp->failed || sp->loaded || q6h.grant==UINT32_MAX ||
        q6h.generation==UINT32_MAX) return false;
    q6h_active=&q6h_bins[rh.phase-2][i];
    q6h.start=start;
    q6h.sp=sp;
    q6h.input=input+first;
    ++q6h.grant;
    q6h.fan=count-first;
    q6h.hot=(q6h_choice & 1u) && count==1 && first==0;
    q6h.prepared=false;
    q6h.row=q6h.lane=q6h.calls=q6h_dma=q6h_kicks=q6h_tail=0;
    q6h_timing=true;
    return true;
}

void q6h_prepared(void)
{
    if (!q6h_active) return;
    ++q6h.generation;
    q6h.prepared=true;
    q6h_active->prep+=q6h_now()-q6h.start;
}

static bool q6h_project(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                        const void *packet, size_t bytes, unsigned rows, float *out)
{
    if (!q6h_active)
        return rh.phase==1 && tb_pk_project_q6_down(sp,input,packet,bytes,rows,out);
    unsigned begin=q6h_now();
    if (!q6h.prepared || sp!=q6h.sp || input!=q6h.input+q6h.lane ||
        q6h_row!=q6h.row || q6h_row>=64*Q6H_BANDS)
        return false;
    bool ok=q6h.hot ?
        tb_pk_q6d_step(&q6h_run,sp,input,packet,bytes,rows,out,q6h.generation,
                       q6h.grant,q6h.fan,q6h_row/64) :
        tb_pk_project_q6_down(sp,input,packet,bytes,rows,out);
    if (!ok) return false;
    ++q6h.calls;
    if (++q6h.lane==q6h.fan) {
        q6h.lane=0;
        q6h.row+=64;
    }
    q6h_active->work+=q6h_now()-begin;
    return true;
}

/* drain is the existing wrapped callback, also on faults. Do not clear the
 * owner before a joined drain. Never count an incomplete or failed epoch. */
bool q6h_close(struct tb_pk_sp *sp, bool success, bool (*drain)(struct tb_pk_sp *))
{
    struct q6h_bin *b=q6h_active;
    if (!b) return drain(sp);
    if (sp!=q6h.sp) return false;
    unsigned begin=q6h_now();
    bool joined=q6h_run.owner ? tb_pk_q6d_finish(&q6h_run,drain) : drain(sp);
    if (!joined) {
        q6h.prepared=false; /* a later cleanup cannot publish this epoch */
        return false;
    }
    q6h_timing=false;
    q6h_active=NULL;
    if (!success || sp->failed || sp->loaded || !q6h.prepared ||
        q6h.calls!=Q6H_BANDS*q6h.fan || q6h_kicks!=2*q6h.calls ||
        q6h_dma!=(q6h.hot ? 2 : q6h_kicks)) return false;
    ++b->n;
    b->calls+=q6h.calls;
    b->fall+=((q6h_choice & 1u) && !q6h.hot) ? q6h.calls : 0;
    b->reuse+=q6h.hot ? q6h.calls-1 : 0;
    b->dma+=q6h_dma;
    b->kicks+=q6h_kicks;
    b->tail+=q6h_tail;
    unsigned end=q6h_now();
    b->drain+=end-begin;
    b->wall+=end-q6h.start;
    return true;
}

static void q6h_report(unsigned end)
{
    for (unsigned i=2; i<end && i<=4; ++i) {
        for (unsigned j=0; j<Q6H_COUNT; ++j) {
            const struct q6h_bin *b=&q6h_bins[i-2][j];
            debugf(TAG ",Q6H,i=%u,l=%u,hot=%u,n=%u,calls=%u,fall=%u,reuse=%u,"
                   "dma=%u,bytes=%u,kicks=%u,prep=%u,work=%u,tail=%u,drain=%u,wall=%u\n",
                   i,(unsigned)q6h_layers[j],q6h_choice & 1u,b->n,b->calls,
                   b->fall,b->reuse,b->dma,288*b->dma,b->kicks,b->prep,
                   b->work,b->tail,b->drain,b->wall);
        }
    }
}

/* rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1 */
