/* Instrument only the separately built wait guest. Control calls retain
 * the same dispatch branches but skip Count reads and counters. */
typedef struct {
    unsigned calls, busy, sum, longest, lower, longest_lower, first, after_max;
    unsigned dma_calls, dma_busy, dma_sum, ready_sum;
    unsigned folds, fold_sum, final_fold;
} wait_record;
extern wait_record *tbws;

#ifdef TBWS_KERNEL
wait_record *tbws;

static bool observed_wait(unsigned mask,unsigned target)
{
    if (!tbws) return wait_sp(mask,target);
    const unsigned start=pk_count();
    unsigned prior=start,last=0;
    bool pending=false;
    while ((*SP_STATUS & mask)!=target) {
        last=prior-start;
        pending=true;
        prior=pk_count();
        if (prior-start>TICKS_FROM_MS(250)) return false;
    }
    const unsigned dt=pk_count()-start;
    wait_record *r=tbws;
    if (target&SP_STATUS_BROKE) {
        if (r->calls==0) r->first=dt;
        else if (dt>r->after_max) r->after_max=dt;
        ++r->calls;
        r->busy+=pending;
        r->sum+=dt;
        r->lower+=last;
        if (dt>r->longest) r->longest=dt;
        if (last>r->longest_lower) r->longest_lower=last;
    } else if (mask==DMA_MASK) {
        ++r->dma_calls;
        r->dma_busy+=pending;
        r->dma_sum+=dt;
    } else {
        r->ready_sum+=dt;
    }
    return true;
}

#define OBSERVE_FOLD(final,expr) do { \
    wait_record *r_=tbws; \
    unsigned begin_=r_?pk_count():0; \
    expr; \
    if (r_) { \
        unsigned dt_=pk_count()-begin_; \
        ++r_->folds; r_->fold_sum+=dt_; \
        if (final) r_->final_fold=dt_; \
    } \
} while (0)
#else
static wait_record records[18][2];
static void report_waits(unsigned id)
{
    for (unsigned j=0;j<2;++j) {
        wait_record *t=&records[id][j];
        debugf("TBWS,WAIT,id=%u,k=%u,n=%u,busy=%u,sum=%u,max=%u,lower=%u,lmax=%u,first=%u,next=%u,dma=%u,dbusy=%u,dsum=%u,ready=%u,folds=%u,fold=%u,final=%u\n",
            id,j+2,t->calls,t->busy,t->sum,t->longest,t->lower,t->longest_lower,
            t->first,t->after_max,t->dma_calls,t->dma_busy,t->dma_sum,t->ready_sum,
            t->folds,t->fold_sum,t->final_fold);
    }
}
#endif
