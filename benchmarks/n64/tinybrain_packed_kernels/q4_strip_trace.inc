/* Diagnostic translation unit only. These are CPU Count observations.
 * No fabricated start/end for SP-owned DMA inside the running strip. */
static unsigned qs_issue,qs_size,qs_addr,qs_kind,qs_launch,qs_on,qs_fold;
static unsigned qs_events,qs_sequence,qs_starts;
static struct qs_record {
    unsigned kind,index,bytes,lo,poll,hi,ready;
} qs_log[112];

static void qs_event(unsigned kind,unsigned index,unsigned bytes,unsigned lo,
                     unsigned poll,unsigned hi,unsigned ready)
{
    if (qs_events<112)
        qs_log[qs_events]=(struct qs_record){kind,index,bytes,lo,poll,hi,ready};
    ++qs_events;
}

static void qs_observed(unsigned target,unsigned poll,unsigned hi,unsigned ready)
{
    if (!target) {
        qs_event(qs_kind,qs_addr,qs_size,qs_issue,poll,hi,ready);
    } else if (target & SP_STATUS_HALTED) {
        qs_event('h',qs_starts++,0,qs_launch,poll,hi,ready);
    } else {
        qs_event('s',qs_sequence++,0,poll,poll,hi,ready);
    }
}

void qs_begin(void)
{
    qs_events=qs_sequence=qs_starts=qs_fold=0;
    qs_on=1;
}

unsigned qs_report(unsigned arm,unsigned slabs,unsigned start,unsigned end)
{
    qs_on=0;
    unsigned bad=0,folds=0,commands=0,bytes=0;
    const unsigned n=8*slabs;
    if (qs_events>112) return 1;
    for (unsigned i=0;i<qs_events;++i) {
        struct qs_record e=qs_log[i];
        bad+=(e.hi-start>end-start || e.poll-start>e.hi-start || e.lo-start>e.poll-start);
        if (e.kind=='f') bad+=e.index!=folds++;
        if (e.kind=='i' || e.kind=='o') {
            ++commands;
            bytes+=e.bytes;
        }
        debugf("QS,E,%u,%u,%c,%u,%u,%u,%u,%u,%u\n",slabs,arm,(int)e.kind,
               e.index,e.bytes,e.lo-start,e.poll-start,e.hi-start,e.ready);
    }
    bad+=folds!=n || qs_starts!=(arm?1u:n) || qs_sequence!=(arm==2?8u:0u);
    bad+=commands!=(arm?2u:2+slabs+2*n);
    debugf("QS,D,slabs=%u,arm=%u,events=%u,starts=%u,signals=%u,folds=%u,cpu_dma=%u,bytes=%u,bad=%u\n",
           slabs,arm,qs_events,qs_starts,qs_sequence,folds,commands,bytes,bad);
    return bad;
}
