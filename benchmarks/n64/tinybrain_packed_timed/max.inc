/* CPU-only callback in the test image. Never touch PI or SP from this hook.
 * All output arrays are disjoint and held through prefix verification. */
typedef struct { unsigned lo,hi,best,word; } scan_event;
static scan_event scans[TIMED_CASES][N];
static unsigned trial_id,origin,pending,selected,scanned;
static float high;
static bool deferred(unsigned k) { return k%4==1 || k%4==2; }

static __attribute__((noinline,noclone)) void select_band(unsigned i)
{
    scan_event *event=&scans[trial_id][i];
    event->lo=tbpt_count()-origin;
    unsigned best=selected;
    float maximum=high;
    const float *x=outputs[i].out;
    for (unsigned j=0;j<descriptor(i).rows;++j) {
        if (best==UINT32_MAX || x[j]>maximum) {
            best=i*104+j;
            maximum=x[j];
        }
    }
    selected=best;
    high=maximum;
    event->best=best;
    event->word=bits(maximum);
    ++scanned;
    event->hi=tbpt_count()-origin;
}

void tbmx_after_launch(void)
{
    if (pending<N) {
        select_band(pending);
        pending=N;
    }
}

static bool verified(unsigned k)
{
    unsigned first=0, ties=0;
    float maximum=oracle_rows[0][0];
    if (scanned!=N || pending!=N) return false;
    for (unsigned i=0;i<N;++i) {
        for (unsigned j=0;j<descriptor(i).rows;++j) {
            float y=oracle_rows[i][j];
            if (y>maximum) {
                maximum=y;
                first=i*104+j;
                ties=0;
            }
            if (y==maximum) ++ties;
        }
        if (scans[k][i].best!=first || scans[k][i].word!=bits(maximum)) return false;
    }
    if (tape) return first>=728 && ties==1;
    return first/104==2 && ties==2 && oracle_rows[5][first%104]==maximum;
}

static void report_scan(unsigned k,unsigned i)
{
    scan_event *s=&scans[k][i];
    debugf("TBMX,SCAN,k=%u,i=%u,lo=%u,hi=%u,best=%u,word=0x%08x\n",
           k,i,s->lo,s->hi,s->best,s->word);
}
