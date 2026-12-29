/* TBJ2. Only the gate/up executor uses this backend. The serial guest
 * owns its entire context, pages and exact RDRAM landing until release. */
static struct v8c_list transfer;
static struct v8g_session session;
typedef struct {
    unsigned lists, issued, joined, payloads;
    uint64_t setup, stop, settle, gate, up, exposed, cache, pi, concurrent;
} list_totals;
static list_totals total, history[4];

static void check_sp(void)
{
    if ((*SP_STATUS&(SP_STATUS_HALTED|SP_STATUS_DMA_FULL|SP_STATUS_DMA_BUSY))!=SP_STATUS_HALTED)
        v8c_retain(&controller,161);
}
static int list_begin(void *ctx,void *dst,const uint32_t lba[8],bool overlap)
{
    (void)ctx;
    transfer=(struct v8c_list){0};
    return v8c_list_begin(&transfer,&controller,dst,lba,overlap);
}
static int list_read(void *ctx,uint32_t lba,void *dst)
{
    (void)ctx;
    return v8c_list_read(&transfer,lba,dst);
}
static int list_finish(void *unused)
{
    (void)unused;
    if (transfer.active) (void)v8c_list_finish(&transfer);
    /* v8g_finish independently rejects partial operations and faults. */
    return transfer.handback ? 0 : -1;
}

bool tbj_get(unsigned layer,const struct v8x_batch *batch,const struct v8x_op *op,
             const void **payload,bool (*lookup)(void *,unsigned,enum v8a_role,
                                                unsigned,unsigned,struct v8a_band *))
{
    static struct v8g_ops ops;
    check_sp();
    if (owner!=5 || !phase_index || phase_index>2) return false;
    uint64_t start=get_ticks();
    if (!session.active) {
        ops=(struct v8g_ops){lookup,list_begin,list_read,list_finish};
        if (v8g_begin(&session,&ops,NULL,&packed_span,1,PACKED_SIZE,layer,batch,
                      tbmd_packet(),PACKET,true)) return false;
        total.setup+=get_ticks()-start;
    }
    if (v8g_read(&session,op,payload) || *payload!=tbmd_packet()) return false;
    ++ready_count;
    ++current.reads;
    window *w=&clocks[phase_index][5];
    ++w->reads;
    ++w->chunks;
    w->sectors+=56;
    w->reader+=get_ticks()-start;
    return true;
}

bool tbj_drop(const struct v8x_op *op)
{
    check_sp();
    return !v8g_release(&session,op);
}

bool tbj_end(void)
{
    check_sp();
    uint64_t start=get_ticks();
    int rc=v8g_finish(&session,true);
    if (session.active || !transfer.handback) v8c_retain(&controller,162);
    if (rc || controller.failure) return false;
    total.stop+=get_ticks()-start;
    total.settle+=transfer.settle;
    ++total.lists;
    total.issued+=transfer.tail;
    total.joined+=transfer.head;
    total.payloads+=transfer.reads;
    uint64_t poll=0,cache=0,pi=0;
    for (unsigned j=0;j<8;j++) {
        if (j&1) total.up+=transfer.elapsed[j];
        else total.gate+=transfer.elapsed[j];
        poll+=transfer.poll[j];
    }
    for (unsigned j=0;j<16;j++) {
        cache+=transfer.cache[j];
        pi+=transfer.pi[j];
        if (j%4==0) total.concurrent+=transfer.pi[j];
    }
    total.exposed+=poll;
    total.cache+=cache;
    total.pi+=pi;
    window *w=&clocks[phase_index][5];
    w->sd+=poll;
    w->pi+=pi;
    w->transport+=poll+cache+pi;
    w->reader+=get_ticks()-start;
    return true;
}

static void list_sample(unsigned i)
{
    history[i]=total;
    /* PHASE counts paid landing requests and SD sectors. STATE remains
     * the ordinary controller only. LIST reports exact additional work. */
    struct v8_image_c *p=&mark[i].c;
    p->calls+=total.payloads;
    p->sectors+=total.issued*112;
    p->sd_ticks+=total.exposed;
    p->cache_ticks+=total.cache;
    p->pi_ticks+=total.pi;
}
static void list_report(unsigned i)
{
    const list_totals *a=&history[i],*b=a+1;
#define DIFF(field) ((unsigned long long)(b->field-a->field))
    debugf(TAG ",LIST,i=%u,lists=%u,issued=%u,joined=%u,payloads=%u,setup=%llu,stop=%llu,settle=%llu\n",
        i,b->lists-a->lists,b->issued-a->issued,b->joined-a->joined,b->payloads-a->payloads,
        DIFF(setup),DIFF(stop),DIFF(settle));
    debugf(TAG ",SPAN,i=%u,gate=%llu,up=%llu,exposed=%llu,cache=%llu,pi=%llu,early=%llu\n",
        i,DIFF(gate),DIFF(up),DIFF(exposed),DIFF(cache),DIFF(pi),DIFF(concurrent));
#undef DIFF
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
