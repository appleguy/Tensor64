/* Native controller adapter for an already complete resident head. */
static volatile unsigned hp_mode=HP_MODE;
static struct {
    bool active, consuming;
    unsigned issued;
    uint32_t consumer_start, prior_project;
} hp_scan;
static struct hp_counts {
    unsigned reads,ahead,slot0,slot1,bytes,tail,busy;
    uint64_t issue,span,wait,project,busy_window;
} hp_counts[5];

static void *hp_ram(unsigned ordinal)
{
    return hp_slot(ordinal) ? hp_second : tbmd_packet();
}

bool hp_open(void)
{
    if (hp_scan.active || v8c_hp_pending()) v8c_retain(&controller,231);
    if (rh.phase<=1) return false;
    if (owner!=9 || rh.phase>4 || rh.filled!=HP_COUNT || rh.visited ||
        v8c_ahead_pending() || !MR_SP_JOINED)
        v8c_retain(&controller,231);
    hp_scan.active=true;
    hp_scan.prior_project=0;
    return true;
}

static void hp_submit(unsigned i)
{
    unsigned source;
    bool hit;
    void *dst=hp_ram(i);
    uintptr_t first=(uintptr_t)tbmd_packet(), second=(uintptr_t)hp_second;
    if (!hp_scan.active || owner!=9 || !MR_SP_JOINED || i>=HP_COUNT ||
        hp_slot(i)!=(i&1u) || v8c_hp_pending() || v8c_ahead_pending() ||
        ((first|second)&63u) ||
        !(first+65536u<=second || second+65536u<=first) ||
        rh_address(hp_lba(i),hp_sectors(i),&source,&hit)!=1 || !hit || source!=hp_cart(i))
        v8c_retain(&controller,231);
    uint32_t start=v8c_clock();
    tbmt_read_begin();
    if (v8c_hp_start(&controller,hp_lba(i),hp_sectors(i),source,dst))
        v8c_retain(&controller,231);
    tbmt_read_end();
    /* The matching join publishes the one logical reader call. */
    --clocks[phase_index][owner].reads;
    hp_counts[rh.phase].issue+=v8c_clock()-start;
    hp_scan.issued=i;
}

const void *hp_read(unsigned i)
{
    if (!hp_scan.active || hp_scan.consuming || owner!=9 || i!=rh.visited ||
        i>=HP_COUNT || !MR_SP_JOINED)
        v8c_retain(&controller,231);
    bool early=v8c_hp_pending();
    if (!early) hp_submit(i);
    if (hp_scan.issued!=i) v8c_retain(&controller,231);

    unsigned bytes=hp_sectors(i)*512u;
    void *dst=hp_ram(i);
    tbmt_read_begin();
    if (v8c_hp_join(&controller,hp_lba(i),hp_sectors(i),hp_cart(i),dst))
        v8c_retain(&controller,231);
    rh_publish(true,bytes);
    packet_ready(&controller,dst,bytes);
    tbmt_read_end();

    struct hp_counts *a=&hp_counts[rh.phase];
    ++a->reads;
    if (hp_slot(i)) ++a->slot1;
    else ++a->slot0;
    a->bytes+=bytes;
    if (hp_next(i)==HP_COUNT) ++a->tail;
    a->span+=v8c_hp.span;
    a->wait+=v8c_hp.wait;
    if (v8c_hp.busy) {
        ++a->busy;
        if (early) a->busy_window+=hp_scan.prior_project;
    }

    hp_scan.consuming=true;
    unsigned next=hp_next(i);
    if (next!=HP_COUNT && (next!=i+1u || hp_slot(next)==hp_slot(i)))
        v8c_retain(&controller,231);
    if (hp_mode==1 && next!=HP_COUNT) {
        hp_submit(next);
        ++a->ahead;
    }
    hp_scan.consumer_start=v8c_clock();
    return dst;
}

void hp_release(void)
{
    if (!hp_scan.active || !hp_scan.consuming || !MR_SP_JOINED)
        v8c_retain(&controller,231);
    hp_scan.prior_project=v8c_clock()-hp_scan.consumer_start;
    hp_counts[rh.phase].project+=hp_scan.prior_project;
    hp_scan.consuming=false;
}

void hp_close(void)
{
    if (!hp_scan.active || hp_scan.consuming || v8c_hp_pending() ||
        rh.visited!=HP_COUNT || !MR_SP_JOINED)
        v8c_retain(&controller,231);
    hp_scan.active=false;
}

void hp_abort(void)
{
    if (hp_scan.active || v8c_hp_pending()) v8c_retain(&controller,231);
}

static void hp_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct hp_counts *a=&hp_counts[i];
        debugf(TAG ",HEADPI,i=%u,reads=%u,ahead=%u,slot0=%u,slot1=%u,bytes=%u,tail=%u,busy=%u,issue=%llu,span=%llu,wait=%llu,project=%llu,busy_window=%llu\n",
               i,a->reads,a->ahead,a->slot0,a->slot1,a->bytes,a->tail,a->busy,
               (unsigned long long)a->issue,(unsigned long long)a->span,
               (unsigned long long)a->wait,(unsigned long long)a->project,
               (unsigned long long)a->busy_window);
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
