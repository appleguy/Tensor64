/* Lifecycle accounting stays separate from the four-page action counters.
 * Snapshot only at joined token edges; the close bracket includes settle. */
static struct jvs_sample {
    uint32_t posted, head, joined, singletons, refreshes;
    uint64_t bytes, select, wait;
} jvs_edges[6];

static uint64_t jvs_bytes;

static void jvs_begin(void)
{
    if (!MR_SP_JOINED || jv.kind) v8c_retain(&controller,232);
    v8c_roll_begin_pi(&controller,tbmd_packet(),V8R_SIZE,
                      JVR_PI_RAMS==2 ? hp_second : NULL,JVR_PI_RAMS==2 ? V8R_SIZE : 0);
}

static void jvs_boundary(void)
{
    if (!v8c_roll.owner || jv.kind || !MR_SP_JOINED || v8c_hp_pending() ||
        v8c_ahead_pending() || v8c_roll_pending() || v8c_roll.serial_sectors ||
        v8c_roll.grant[0].key || v8c_roll.grant[1].key ||
        v8c_roll.posted!=v8c_roll.joined || v8c_roll.posted!=v8c_roll.head)
        v8c_retain(&controller,232);
}

static void jvs_capture(unsigned i)
{
    jvs_boundary();
    if (i>=sizeof(jvs_edges)/sizeof(jvs_edges[0])) v8c_retain(&controller,232);
    jvs_edges[i]=(struct jvs_sample){
        v8c_roll.posted,v8c_roll.head,v8c_roll.joined,v8c_roll.singletons,
        v8c_roll.refreshes,jvs_bytes,v8c_roll.serial_select,v8c_roll.serial_wait
    };
}

static void jvs_finish(void)
{
    jvs_boundary();
    if (controller.failure) v8c_retain(&controller,232);
    v8c_roll_finish(&controller);
}

static void jvs_report(unsigned end)
{
    for (unsigned i=0;i<=end;i++) {
        const struct jvs_sample *s=&jvs_edges[i];
        debugf(TAG ",SESSION_EDGE,i=%u,posted=%u,head=%u,joined=%u,singletons=%u,bytes=%llu,select=%llu,wait=%llu,refresh=%u\n",
               i,(unsigned)s->posted,(unsigned)s->head,(unsigned)s->joined,(unsigned)s->singletons,(unsigned long long)s->bytes,
               (unsigned long long)s->select,(unsigned long long)s->wait,(unsigned)s->refreshes);
    }
    debugf(TAG ",SESSION,open=1,close=1,posted=%u,head=%u,joined=%u,singletons=%u,bytes=%llu,wraps=%u,refresh=%u,setup=%llu,publish=%llu,wait=%llu,singleton_select=%llu,singleton_wait=%llu,finish=%llu,settle=%llu\n",
           (unsigned)v8c_roll.posted,(unsigned)v8c_roll.head,(unsigned)v8c_roll.joined,(unsigned)v8c_roll.singletons,
           (unsigned long long)jvs_bytes,(unsigned)(v8c_roll.posted/64u),(unsigned)v8c_roll.refreshes,
           (unsigned long long)v8c_roll.setup,(unsigned long long)v8c_roll.publish,
           (unsigned long long)v8c_roll.wait,(unsigned long long)v8c_roll.serial_select,
           (unsigned long long)v8c_roll.serial_wait,(unsigned long long)v8c_roll.close,
           (unsigned long long)v8c_roll.settle);
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1 */
