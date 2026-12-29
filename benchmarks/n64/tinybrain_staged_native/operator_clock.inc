/* Single-threaded synchronous callbacks. Choose exactly one outer owner.
 * The reader includes transfer, memcpy, callbacks and adapter bookkeeping. */
typedef struct {
    uint64_t wall, reader, copy, transport, sd, pi;
    unsigned reads, chunks, sectors;
} window;
static window clocks[3][11];
static unsigned phase_index, owner;
static uint64_t last_tick, reader_start, copy_start, sd_start, pi_start, rail_start;
static unsigned chunks_start, sectors_start;

static uint64_t rail_now(void)
{
    return controller.select_ticks + controller.sd_ticks + controller.cache_ticks +
           controller.arm_ticks + controller.pi_ticks + controller.join_ticks + controller.restore_ticks;
}

void tbmt_switch(unsigned op)
{
    uint64_t now=get_ticks();
    clocks[phase_index][owner].wall+=now-last_tick;
    last_tick=now;
    owner=op;
}

static void tbmt_mark(unsigned i,uint64_t tick)
{
    if (i) clocks[i-1][owner].wall+=tick-last_tick;
    last_tick=tick;
    phase_index=i;
    owner=0;
}

void tbmt_read_begin(void)
{
    reader_start=get_ticks();
    rail_start=rail_now();
    sd_start=controller.sd_ticks;
    pi_start=controller.pi_ticks;
    chunks_start=controller.calls;
    sectors_start=controller.sectors;
}

void tbmt_read_end(void)
{
    window *w=&clocks[phase_index][owner];
    w->reads++;
    w->chunks+=controller.calls-chunks_start;
    w->sectors+=controller.sectors-sectors_start;
    w->sd+=controller.sd_ticks-sd_start;
    w->pi+=controller.pi_ticks-pi_start;
    w->transport+=rail_now()-rail_start;
    w->reader+=get_ticks()-reader_start;
}

void tbmt_copy_begin(void) { copy_start=get_ticks(); }
void tbmt_copy_end(void) { clocks[phase_index][owner].copy+=get_ticks()-copy_start; }

static void report_ops(unsigned i)
{
    for (unsigned op=0;op<11;op++) {
        const window *w=&clocks[i][op];
        debugf("TBMT,OP,i=%u,op=%u,wall=%llu,reader=%llu,copy=%llu,rail=%llu,sd=%llu,pi=%llu,reads=%u,chunks=%u,sectors=%u\n",
               i,op,(unsigned long long)w->wall,(unsigned long long)w->reader,
               (unsigned long long)w->copy,(unsigned long long)w->transport,
               (unsigned long long)w->sd,(unsigned long long)w->pi,w->reads,w->chunks,w->sectors);
    }
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
