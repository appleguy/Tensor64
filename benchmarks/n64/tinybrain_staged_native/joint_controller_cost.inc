/* A single CPU dispatches a synchronous native fragment. PI waits are nested
 * in the transport bracket. No debug output or extra MMIO while it is live. */
struct jcpu_bin {
    uint64_t callback, dot, select, poll, busy;
    unsigned fragments, bytes, routes, joins, pending;
};
static struct jcpu_bin jcpu[sizeof clocks/sizeof clocks[0]][sizeof clocks[0]/sizeof clocks[0][0]];
static uint32_t jcpu_start;

void jcpu_enter(void) { jcpu_start=v8c_clock(); }
void jcpu_leave(unsigned bytes)
{
    uint32_t elapsed=v8c_clock()-jcpu_start;
    struct jcpu_bin *b=&jcpu[phase_index][owner];
    b->callback+=elapsed;
    b->fragments++;
    b->bytes+=bytes;
}
void jcpu_dot(void) { jcpu_start=v8c_clock(); }
void jcpu_select(void)
{
    uint32_t boundary=v8c_clock();
    jcpu[phase_index][owner].dot+=boundary-jcpu_start;
    jcpu_start=boundary;
}
void jcpu_end(void)
{
    uint32_t elapsed=v8c_clock()-jcpu_start;
    struct jcpu_bin *b=&jcpu[phase_index][owner];
    b->select+=elapsed;
    b->routes++;
}
static void jcpu_poll(unsigned elapsed,unsigned pending)
{
    struct jcpu_bin *b=&jcpu[phase_index][owner];
    b->joins++;
    b->poll+=elapsed;
    if (pending) {
        b->pending++;
        b->busy+=elapsed;
    }
}
static void jcpu_report(unsigned end)
{
    for (unsigned i=0;i<end;i++)
    for (unsigned op=0;op<sizeof clocks[0]/sizeof clocks[0][0];op++) {
        const struct jcpu_bin *b=&jcpu[i][op];
        if (!b->fragments && !b->joins && !b->routes) continue;
        debugf(TAG ",CPU,i=%u,op=%u,n=%u,bytes=%u,cb=%llu,routes=%u,dot=%llu,sel=%llu,"
               "joins=%u,pending=%u,poll=%llu,busy=%llu\n",i,op,b->fragments,b->bytes,
               (unsigned long long)b->callback,b->routes,(unsigned long long)b->dot,
               (unsigned long long)b->select,b->joins,b->pending,
               (unsigned long long)b->poll,(unsigned long long)b->busy);
    }
}

/* tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1 */
