/* One in-flight request, two nonoverlapping physical banks. Build a bounded
 * FIFO for a known phase. No projected routes, speculative traffic, retained
 * experts, token lookahead or changed math. Check every read at consumption. */
typedef struct {uint32_t src, size;} l1_issue;
typedef struct {
    l1_issue desc[16];
    unsigned next, count;
} l1_stream;
static l1_stream queue_state;

static void l1_list(unsigned id,unsigned plane,int split) {
    const l1_tensor *m=tensors+id;
    if (m->ram) return;
    REQUIRE(plane<m->planes);
    unsigned groups=m->cols/64,cap=96/groups,rows=m->rows/32;
    unsigned p=m->cart+plane*groups*rows*1032;
    for (unsigned start=0;start<rows;) {
        unsigned count=rows-start;
        if (count>cap) count=cap;
        if (split && start==12) count=3;
        REQUIRE(count && queue_state.count<16);
        unsigned size=count*groups*1032;
        queue_state.desc[queue_state.count++]=(l1_issue){p,size};
        start+=count;
        p+=size;
    }
}
static inline void l1_submit(unsigned index) {
    l1_issue q=queue_state.desc[queue_state.next];
    REQUIRE(q.size<=L1_BANK0_BYTES);
    l1_pi_start(l1_bus(q.src,q.size),(index&1)?L1_BANK1:L1_BANK0,q.size);
}
static inline void l1_phase_open(void) {
    REQUIRE(queue_state.next==queue_state.count);
    queue_state.next=queue_state.count=0;
}
static void l1_fixed_plan(l1_work *w,unsigned block) {
    l1_phase_open();
    for (unsigned i=0;i<4;i++) l1_list(attention_id[block][i],0,0);
    for (unsigned i=0;i<3;i++) l1_list(feed_id[block][i],0,0);
    REQUIRE(queue_state.count==(block==1?16u:8u));
    l1_submit(w->commands);
}
static void l1_routed_plan(l1_work *w,unsigned site) {
    l1_phase_open();
    for (unsigned slot=0;slot<2;slot++)
        for (unsigned op=0;op<3;op++)
            l1_list(feed_id[4+site%5][op],w->routed[site][slot],slot && op==2);
    REQUIRE(queue_state.count==13);
    l1_submit(w->commands);
}
static inline void l1_consume(l1_work *w,unsigned src,unsigned size) {
    REQUIRE(queue_state.next<queue_state.count);
    l1_issue q=queue_state.desc[queue_state.next++];
    REQUIRE(q.src==src && q.size==size);
    l1_pi_finish();
    /* The preceding l1_stripes returned only after that bank's RSP consumer
     * halted. Its old bank may now receive the following request. */
    if (queue_state.next<queue_state.count) l1_submit(w->commands+1);
}
