"""One bus transfer for neighbouring PI reads: exact edits to v8_image_c_queue.h, and their host test.
    apply(text) -> text        call it on the queue header where the build makes its other edits
    its host test is joinreads_edit.py in t64-sim's folder (timed card, bus and interrupts)
The items of the queue stay as they are. A start takes the next item and up to VQ_SPAN-1 more whose source and landing go on where it ends and that could start as well.
vq.run counts the items of the running transfer, vq.run_next those of the armed one. While the CPU waits, vq_early gives out an item whose bytes are all in RDRAM.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
def one(s,a,b):
    if s.count(a)!=1: raise ValueError(f'{s.count(a)} times: {a[:70]}')
    return s.replace(a,b)
def apply(s,span=4):
    s=one(s,"/* An event build (queue_events.inc) defines these hooks. */\n",f"""/* The most items in one transfer, and how far past an item's end the PI must be before the item counts as landed. */
#ifndef VQ_SPAN
#define VQ_SPAN {span}u
#endif
#define VQ_PAST 128u
static uint32_t vq_spans=1;             /* main() raises it after the first token, whose waits a longer transfer lengthens */
/* An event build (queue_events.inc) defines these hooks. */
""")
    s=one(s,"    volatile bool busy;\n","    volatile bool busy;\n    volatile uint32_t run,run_next;     /* items in the running and in the armed transfer */\n")
    s=one(s,"/* The read after the running one, if","""/* Item i can start. How many can go with it in one transfer, and their bytes. */
static inline uint32_t vq_span(uint32_t i,uint32_t *bytes)
{
    const struct vq_pi_item *p=&vq.pi[VQ_AT(i)];
    uint32_t n=1,sum=p->bytes,put=vq.pi_put,sd=vq.sd_done,released=vq.released;
    while (n<vq_spans && i+n!=put) {
        const struct vq_pi_item *q=&vq.pi[VQ_AT(i+n)];
        if (!q->bytes || q->source!=p->source+sum || (uint8_t *)q->ram!=(uint8_t *)p->ram+sum ||
            q->sd>sd || q->need>released || vq_due(i+n)) break;
        sum+=q->bytes;
        ++n;
    }
    *bytes=sum;
    return n;
}
/* The read after the running one, if""")
    s=one(s,"    uint32_t i=vq.pi_done+1;\n    vq_next.ram=NULL;\n","    uint32_t i=vq.pi_done+vq.run,bytes;\n    vq_next.ram=NULL;\n    vq.run_next=0;\n")
    s=one(s,"    vq_next.last=p->bytes-1;\n","    vq.run_next=vq_span(i,&bytes);\n    vq_next.last=bytes-1;\n")
    s=one(s,"    uint32_t issued=v8c_clock();\n#ifdef VQ_QUICK\n","    uint32_t issued=v8c_clock(),bytes;\n    vq.run=vq_span(vq.pi_done,&bytes);\n#ifdef VQ_QUICK\n")
    s=one(s,"    pi[3]=p->bytes-1;\n","    pi[3]=bytes-1;\n")
    s=one(s,"    dma_read_raw_async(p->ram,p->source,p->bytes);\n","    dma_read_raw_async(p->ram,p->source,bytes);\n")
    # the end of a transfer ends all its items; an event build still sees one start and one end for each
    done="    {0}for (uint32_t k=vq.run;k>1;k--) {{ VQ_EVENT(VR_PI_START); VQ_EVENT(VR_PI_END); }}\n"
    s=one(s,"    VQ_EVENT(VR_PI_END);\n    vq.busy_ticks+=t-vq.since;\n","    VQ_EVENT(VR_PI_END);\n"+done.format('')+"    vq.busy_ticks+=t-vq.since;\n")
    s=one(s,"    vq.pi_done=vq.pi_done+1;\n    ++vq.irqs;\n    vq_pass();\n","    vq.pi_done=vq.pi_done+vq.run;\n    vq.irqs+=vq.run;\n    vq.run=0;\n    vq_pass();\n")
    s=one(s,"    VQ_EVENT(VR_PI_END);\n    vq.busy_ticks+=end-vq.since;\n","    VQ_EVENT(VR_PI_END);\n"+done.format('')+"    vq.busy_ticks+=end-vq.since;\n")
    s=one(s,"    vq.pi_done=vq.pi_done+1;\n    ++vq.irqs;\n    VQ_EVENT(VR_PI_START);\n","    vq.pi_done=vq.pi_done+vq.run;\n    vq.irqs+=vq.run;\n    vq.run=vq.run_next;\n    VQ_EVENT(VR_PI_START);\n")
    s=one(s,"vq.pi_done+1!=vq.pi_put","vq.pi_done+vq.run!=vq.pi_put")
    s=one(s,"    if (after<=vq.pi_done+1) {          /* due when the running read ends */\n","    if (after<vq.pi_done+vq.run+vq.run_next || after<=vq.pi_done+vq.run) {  /* due when the running transfer ends, or inside the armed one */\n")
    s=one(s,"vq.pi_done+(vq.busy ? 1u : 0u)","vq.pi_done+(vq.busy ? vq.run : 0u)")
    s=one(s,"/* Wait for PI read i (counted","""/* The first item of a running transfer has landed when the PI writes behind it. n64brew, Peripheral Interface:
 * PI_DRAM_ADDR moves on as each block of up to 128 bytes is written to RDRAM. */
static inline void vq_early(void)
{
#ifdef VQ_QUICK
    if (vq.run<2) return;
    uint32_t status=vq_hold();
    if (vq.busy && vq.run>1) {
        const struct vq_pi_item *p=&vq.pi[VQ_AT(vq.pi_done)];
        uint32_t past=(*(volatile uint32_t *)0xa4600000u&0xffffffu)-(((uint32_t)(uintptr_t)p->ram&0xffffffu)+p->bytes);
        if (past>=VQ_PAST && past<0x800000u) {
            VQ_EVENT(VR_PI_END);
            VQ_EVENT(VR_PI_START);
            vq.pi_done=vq.pi_done+1;
            vq.run=vq.run-1;
            ++vq.irqs;
        }
    }
    vq_let(status);
#endif
}

/* Wait for PI read i (counted""")
    s=one(s,"    if (vq.pi_done>i) return;\n    struct v8_image_c *c=vq.owner;\n    if (i>=vq.pi_put)","    if (vq.pi_done<=i) vq_early();\n    if (vq.pi_done>i) return;\n    struct v8_image_c *c=vq.owner;\n    if (i>=vq.pi_put)")
    s=one(s,"    while (vq.pi_done<=i) {\n        vq_poll();\n","    while (vq.pi_done<=i) {\n        vq_early();\n        if (vq.pi_done>i) break;\n        vq_poll();\n")
    return s

def count(s):
    """--count-joins, after apply(): how many reads joined the one before them, and why the next one did not."""
    s = one(s, "static inline uint32_t vq_span(", "static __attribute__((noinline)) uint32_t vq_span(")
    s=one(s,"static uint32_t vq_spans=1;","/* joined; next one: none queued, other source, other place, not off the card, place in use, due, limit, disabled */\n"
          "static uint32_t vq_joins[9],vq_why,vq_why_next;\n"
          "static __attribute__((noinline)) void vq_joined(uint32_t n,uint32_t why) { if (n && why) { vq_joins[0]+=n-1u; ++vq_joins[why]; } }\nstatic uint32_t vq_spans=1;")
    s=one(s,"        if (!q->bytes || q->source!=p->source+sum || (uint8_t *)q->ram!=(uint8_t *)p->ram+sum ||\n"
          "            q->sd>sd || q->need>released || vq_due(i+n)) break;\n",
          "        vq_why=!q->bytes || q->source!=p->source+sum ? 2u : (uint8_t *)q->ram!=(uint8_t *)p->ram+sum ? 3u :\n"
          "               q->sd>sd ? 4u : q->need>released ? 5u : vq_due(i+n) ? 6u : 0u;\n        if (vq_why) break;\n")
    s=one(s,"    *bytes=sum;\n    return n;\n","    if (vq_spans<2u) vq_why=8u;\n    else if (n==vq_spans) vq_why=7u;\n    else if (i+n==put) vq_why=1u;\n    *bytes=sum;\n    return n;\n")
    s=one(s,"    vq.run_next=vq_span(i,&bytes);\n","    vq.run_next=vq_span(i,&bytes);\n    vq_why_next=vq_why;\n")
    s=one(s,"    vq.run=vq_span(vq.pi_done,&bytes);\n","    vq.run=vq_span(vq.pi_done,&bytes);\n    vq_joined(vq.run,vq_why);\n")
    return one(s,"    vq.run=vq.run_next;\n","    vq.run=vq.run_next;\n    vq_joined(vq.run,vq_why_next);\n")

def report(data):
    """native.c: attribute transfers to token phases using the WAVEQ brackets."""
    data = one(data, "static void vs_start(void)\n{\n",
               """static uint32_t vs_joins[JP_PHASES+1][9];
static __attribute__((noinline)) void vs_join_mark(void)
{
    memset(vq_joins,0,sizeof vq_joins);
}
static __attribute__((noinline)) void vs_join_save(unsigned phase)
{
    for (unsigned i=0;i<9;i++) vs_joins[phase][i]+=vq_joins[i];
}
static void vs_start(void)
{
""")
    data = one(data, "    vs_mark=vs_sample();\n",
               "    vs_mark=vs_sample();\n    vs_join_mark();\n")
    data = one(data, "    t->step+=now.step-vs_mark.step;\n",
               "    t->step+=now.step-vs_mark.step;\n    vs_join_save(rh.phase);\n")
    key = "        const struct vs_total *t=&vs_total[i];\n"
    return one(data, key, key+"""        const uint32_t *j=vs_joins[i];
        debugf(TAG ",JOINS,i=%u,joined=%u,none=%u,source=%u,place=%u,card=%u,used=%u,due=%u,limit=%u,disabled=%u\\n",
               i,(unsigned)j[0],(unsigned)j[1],(unsigned)j[2],(unsigned)j[3],(unsigned)j[4],
               (unsigned)j[5],(unsigned)j[6],(unsigned)j[7],(unsigned)j[8]);
""")

# Author · t64-sim · Claude Opus 5.6 · 2a9e64f1-3045-4107-9a93-fa38059a35d3; build option by t64-kernels
