/* One first-down event per routed batch in layer zero. All timestamps
 * are phase-relative Count. No extra PI/SD reads and no output in flight. */
struct op6_visit {
    unsigned phase,expert,wave,src,lba,release,begin,end,tail,seen,head,ready,enter;
    unsigned issue,status,poll,busy,idle,ack,restore,ret,consume,session,seq,page,slot,wait,admit;
};
static struct op6_visit op6_rows[24+4], *op6;
static unsigned op6_n,op6_base,op6_session,op6_wave;
static inline unsigned op6_now(void) { return v8c_clock()-op6_base; }
static inline bool op6_match(unsigned lba) { return op6 && op6->lba==lba; }

void op6_released(void) { if (op6) op6->release=op6_now(); }
void op6_begin(void) { if (op6) op6->begin=op6_now(); }
void op6_end(void) { if (op6) op6->end=op6_now(); }
void op6_consume(void)
{
    if (op6) {
        op6->consume=op6_now();
        op6=NULL;
    }
}

static void op6_joined(unsigned lba,unsigned issue,unsigned status,unsigned poll,
                       unsigned busy,unsigned idle,unsigned ack,unsigned restore)
{
    if (!op6_match(lba)) return;
    op6->issue=issue-op6_base;
    op6->status=status;
    op6->poll=poll-op6_base;
    op6->busy=busy&1u;
    op6->idle=idle-op6_base;
    op6->ack=ack-op6_base;
    op6->restore=restore-op6_base;
}
