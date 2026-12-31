/* One decode token as a stream of events, for the page that says what waits on
 * what. Only an event build includes this file; elsewhere the hooks are empty.
 *
 * An event is 16-bit words: code<<11 | time since the event before, then the
 * code's values. Times are in units of 4 Count ticks. A time of 0x7ff means the
 * next word holds it; VR_PAD carries what does not fit there. queue_events.py
 * decodes the printed log and lists the codes. */
#define T64_EVENTS 1
enum { VR_PAD, VR_OP, VR_END, VR_ROUTED, VR_CARD_APPEND, VR_PI_APPEND, VR_CARD_POST,
       VR_CARD_DONE, VR_PI_START, VR_PI_END, VR_PI_EMPTY, VR_PI_CARD, VR_PI_LANDING,
       VR_CARD_EMPTY, VR_CARD_PAGE, VR_CARD_FULL, VR_WAIT, VR_TAKE, VR_RESIDENT, VR_GIVE,
       VR_FILL, VR_CODE, VR_BLOCK, VR_STEP, VR_ATTEND, VR_KV, VR_PROBE, VR_CUT, VR_DEAD, VR_JOB,
       VR_CODES };
_Static_assert(VR_CODES<=32,"event code");
/* The log lies in attention history rows this run never reaches: 2,816 words of
 * each head's keys from position VR_ROW on, last layer first. */
enum { VR_ROW=40, VR_ROOM=(128-VR_ROW)*32, VR_WORDS=24*VR_ROOM, VR_PHASE=3 };
unsigned vr_on;
extern uint16_t *vr_room(unsigned);
static uint16_t *vr_next;
static unsigned vr_used,vr_drop,vr_pi,vr_card,vr_left;
static uint32_t vr_last,vr_look;

static inline uint32_t vr_now(void) { return C0_COUNT(); }
static inline uint16_t vr_span(uint32_t ticks) { return ticks>>2>0xffffu ? 0xffffu : ticks>>2; }

static inline void vr_word(unsigned w)
{
    if (!vr_left) { vr_next=vr_room(vr_used/VR_ROOM); vr_left=VR_ROOM; }
    *vr_next++=w;
    --vr_left;
    ++vr_used;
}
/* Called from the PI interrupt and from ordinary code. */
void __attribute__((noinline)) vr_put(unsigned code,const uint16_t *value,unsigned count)
{
    uint32_t status=C0_STATUS();
    C0_WRITE_STATUS(status&~1u);
    __asm__ volatile("nop\nnop\nnop\nnop");
    uint32_t t=(vr_now()-vr_last)>>2;
    if (vr_drop || vr_used+count+2u+2u*(t/0xffffu)>VR_WORDS) ++vr_drop;
    else {
        vr_last+=t<<2;
        for (;t>0xffffu;t-=0xffffu) { vr_word(VR_PAD<<11|0x7ffu); vr_word(0xffffu); }
        vr_word(code<<11|(t<0x7ffu ? t : 0x7ffu));
        if (t>=0x7ffu) vr_word(t);
        while (count--) vr_word(*value++);
    }
    C0_WRITE_STATUS(status);
}
static inline void vr_one(unsigned code,unsigned value)
{
    uint16_t v=value;
    vr_put(code,&v,1);
}
void vr_event(unsigned code) { if (vr_on) vr_put(code,NULL,0); }
/* The kernels unit adds up one block's RSP and fold time. */
extern unsigned vr_block(uint16_t *);
static void vr_give(void)
{
    uint16_t v[6];
    if (vr_on && vr_block(v)) vr_put(VR_BLOCK,v,6);
}

static void vr_mark(unsigned phase)
{
    if (vr_on) vr_put(VR_END,NULL,0);
    vr_on=0;
    if (phase!=VR_PHASE || vr_used) return;
    uint16_t v[6];
    vr_block(v);
    vr_last=vr_look=vr_now();
    vr_pi=vr_card=VR_PAD;
    vr_on=1;
    vr_one(VR_OP,0);
}

static void vr_report(void)
{
    static const char hex[]="0123456789abcdef";
    char line[4*48+1];
    unsigned used=vr_used,drop=vr_drop;
    if (JP_PROMPT_TOKENS+phase_index>VR_ROW) drop=~0u; /* the history grew into the log */
    /* What one event costs, measured after the log is final. */
    uint32_t t=vr_last=vr_now();
    for (unsigned i=0;i<64;i++) vr_put(VR_PROBE,NULL,0);
    t=vr_now()-t;
    if (vr_drop>drop) t=0;              /* no room left to measure in */
    debugf(TAG ",EVENTS,i=%u,words=%u,drop=%u,unit=4,hz=46875000,cost64=%u\n",
           VR_PHASE,used,drop,(unsigned)t);
    for (unsigned at=0;at<used;) {
        unsigned from=at,n=0;
        for (;at<used && n<4*48;at++)
            for (int s=12;s>=0;s-=4) line[n++]=hex[vr_room(at/VR_ROOM)[at%VR_ROOM]>>s&15];
        line[n]=0;
        debugf(TAG ",EV,at=%u,%s\n",from,line);
    }
}

#define VQ_EVENT(code) vr_event(code)
#define VQ_EVENT_ONE(code,value) do { if (vr_on) vr_one(code,value); } while (0)
/* Card reads seen finished: since when the last one before was not. */
#define VQ_EVENT_LOOK(count) do { if (vr_on) { \
    uint32_t look=vr_now(); \
    for (unsigned n=count;n--;) vr_one(VR_CARD_DONE,vr_span(look-vr_look)); \
    vr_look=look; } } while (0)
/* A cause, when it changes. */
#define VQ_EVENT_STATE(state,code) do { if (vr_on && state!=(code)) { state=code; vr_put(code,NULL,0); } } while (0)
#define VQ_EVENT_CLEAR(state) (state=VR_PAD)
#define VQ_EVENT_GIVE() vr_give()
#define VQ_EVENT_STEP(ticks) do { if (vr_on) vr_one(VR_STEP,vr_span(ticks)); } while (0)
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
