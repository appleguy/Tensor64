/* Phase two only. Pending PI belongs to the issue ordinal, independently
 * of the payload currently in use. A zero observation means absent. */
struct cal_event {
    unsigned l,e,lba,sd,pi,valid,slot,src,epoch,seq;
    unsigned admit,tail,wait,seen,head,ready,issue,status,poll,busy,idle,ack,restore,enter,fold;
};
static struct cal_event cal[2][2], *cal_watch, *cal_pi, *cal_use;
static unsigned cal_base, cal_pairs, cal_cost;

static inline unsigned cal_now(void) { return v8c_clock()-cal_base; }
void cal_dispatch(void) { if (cal_use) cal_use->enter=cal_now(); }
void cal_fold(void) { if (cal_use) cal_use->fold=cal_now(); }

static void cal_join(unsigned issued,unsigned status,unsigned poll,unsigned busy,
                     unsigned idle,unsigned ack,unsigned restore)
{
    if (!cal_pi) return;
    cal_pi->issue=issued-cal_base;
    cal_pi->status=status;
    cal_pi->poll=poll-cal_base;
    cal_pi->busy=busy&1u;
    cal_pi->idle=idle-cal_base;
    cal_pi->ack=ack-cal_base;
    cal_pi->restore=restore-cal_base;
    cal_pi=NULL;
}
