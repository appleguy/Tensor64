/* Control c is the signed HIGH-first row-32 probe. Grouped g admits both
 * parts together, LOW first, and joins even a late LOW before dispatching
 * HIGH. These lengths round to four of eight groups for each half. */
_Static_assert((8*LOW+CAPACITY/2)/CAPACITY==4, "group cut");
static __attribute__((noinline,noclone)) sample measure(shape p, char arm)
{
    if (!profile_pi_idle())
        fail("pi_preflight");
    *PI_STATUS=2;
    MEMORY_BARRIER();
    sample t={.ack_mid=ACK_START};
    t.start=count();
    const bool grouped=arm=='g';
    part_time *first=grouped ? &t.low : &t.high;
    part_time *second=grouped ? &t.high : &t.low;
    issue_part(first,!grouped);
    t.work_start=count();
    sweep_half(p,0);
    t.seam=count();
    t.probe_lo=count();
    t.probe=*PI_STATUS;
    t.probe_hi=count();
    if (t.probe&4u)
        fail("checkpoint_status");
    t.hit=try_low(t.probe);
    if (grouped || t.hit) {
        wait_pi(t.probe,t.probe_lo);
        t.first_idle=count();
        retire(first);
        issue_part(second,grouped);
    }
    t.resume=count();
    sweep_half(p,1);
    t.work_end=count();
    t.terminal=*PI_STATUS;
    wait_pi(t.terminal,t.work_end);
    if (!grouped && !t.hit) {
        t.first_idle=count();
        retire(first);
        issue_part(second,false);
        wait_pi(*PI_STATUS,second->len);
    }
    t.second_idle=count();
    retire(second);
    /* Local readiness witness. No SC64 command or physical ring ACK. */
    t.ack_end=ACK_START+CAPACITY;
    t.end=count();
    return t;
}
