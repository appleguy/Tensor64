/* Local DOM1 control only. No endpoint transaction in the data window.
 * Keep CART IRQ live for AUX. A rescue invalidates the run. */
typedef struct {
    unsigned before, data, after, enter, restore, total, raw, resets;
} window;
static window windows[TIMED_CASES];
static unsigned origin;
static bool window_open;
static bool control_arm(unsigned k) { return k==2 || k==3 || k==4 || k==5; }
static bool overlap_arm(unsigned k) { return k==1 || k==2 || k==5 || k==6; }

static bool enter_window(unsigned k)
{
    window *w=windows+k;
    origin=tbpt_count();
    w->before=t64_pi_read();
    if (w->before!=boot_tuple || (*PI_STATUS&7u)) return false;
    window_open=true;
    w->data=control_arm(k)?t64_pi_set(T64_PI_WINDOW):t64_pi_read();
    return w->data==(control_arm(k)?T64_PI_WINDOW:boot_tuple) && !(*PI_STATUS&7u);
}

static bool close_window(unsigned k,unsigned resets)
{
    window *w=windows+k;
    const unsigned t=tbpt_count();
    w->raw=*PI_STATUS;
    if (w->raw&7u || t64_pi_read()!=w->data) return false;
    w->after=control_arm(k)?t64_pi_set(boot_tuple):t64_pi_read();
    w->resets=sc64aux_pi_reset_count()-resets;
    if (w->after!=boot_tuple || (*PI_STATUS&7u)) return false;
    window_open=false;
    const unsigned end=tbpt_count();
    w->restore=end-t;
    w->total=end-origin;
    return !w->resets;
}

static void report_window(unsigned k)
{
    window *w=windows+k;
    debugf("TBCT,WINDOW,k=%u,boot=0x%08x,data=0x%08x,after=0x%08x,arm=%u,restore=%u,total=%u,raw=%u,resets=%u\n",
           k,w->before,w->data,w->after,w->enter,w->restore,w->total,w->raw,w->resets);
}
