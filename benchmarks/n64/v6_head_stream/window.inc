/* Included immediately before fail(), after Count, restore(), and fail's declaration. */
typedef struct {
    pipe_profile pi;
    unsigned elapsed;
    bool ok;
} window_receipt;

enum { TRANSPORT_WINDOWS = 13+16+1 };
static window_receipt case_windows[sizeof receipts/sizeof receipts[0]];
static window_receipt transport_windows[TRANSPORT_WINDOWS];
static unsigned window_start;

static void open_window(void)
{
    if (owned || pending || !profile_pi_idle() || t64_pi_read() != profile_boot)
        fail("window_idle");
    profile = (pipe_profile){0};
    window_start = count();
    saved_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    owned = true;
    if (!pipe_profile_enter(&profile))
        fail("profile_enter");
}

static void close_window(window_receipt *window)
{
    if (pending)
        fail("window_pending");
    bool restored = restore();
    window->elapsed = count()-window_start;
    window->pi = profile;
    window->ok = restored && profile.restored == profile_boot &&
        (profile_supported
         ? (profile.data == PIPE_C_TUNED && (profile.fast_on >> 16) == 0x5b06 &&
            (profile.fast_end >> 16) == 0x5b06 && (profile.fast_off >> 16) == 0x5b00)
         : profile.data == profile_boot);
}

static void emit_window(const char *scope, unsigned id, const window_receipt *w)
{
    const pipe_profile *p = &w->pi;
    debugf("V6H,PROFILE,scope=%s,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           scope,id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)p->data,
           (unsigned)p->restored,(unsigned)p->fast_on,(unsigned)p->fast_end,
           (unsigned)p->fast_off,w->elapsed,w->ok);
}
