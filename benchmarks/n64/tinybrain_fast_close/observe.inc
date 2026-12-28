/* Local PI reads only. A locked cart must not be probed between exit and reopen. */
struct observation { uint32_t tuple, pi, armed; };
static struct observation before_close, after_exit, post;
static uint32_t value, pi_after;
static bool sampled;

static void snapshot(struct observation *o)
{
    o->tuple = t64_pi_read();
    o->pi = *PI_STATUS;
    o->armed = profile_arming;
}

static bool observe_reopen(void)
{
    snapshot(&post);
    if (!post.armed && !reopen && !cleanup_blocked && post.tuple == profile_boot)
        sampled = profile_cart_read(PIPE_C_FAST, &value);
    pi_after = *PI_STATUS;
    return sampled && value >> 16 == 0x5b00;
}
