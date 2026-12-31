"""Keep the common PI settle path short and bound persistent BUSY with v8c_idle."""
from mixed_direct_build import edit


def apply(data):
    return edit(data, "static inline void vq_settle(void) { while (*PI_STATUS&3u) {} }", """
static __attribute__((noinline,cold)) void vq_check_pi(uint32_t pi)
{
    struct v8_image_c *c=vq.owner;
    c->last_pi=pi;
    if (pi&4u) v8c_retain(c,100);
    v8c_idle(c);
}
static inline void vq_settle(void)
{
    /* Let a normal IO write finish before reading Count. Preserve even a
     * transient error and keep the poll loop small at every inlined site. */
    unsigned left=16;
#pragma GCC unroll 1
    for (;left;) {
        const uint32_t pi=*PI_STATUS;
        if (!(pi&7u)) return;
        if (__builtin_expect((pi&4u) || !--left,0)) {
            vq_check_pi(pi);
            return;
        }
    }
}""")
# t64-kernels-astra Codex GPT-6 · 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
