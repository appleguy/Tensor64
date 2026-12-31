"""Bound prompt PI waits, then use the original decode poll loop."""
from mixed_direct_build import edit


def apply(data):
    # Use the existing end-of-prefill transition when spans are active.
    switch = "        vq_spans=VQ_SPAN;"
    decode = "vq_spans!=1" if switch in data else "vq_decoding"
    if decode == "vq_decoding":
        end = "        if (first<0 || first>=TB_VOCAB) bad=4;"
        data = edit(data, end, end+"\n        vq_decoding=true;")
    prefix = "static bool vq_decoding;\n" if decode == "vq_decoding" else ""
    return edit(data, "static inline void vq_settle(void) { while (*PI_STATUS&3u) {} }", prefix+"""
static __attribute__((noinline,cold)) void vq_check_pi(uint32_t pi)
{
    struct v8_image_c *c=vq.owner;
    c->last_pi=pi;
    if (pi&4u) v8c_retain(c,100);
    v8c_idle(c);
}
static inline void vq_settle(void)
{
    if ("""+decode+""") {
        while (*PI_STATUS&3u) {}
        return;
    }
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
