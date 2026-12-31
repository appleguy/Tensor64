"""--prompt-queue: the first token's attention blocks come through the queue, one session for
each matrix: the card writes a block to its place in cartridge memory (or to a scratch page when
the block will stay in RDRAM), and the bus brings it to the next free landing while the RSP
multiplies the block before it. Without it each block waits for the card and then for the bus."""
import re

from mixed_direct_build import edit

CODE = """
/* The first token's attention (prompt_attention.py). */
static bool pa_on;
#if JG_ACTIVE_DEMAND
static bool pa_cold(unsigned first,unsigned count) { return rq_cold_range(first,count); }
#else
static bool pa_cold(unsigned first,unsigned count)
{
    return rh.phase==1 && first==rq.visited && rq.filled==first && count && count<=RQ_BANDS-first;
}
static void rq_keep(unsigned first,unsigned count) { (void)first; (void)count; }
#endif
static bool pa_open(unsigned requests)
{
    static const uint32_t page[2]={VS_LOW,VS_HIGH};
    uint32_t used[2]={0,0};
    unsigned first=rq_index(),turn=0;
    if (pa_on || owner!=3 || !pa_cold(first,requests)) v8c_retain(&controller,243);
    vs_start();
    for (unsigned i=first;i<first+requests;i++) {
        const struct jvt_packet *p=jvt_attn_keys+i;
        const unsigned code=jpk_by_index[i];
        const uint32_t card=vf_card(&controller,p->lba,p->bytes/512u);  /* the copy with integer scales; vq_post() takes it as is */
        if (!code) {
            if (!vq_sd(card,p->bytes/512u,p->source,0) || !vs_pi(p->source,p->bytes,vq.sd_put))
                v8c_retain(&controller,243);
        } else {
            const struct jpk_band *band=jpk_bands+code-1u;
            if (band->lba!=p->lba || band->bytes!=p->bytes || p->bytes>VS_PAGE || jpk_ready[code-1u] ||
                !jpk_guard(band,true)) v8c_retain(&controller,243);
            vs.from[VQ_AT(vq.pi_put)]=vs.ring;
            if (!vq_sd(card,p->bytes/512u,page[turn],used[turn]) ||
                !vq_pi(jpk_addr(band),page[turn],p->bytes,vq.sd_put,0)) v8c_retain(&controller,243);
            used[turn]=vq.pi_put;
            turn^=1u;
        }
        jvs_bytes+=p->bytes;
        vq_poll();
    }
    return pa_on=true;
}
static const void *pa_read(void)
{
    const struct jvt_packet *p=jvt_attn_keys+rq_index();
    const struct jpk_band *band=jpk_find(p->lba,p->source,p->bytes);
    tbmt_read_begin();
    void *ram=vs_take();
    tbmt_read_end();
    if (jpk_active || (band && ram!=jpk_addr(band))) v8c_retain(&controller,243);
    packet_ready(&controller,ram,p->bytes);
    jpk_active=band;
    jpk_kind=JPK_FILL;
    return ram;
}
static void pa_release(void)
{
    const unsigned i=rq_index(),bytes=jvt_attn_keys[i].bytes;
    if (!pa_cold(i,1)) v8c_retain(&controller,243);
    if (jpk_active) jpk_release();
    rq_keep(i,1);
    ++rq.visited;
    ++rq.filled;
    ++rq.fills;
    rq.fill_bytes+=bytes;
    vs_give(bytes);
}
static void pa_close(void)
{
    pa_on=false;
    vs_stop();
}

/* Attention and head of a decode token. */
static bool vs_attention("""


def native(data):
    # The attention blocks lie in the packed image, which only the older readers were let into.
    old, found = re.subn(r"(?m)^#define VQ_ADMITTED\(lba,n\) (.+)$",
                         r"#define VQ_ADMITTED(lba,n) (\1 || ((n) && (n)<=256u && v8c_admitted(lba,n)))", data)
    if found != 1:
        raise RuntimeError(f"queue card range: {found} definitions")
    data = old
    data = edit(data, "\n/* Attention and head of a decode token. */\nstatic bool vs_attention(", CODE)
    data = edit(data, "        if (!hot) return false;\n", "        if (!hot) return pa_open(requests);\n")
    data = edit(data, "    if (rh.phase==1) return false;\n    if (rh.phase<2 || rh.phase>JP_PHASES || owner!=3",
                "    if (rh.phase==1) return pa_open(requests);\n    if (rh.phase<2 || rh.phase>JP_PHASES || owner!=3")
    data = edit(data, "bool jva_open(unsigned layer,unsigned role,unsigned requests)\n{",
                "static bool pa_on,pa_open(unsigned);\nstatic const void *pa_read(void);\nstatic void pa_release(void),pa_close(void);\n"
                "bool jva_open(unsigned layer,unsigned role,unsigned requests)\n{")
    data = edit(data, "const void *jva_read(unsigned request) { return ", "const void *jva_read(unsigned request) { return pa_on ? pa_read() : ")
    data = edit(data, "void jva_release(void) { if (vs_running())", "void jva_release(void) { if (pa_on) pa_release(); else if (vs_running())")
    return edit(data, "void jva_close(void)\n{\n", "void jva_close(void)\n{\n    if (pa_on) { pa_close(); return; }\n")


def keep_angles(data):
    """--keep-angles: the rotation angles of a position are the same in all twelve layers, so compute them once."""
    data = edit(data, "static float phase_cos[DIM / 2], phase_sin[DIM / 2], frequency[DIM / 2];",
                "static float frequency[DIM / 2];\n"
                "static struct { int at; float cos[DIM / 2], sin[DIM / 2]; } angles[TILE], *angle;   /* at: position+1 */\n"
                "#define phase_cos angle->cos\n#define phase_sin angle->sin")
    return edit(data, "    for (int j = 0; j < DIM / 2; ++j) {\n        phase_cos[j] = cosf(pos * frequency[j]);\n"
                "        phase_sin[j] = sinf(pos * frequency[j]);\n    }\n",
                "    angle = angles + t;\n    if (angle->at != pos + 1) {\n"
                "        for (int j = 0; j < DIM / 2; ++j) {\n            phase_cos[j] = cosf(pos * frequency[j]);\n"
                "            phase_sin[j] = sinf(pos * frequency[j]);\n        }\n        angle->at = pos + 1;\n    }\n")


def say_fault(data):
    """The same for the model code: the address of the message. Of the first matrices also the word sum of every
    block as the RSP reads it, and of the results, to compare two readers."""
    data = edit(data, "static int project_matrix(unsigned layer,", """extern void disable_interrupts(void),enable_interrupts(void);
static void say_word(uint32_t word)
{
    disable_interrupts();
    while (*(volatile uint32_t *)0xa4600010u&3u) {}
    *(volatile uint32_t *)0xbfff0000u=word;
    while (*(volatile uint32_t *)0xa4600010u&3u) {}
    enable_interrupts();
}
static unsigned said;
static void say_sum(uint32_t tag,const void *from,unsigned bytes,bool ram)
{
    uint32_t sum=0;
    if (said++>=200u) return;
    for (unsigned i=0;i<bytes/4u;i++) sum+=((const uint32_t *)((uintptr_t)from|(ram ? 0x20000000u : 0u)))[i];
    say_word(tag<<24|(sum&0xffffffu));
}
static int project_matrix(unsigned layer,""")
    data = edit(data, "        if (!packet) goto fault;\n        for (unsigned i=first;i<count;i++) {\n            jip_role=down",
                "        if (!packet) goto fault;\n        if (!down) say_sum(role,packet,bytes,true);\n"
                "        for (unsigned i=first;i<count;i++) {\n            jip_role=down")
    data = edit(data, "    if (attention) jva_close();\n",
                "    if (attention) jva_close();\n    if (!down) for (unsigned i=first;i<count;i++) say_sum(0x80u|role,jobs[i].out,rows*4u,false);\n")
    return edit(data, "    if (!error) error = message;\n", "    if (!error) error = message;\n    say_word((uint32_t)message);\n") \
        .replace("static int fail(const char *message) {", "static void say_word(uint32_t);\nstatic int fail(const char *message) {", 1)


def say_halt(data):
    """--say-halt: a stopped reader names its code and caller once (emulator work only)."""
    data = edit(data, "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{",
                "static uint32_t v8c_peek(struct v8_image_c *,uint32_t);\nstatic inline uint32_t v8c_tuple(void);\n"
                "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{")
    return edit(data, "    c->failure=reason;\n    c->quiesced=false;\n",
                "    const uint32_t before=c->failure;\n    c->failure=reason;\n    c->quiesced=false;\n"
                "    const uint32_t say[]={reason,before,(uint32_t)__builtin_return_address(0),v8c_tuple(),c->calls,c->armed,\n"
                "        c->restored,c->epoch,sc64aux_pi_reset_count(),c->active|c->acquired<<1|c->quiesced<<2};\n"
                "    for (unsigned i=0;i<sizeof say/sizeof *say;i++) {\n"
                "        while (*PI_STATUS&3u) {}\n"
                "        *(volatile uint32_t *)0xbfff0000u=say[i];\n"
                "    }\n"
                "    while (*PI_STATUS&3u) {}\n"
                "    if (!(v8c_peek(c,V8C_LIST)&0x80008000u))\n"
                "        fprintf(stderr,\"TBDS,HALT,code=%lu,from=%p\\n\",(unsigned long)reason,__builtin_return_address(0));\n")


def apply(unit, data):
    return native(data) if unit.name == "native.c" else data

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
