"""PI reads of the wave queue without what does not belong to a band, and a last word from a build that stops.

A band ends inside a card sector, so its cartridge copy has padding (256 bytes for Q4 with 768
columns and for Q6). joint_wave_build.py --trim leaves the padding out of the queue's PI reads. The landing
keeps the full size, so every check of a packet's place holds as before.
"""
from mixed_direct_build import edit

LENGTH = {28672: 28416, 27136: 26880}


def native(data):
    cases = "".join(f"bytes=={a}u ? {b}u : " for a, b in LENGTH.items())
    data = edit(data, "    if (!vq_pi(ram,source,bytes,ready,vs.tail)) return false;\n",
                f"    if (!vq_pi(ram,source,{cases}bytes,ready,vs.tail)) return false;\n")
    return data


# The first stop, before any cartridge access: kept in RDRAM and drawn into the picture by the CPU alone.
SCREEN = """
static uint32_t stop_first[7] __attribute__((aligned(16)));
static __attribute__((cold,noinline)) void stop_show(const uint32_t *word)
{
    /* Hexadecimal digits of 3 by 5 dots, top row in the high bits. */
    static const uint16_t font[16]={0x7b6f,0x2c97,0x73e7,0x73cf,0x5bc9,0x79cf,0x79ef,0x7249,0x7bef,0x7bcf,0x7bed,0x6bae,0x7927,0x6b6e,0x79a7,0x79a4};
    volatile uint32_t *kept=(volatile uint32_t *)((uintptr_t)stop_first|0x20000000u);
    if (kept[6]==0x53544f50u) return;
    for (unsigned i=0;i<6;i++) kept[i]=word[i];
    kept[6]=0x53544f50u;
    const uint32_t from=*(volatile uint32_t *)0xa4400004u&0xffffffu,width=*(volatile uint32_t *)0xa4400008u&0xfffu;
    if (!from || width<80u || width>640u) return;
    volatile uint16_t *to=(volatile uint16_t *)(uintptr_t)(0xa0000000u|from);
    for (unsigned n=0;n<48;n++) {
        const uint16_t dots=font[word[n/8]>>(28-4*(n&7u))&15u];
        volatile uint16_t *at=to+(n/16*7+1)*width+n%16*4+(n%16>7 ? 6 : 2);
        for (unsigned y=0;y<6;y++,at+=width) for (unsigned x=0;x<4;x++)
            at[x]=y<5 && x<3 && dots>>(14-3*y-x)&1u ? 0xffffu : 1u;
    }
}
"""


WAIT = """
static __attribute__((cold,noinline)) void stop_wait(void)
{
    for (unsigned n=0;n<1000000u && (*PI_STATUS&3u);n++) MEMORY_BARRIER();
}
"""

# After its record a stopped program answers the host, so that a soft reset is enough: RSP halted, the card list
# drained and off, the recorder off (left on, it writes into memory the next program's card start uses), mode 0.
# Every wait has an end. No interrupt runs any more; sc64aux_poll() does PING, HALT and REBOOT.
SERVE = """
static __attribute__((cold,noinline,noreturn)) void stop_serve(void)
{
    volatile uint32_t *const sp=(volatile uint32_t *)0xa4040000u;
    uint32_t t=v8c_clock();
    sp[4]=2u;
    while (sp[6] && v8c_clock()-t<TICKS_FROM_MS(10)) MEMORY_BARRIER();
    if (*PI_STATUS&7u) sc64aux_prepare_recovery_io();       /* a transfer that never ends, or a bus error */
    for (t=v8c_clock();v8c_clock()-t<TICKS_FROM_MS(500);) { /* posted reads land in memory of this program */
        const uint32_t list=v8c_read(V8C_LIST);
        if (!(list&0x80000000u) || (list&0x40000000u) || (!(list&0x8000u) && ((list>>16^list)&63u)==0)) break;
    }
    stop_wait(); v8c_write(V8C_LIST,0);
    for (t=v8c_clock();(v8c_read(V8C_LIST)&0x80008000u) && v8c_clock()-t<TICKS_FROM_MS(1500);) MEMORY_BARRIER();
    for (t=v8c_clock();v8c_clock()-t<TICKS_FROM_MS(5);) MEMORY_BARRIER();
    stop_wait(); v8c_write(0x1fff0058u,0);
    stop_wait(); v8c_write(V8C_MODE,0x53430000u);
    stop_wait();
    for (;;) {
        sc64aux_poll();
        for (t=v8c_clock();v8c_clock()-t<TICKS_FROM_MS(1);) MEMORY_BARRIER();
    }
}
"""

BEGUN = """
/* Did the transfer that was just requested begin? One of 1 KB takes 20 us: an interrupt taken after the
 * request can outlast it. Its completion flag (8), cleared before the request, says the same. */
static unsigned v8c_brief;
static inline void v8c_fresh(struct v8_image_c *c)
{
    *PI_STATUS=2;
    MEMORY_BARRIER();
    c->last_pi=*PI_STATUS;
}
static inline bool v8c_begun(struct v8_image_c *c)
{
    if (c->first_pi&4u) return false;
    if (c->first_pi&1u) return true;
    if (!(c->first_pi&8u) || (c->last_pi&8u)) return false;
    ++v8c_brief;
    return true;
}
"""


def brief(data):
    """A reader that polls takes a transfer that is already over for what it is."""
    data = edit(data, "static inline void v8c_idle(struct v8_image_c *c)\n{", BEGUN+"static inline void v8c_idle(struct v8_image_c *c)\n{")
    if data.count("if ((c->first_pi&5u)!=1u) v8c_retain(") != 3:
        raise ValueError("the polling readers moved")
    data = data.replace("if ((c->first_pi&5u)!=1u) v8c_retain(", "if (!v8c_begun(c)) v8c_retain(")
    for call in ("ram,source,sectors*512u", "ram,mf_source(page),sectors*512u", "t->ram,t->source,n", "ram,source,bytes"):
        data = edit(data, f"dma_read_raw_async({call});\n", f"v8c_fresh(c);\n        dma_read_raw_async({call});\n")
    # Before v8c_idle() replaces last_pi, the status before the request.
    data = edit(data, "        if (c->first_pi&4u) v8c_retain(c,113);\n        v8c_idle(c);\n",
                "        if (c->first_pi&4u) v8c_retain(c,113);\n        ok=v8c_begun(c);\n        v8c_idle(c);\n")
    data = edit(data, "        ok=(c->first_pi&1u) && v8c_tuple()==V8C_PWD0;\n", "        ok=ok && v8c_tuple()==V8C_PWD0;\n")
    return edit(data, '    debugf(TAG ",MEDIA,build=" BUILD ', '    debugf("TBDS,BRIEF,n=%u\\n",v8c_brief);\n    debugf(TAG ",MEDIA,build=" BUILD ')


def late(data):
    """--brief-test, never for use: the CPU looks 100 us after each request of the blocking reader, as after a long interrupt."""
    key = "        dma_read_raw_async(ram,source,bytes);\n        c->first_pi=*PI_STATUS;\n"
    return edit(data, key, key.replace("\n        c->", "\n        for (uint32_t t=v8c_clock();v8c_clock()-t<TICKS_FROM_US(100);) MEMORY_BARRIER();\n        c->"))


def alone(data):
    """--brief-test 2 starts without the host's word: a stop to try a soft reset on, not a run."""
    key = "    uint32_t seen=sc64aux_irq_count();\n    for (;;) {\n        uint32_t now=sc64aux_irq_count();\n"
    return edit(data, key, key.replace("for (;;)", "for (;false;)"))


def last_word(data):
    """Why the guest stopped, in cartridge memory that outlives it (the console runner reads it):
    the reason, the card list's status, the last card and PI status, the PI status after the last request,
    the gateware mode, the PI timing, the caller."""
    data = edit(data, "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{", SCREEN + WAIT + SERVE +
                "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{")
    data = edit(data, "    c->failure=reason;\n    c->quiesced=false;\n", "    disable_interrupts();\n    c->failure=reason;\n    c->quiesced=false;\n")
    data = edit(data, "    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */\n",
                """    const uint32_t first[6]={reason,(uint32_t)(uintptr_t)__builtin_return_address(0),c->last_sd,*PI_STATUS,c->calls,v8c_clock()};
    stop_show(first);
    /* The PI drops a write that comes while the one before is under way. */
    const uint32_t timing=v8c_tuple();
    stop_wait();
    v8c_tune(V8C_BOOT);
    const uint32_t list=v8c_read(V8C_LIST);
    const uint32_t word[8]={0x52540000u|reason,list,c->last_sd,c->last_pi,c->first_pi,c->last_mode,timing,first[1]};
    for (unsigned i=0;i<8;++i) { stop_wait(); v8c_write(0x1ffe1f00u+4*i,word[i]); }
    stop_wait();
    stop_serve();
    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */
""")
    # The card recorder of the cartridge image; its contents outlive a stop as well. Left on, it
    # writes into the memory that the next program's card start uses.
    data = edit(data, "    v8c_roll.settle=v8c_clock()-off;\n",
                "    v8c_roll.settle=v8c_clock()-off;\n    v8c_write(0x1fff0058u,0);\n")
    return edit(data, "    v8c_roll.setup=v8c_clock()-start;\n",
                "    v8c_roll.setup=v8c_clock()-start;\n    v8c_write(0x1fff0058u,0x00004f47u);\n")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
