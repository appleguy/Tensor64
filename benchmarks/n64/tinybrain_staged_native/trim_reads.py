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


def last_word(data):
    """Why the guest stopped, in cartridge memory that outlives it (the console runner reads it)."""
    data = edit(data, "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{", SCREEN +
                "static __attribute__((noreturn)) void v8c_retain(struct v8_image_c *c,uint32_t reason)\n{")
    data = edit(data, "    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */\n",
                """    const uint32_t first[6]={reason,(uint32_t)(uintptr_t)__builtin_return_address(0),c->last_sd,*PI_STATUS,c->calls,v8c_clock()};
    stop_show(first);
    const uint32_t word[8]={0x52540000u|reason,v8c_read(V8C_LIST),c->last_sd,c->last_pi,0,0,0,v8c_clock()};
    for (unsigned i=0;i<8;++i) v8c_write(0x1ffe1f00u+4*i,word[i]);
    /* Unknown custody: no reset, subsequent PIO, DMA, retry or USB terminal. */
""")
    # The card recorder of the cartridge image; its contents outlive a stop as well. Left on, it
    # writes into the memory that the next program's card start uses.
    data = edit(data, "    v8c_roll.settle=v8c_clock()-off;\n",
                "    v8c_roll.settle=v8c_clock()-off;\n    v8c_write(0x1fff0058u,0);\n")
    return edit(data, "    v8c_roll.setup=v8c_clock()-start;\n",
                "    v8c_roll.setup=v8c_clock()-start;\n    v8c_write(0x1fff0058u,0x00004f47u);\n")

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
